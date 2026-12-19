"""Verify preprocessing and VAD on a full AMI recording."""

import argparse
import time
from pathlib import Path

import numpy as np

from src.audio_preprocessing import preprocess_audio
from src.vad import detect_speech, VADConfig


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        type=Path,
        default=Path(
            "data/raw/audio/audio/ES2002a.Mix-Headset.wav"
        ),
    )

    args = parser.parse_args()

    config = VADConfig()

    print("=" * 60)
    print("MEETINGAI - REAL MEETING VAD VERIFICATION")
    print("=" * 60)

    start = time.perf_counter()
    audio = preprocess_audio(args.audio)
    preprocessing_time = time.perf_counter() - start

    start = time.perf_counter()
    chunks = detect_speech(audio, config)
    vad_time = time.perf_counter() - start

    print("\n=== INPUT AUDIO ===")
    print("Source:", audio.source_file)
    print("Duration:", audio.duration_sec)
    print("Sample rate:", audio.sample_rate)
    print("Channels:", audio.channels)
    print("Samples:", len(audio.audio_array))
    print("Normalization gain:", audio.normalization_gain)

    print("\n=== VAD CONFIGURATION ===")
    print(config)

    assert len(chunks) > 0, "No speech chunks detected."

    previous_end = 0.0
    detected_samples = 0

    for index, chunk in enumerate(chunks, start=1):

        assert chunk.chunk_id == f"chunk_{index:06d}"
        assert chunk.source_file == audio.source_file
        assert 0 <= chunk.start_sec < chunk.end_sec
        assert chunk.end_sec <= audio.duration_sec
        assert chunk.start_sec >= previous_end
        assert chunk.sample_rate == 16000
        assert chunk.channels == 1
        assert chunk.audio_array.ndim == 1
        assert chunk.audio_array.dtype == np.float32
        assert np.all(np.isfinite(chunk.audio_array))

        first = round(chunk.start_sec * audio.sample_rate)
        last = round(chunk.end_sec * audio.sample_rate)

        assert len(chunk.audio_array) == last - first
        assert len(chunk.audio_array) <= 30 * audio.sample_rate

        np.testing.assert_array_equal(
            chunk.audio_array,
            audio.audio_array[first:last],
        )

        detected_samples += len(chunk.audio_array)
        previous_end = chunk.end_sec

    durations = np.array([
        len(c.audio_array) / audio.sample_rate
        for c in chunks
    ])

    retained_duration = detected_samples / audio.sample_rate
    excluded_duration = audio.duration_sec - retained_duration

    retained_ratio = (
        100 * retained_duration / audio.duration_sec
    )

    print("\n=== VAD RESULTS ===")
    print("Total chunks:", len(chunks))
    print("Shortest chunk:", round(float(durations.min()), 3))
    print("Longest chunk:", round(float(durations.max()), 3))
    print("Mean chunk duration:", round(float(durations.mean()), 3))
    print("Median chunk duration:", round(float(np.median(durations)), 3))

    print("Retained duration:", round(retained_duration, 3))
    print("Excluded duration:", round(excluded_duration, 3))
    print("Retained percentage:", round(retained_ratio, 2))
    print("Excluded percentage:", round(100 - retained_ratio, 2))

    print("Chunks shorter than 0.3s:", int(
        np.sum(durations < 0.3)
    ))

    print("Chunks at 30s:", int(
        np.sum(np.isclose(durations, 30.0, rtol=0, atol=1e-9))
    ))

    print("\n=== FIRST 10 CHUNKS ===")

    for chunk in chunks[:10]:
        print(
            chunk.chunk_id,
            f"{chunk.start_sec:.3f}s",
            "->",
            f"{chunk.end_sec:.3f}s",
            f"duration={chunk.duration_sec:.3f}s",
        )

    print("\n=== LAST 5 CHUNKS ===")

    for chunk in chunks[-5:]:
        print(
            chunk.chunk_id,
            f"{chunk.start_sec:.3f}s",
            "->",
            f"{chunk.end_sec:.3f}s",
            f"duration={chunk.duration_sec:.3f}s",
        )

    print("\n=== PERFORMANCE ===")
    print("Preprocessing seconds:", round(preprocessing_time, 3))
    print("VAD seconds:", round(vad_time, 3))
    print("Total seconds:", round(
        preprocessing_time + vad_time, 3
    ))

    print("Chunk audio memory MiB:", round(
        sum(c.audio_array.nbytes for c in chunks) / 1024**2,
        2,
    ))

    print("\n=== VALIDATION ===")
    print("Timestamp bounds: PASS")
    print("Chronological order: PASS")
    print("Non-overlapping chunks: PASS")
    print("Maximum 30-second duration: PASS")
    print("Sample-to-timestamp consistency: PASS")
    print("Original waveform slice consistency: PASS")
    print("Output format: PASS")

    print("\nREAL MEETING VAD VERIFICATION PASSED")


if __name__ == "__main__":
    main()