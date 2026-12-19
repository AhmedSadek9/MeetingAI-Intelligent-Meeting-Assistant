"""Repeatable runtime audio preprocessing verification."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_preprocessing import preprocess_audio


def verify_audio(path):
    start = time.perf_counter()
    result = preprocess_audio(path)
    elapsed = time.perf_counter() - start

    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.audio_array.ndim == 1
    assert result.audio_array.dtype == np.float32
    assert np.all(np.isfinite(result.audio_array))
    assert result.peak_after_normalization <= 1.0
    assert abs(
        result.duration_sec - result.original_duration_sec
    ) <= 1 / 16000

    print("\nSource:", result.source_file)
    print("Original sample rate:", result.original_sample_rate)
    print("Original channels:", result.original_channels)
    print("Output sample rate:", result.sample_rate)
    print("Output channels:", result.channels)
    print("Original duration:", result.original_duration_sec)
    print("Output duration:", result.duration_sec)
    print("Samples:", len(result.audio_array))
    print("Peak before:", result.peak_before_normalization)
    print("Peak after:", result.peak_after_normalization)
    print("Normalization gain:", result.normalization_gain)
    print("Processing seconds:", round(elapsed, 3))
    print("Output memory MiB:", round(
        result.audio_array.nbytes / 1024**2, 2
    ))
    print("PASS")

    return result


def verify_mp3():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic_test.mp3"

        sr = 44100
        t = np.arange(sr * 3) / sr

        stereo = np.column_stack([
            0.2 * np.sin(2 * np.pi * 440 * t),
            0.3 * np.sin(2 * np.pi * 660 * t),
        ]).astype(np.float32)

        sf.write(str(path), stereo, sr, format="MP3")

        result = verify_audio(path)

        assert result.original_sample_rate == 44100
        assert result.original_channels == 2

        print("MP3 COMPATIBILITY PASSED")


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

    verify_mp3()
    verify_audio(args.audio)

    print("\nALL AUDIO VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()