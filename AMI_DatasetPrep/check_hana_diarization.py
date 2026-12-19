from pathlib import Path
from unittest.mock import patch
import json
import time

import numpy as np
import soundfile as sf
import librosa
import torch

from src.diarization import (
    make_windows,
    extract_embeddings,
    normalize_embeddings,
    diarize,
)

ROOT = Path(__file__).resolve().parent

path = next(
    (ROOT / "data" / "raw" / "audio").rglob(
        "ES2003a.Mix-Headset.wav"
    )
)

START = 590.0
DURATION = 60.0
SR = 16000

with sf.SoundFile(path) as f:
    original_sr = f.samplerate
    f.seek(int(START * original_sr))
    audio = f.read(
        int(DURATION * original_sr),
        dtype="float32"
    )

if audio.ndim == 2:
    audio = audio.mean(axis=1)

if original_sr != SR:
    audio = librosa.resample(
        audio,
        orig_sr=original_sr,
        target_sr=SR
    )

audio = np.asarray(audio, dtype=np.float32)

peak = float(np.max(np.abs(audio)))
if peak > 1:
    audio = audio / peak

# Temporary energy-based speech detection.
# Diagnostic only; not the final Basmala VAD.

frame_size = 480
frames = len(audio) // frame_size

rms = np.sqrt(
    np.mean(
        audio[:frames * frame_size]
        .reshape(frames, frame_size) ** 2,
        axis=1
    )
)

threshold = max(
    0.001,
    float(np.percentile(rms, 90)) * 0.1
)

active = np.flatnonzero(rms >= threshold)

if not len(active):
    raise RuntimeError("No speech candidates detected")

groups = np.split(
    active,
    np.where(np.diff(active) > 10)[0] + 1
)

chunks = []

for group in groups:
    left = int(group[0] * frame_size)
    right = min(
        len(audio),
        int((group[-1] + 1) * frame_size)
    )

    if right - left < int(0.5 * SR):
        continue

    for pos in range(left, right, 30 * SR):
        end = min(pos + 30 * SR, right)

        segment = audio[pos:end].copy()

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "source_file": str(path),
            "start_sec": START + pos / SR,
            "end_sec": START + end / SR,
            "sample_rate": SR,
            "channels": 1,
            "audio_array": segment
        })

if not chunks:
    raise RuntimeError("No valid speech chunks")

print("=== REAL VALIDATION RECORDING ===")
print("Recording:", path.name)
print("Interval:", START, START + len(audio) / SR)
print("Audio duration:", len(audio) / SR)
print("Speech chunks:", len(chunks))
print("Energy threshold:", threshold)

windows = make_windows(chunks)

print("Windows:", len(windows))

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()

embeddings = extract_embeddings(windows)

elapsed = time.perf_counter() - started

normalized = normalize_embeddings(embeddings)

assert embeddings.shape == (len(windows), 192)
assert np.isfinite(embeddings).all()

np.testing.assert_allclose(
    np.linalg.norm(normalized, axis=1),
    1.0,
    atol=1e-6
)

print("Embedding shape:", embeddings.shape)
print("Embedding time:", round(elapsed, 3))
print("Normalization: PASS")

results = {}

# Reuse real embeddings to compare K without
# reloading ECAPA three times.

for k in (2, 3, 4):
    print(f"\n=== K = {k} ===")

    started = time.perf_counter()

    with patch(
        "src.diarization.extract_embeddings",
        return_value=embeddings
    ):
        turns = diarize(chunks, n_speakers=k)

    elapsed_k = time.perf_counter() - started

    speakers = sorted({
        t["speaker_id"] for t in turns
    })

    assert len(speakers) == k

    for i, turn in enumerate(turns):
        assert turn["end_sec"] > turn["start_sec"]
        assert turn["start_sec"] >= START - 1e-6
        assert turn["end_sec"] <= START + len(audio) / SR + 1e-6

        if i:
            assert (
                turn["start_sec"]
                >= turns[i - 1]["end_sec"] - 1e-6
            )

    speech_duration = sum(
        c["end_sec"] - c["start_sec"]
        for c in chunks
    )

    turn_duration = sum(
        t["end_sec"] - t["start_sec"]
        for t in turns
    )

    assert abs(speech_duration - turn_duration) < 1e-4

    print("Speakers:", speakers)
    print("Turns:", len(turns))
    print("Speech coverage:", round(turn_duration, 3))
    print("Clustering and merging time:", round(elapsed_k, 3))

    for turn in turns:
        print(
            f"{turn['start_sec']:.3f} - "
            f"{turn['end_sec']:.3f} | "
            f"{turn['speaker_id']}"
        )

    results[str(k)] = turns

    print(f"K={k}: PASS")

print("\n=== SHORT AUDIO CHECK ===")

long_chunk = next(
    c for c in chunks
    if len(c["audio_array"]) >= 8000
)

short_chunk = dict(long_chunk)
short_chunk["audio_array"] = (
    long_chunk["audio_array"][:8000].copy()
)
short_chunk["end_sec"] = (
    short_chunk["start_sec"] + 0.5
)

short_windows = make_windows([short_chunk])
short_embeddings = extract_embeddings(short_windows)

assert short_embeddings.shape == (1, 192)
assert np.isfinite(short_embeddings).all()
assert np.linalg.norm(short_embeddings) > 1e-8

print("Short audio duration: 0.5 seconds")
print("Embedding shape:", short_embeddings.shape)
print("SHORT AUDIO: PASS")

if torch.cuda.is_available():
    print(
        "Peak GPU GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    )

output = ROOT / "results" / "hana_diarization"
output.mkdir(parents=True, exist_ok=True)

result_path = output / "phase4_validation_turns.json"

result_path.write_text(
    json.dumps({
        "recording": path.name,
        "start_sec": START,
        "duration_sec": len(audio) / SR,
        "vad": "temporary_energy_diagnostic",
        "windows": len(windows),
        "turns_by_k": results
    }, indent=2),
    encoding="utf-8"
)

print("\nSaved:", result_path)
print("REAL VALIDATION PIPELINE: PASS")
