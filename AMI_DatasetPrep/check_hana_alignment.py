"""Real validation of the MeetingAI ASR-diarization pipeline."""

from pathlib import Path
from copy import deepcopy
from collections import Counter
from unittest.mock import patch
import json
import time

import numpy as np
import torch

from src.asr import transcribe_with_report
from src.diarization import (
    make_windows,
    extract_embeddings,
    diarize
)
from src.alignment import (
    align_segments,
    overlap_duration
)

ROOT = Path(__file__).resolve().parent

# Reuse exactly the Phase 4 audio preparation code.
# Do not import the script because it executes tests on import.

source = (
    ROOT / "check_hana_diarization.py"
).read_text(encoding="utf-8-sig")

marker = 'print("=== REAL VALIDATION RECORDING ===")'

if source.count(marker) != 1:
    raise RuntimeError("Cannot identify Phase 4 preparation block")

preparation = source.split(marker, 1)[0]

namespace = {
    "__file__": str(ROOT / "check_hana_diarization.py"),
    "__name__": "__phase5_preparation__"
}

exec(
    compile(preparation, "phase4_preparation", "exec"),
    namespace
)

chunks = namespace["chunks"]
path = namespace["path"]
start_sec = namespace["START"]
audio = namespace["audio"]
sr = namespace["SR"]
threshold = namespace["threshold"]

duration = len(audio) / sr

print("=== REAL PIPELINE VALIDATION ===")
print("Recording:", path.name)
print("Interval:", start_sec, start_sec + duration)
print("Duration:", duration)
print("Speech chunks:", len(chunks))
print("Energy threshold:", threshold)
print("VAD: temporary energy diagnostic")

assert len(chunks) == 17
assert abs(duration - 60.0) < 1e-6

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.reset_peak_memory_stats()

pipeline_started = time.perf_counter()

# Stage 1: Real ECAPA embeddings and diarization.

print("\n=== DIARIZATION ===")

started = time.perf_counter()

windows = make_windows(chunks)
embeddings = extract_embeddings(windows)

embedding_seconds = time.perf_counter() - started

assert embeddings.shape == (len(windows), 192)
assert np.isfinite(embeddings).all()

print("Windows:", len(windows))
print("Embedding shape:", embeddings.shape)
print("Embedding seconds:", round(embedding_seconds, 3))

turns_by_k = {}
diarization_times = {}

for k in (2, 3, 4):
    started = time.perf_counter()

    # Reuse real embeddings, not synthetic embeddings.
    with patch(
        "src.diarization.extract_embeddings",
        return_value=embeddings
    ):
        turns = diarize(chunks, n_speakers=k)

    elapsed = time.perf_counter() - started

    speakers = sorted({
        row["speaker_id"] for row in turns
    })

    assert len(speakers) == k

    turns_by_k[str(k)] = turns
    diarization_times[str(k)] = elapsed

    print(
        f"K={k}: {len(turns)} turns | "
        f"{speakers} | {elapsed:.3f}s"
    )

del embeddings

if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Stage 2: Real Whisper inference and alignment.

results = {}
all_review_items = []
transcript_lines = []

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}

for mode in ("baseline", "fine_tuned"):

    print(f"\n=== ASR: {mode} ===")

    started = time.perf_counter()

    segments, report = transcribe_with_report(
        chunks,
        model_id=mode
    )

    asr_seconds = time.perf_counter() - started

    assert len(report) == len(chunks)
    assert segments, f"No ASR segments for {mode}"

    assert {
        item["chunk_id"] for item in report
    } == set(chunk_lookup)

    for row in segments:
        chunk = chunk_lookup[row["chunk_id"]]

        assert row["model_id"] == mode
        assert row["text"].strip()
        assert row["end_sec"] > row["start_sec"]

        assert (
            row["start_sec"]
            >= chunk["start_sec"] - 1e-6
        )

        assert (
            row["end_sec"]
            <= chunk["end_sec"] + 1e-6
        )

    review_items = [
        item for item in report
        if item["review"]
    ]

    empty_chunks = [
        item["chunk_id"]
        for item in report
        if item["rows"] == 0
    ]

    for item in review_items:
        all_review_items.append({
            "model_id": mode,
            **item
        })

    print("ASR segments:", len(segments))
    print("ASR seconds:", round(asr_seconds, 3))
    print("Review chunks:", len(review_items))
    print("Chunks without text:", empty_chunks)

    for item in review_items:
        print(
            "REVIEW:",
            item["chunk_id"],
            item["review"]
        )

    results[mode] = {
        "asr_seconds": asr_seconds,
        "asr_segments": segments,
        "asr_report": report,
        "empty_chunks": empty_chunks,
        "alignment_by_k": {}
    }

    original_segments = deepcopy(segments)

    for k in (2, 3, 4):

        print(f"\n--- {mode} | K={k} ---")

        turns = turns_by_k[str(k)]
        original_turns = deepcopy(turns)

        started = time.perf_counter()

        aligned = align_segments(segments, turns)

        alignment_seconds = (
            time.perf_counter() - started
        )

        assert len(aligned) == len(segments)
        assert segments == original_segments
        assert turns == original_turns

        ordered_segments = sorted(
            segments,
            key=lambda row: (
                row["start_sec"],
                row["end_sec"]
            )
        )

        multi_speaker_segments = []

        for original, row in zip(
            ordered_segments, aligned
        ):
            # No ASR data may be lost or modified.
            for key, value in original.items():
                assert row[key] == value

            assert row["speaker_id"] in {
                t["speaker_id"] for t in turns
            } | {"Unknown"}

            overlapping_speakers = sorted({
                turn["speaker_id"]
                for turn in turns
                if overlap_duration(
                    row["start_sec"],
                    row["end_sec"],
                    turn["start_sec"],
                    turn["end_sec"]
                ) > 0
            })

            if len(overlapping_speakers) > 1:
                multi_speaker_segments.append({
                    "start_sec": row["start_sec"],
                    "end_sec": row["end_sec"],
                    "text": row["text"],
                    "assigned_speaker": row["speaker_id"],
                    "overlapping_speakers": overlapping_speakers
                })

        counts = dict(Counter(
            row["speaker_id"] for row in aligned
        ))

        unknown_count = counts.get("Unknown", 0)

        print("Aligned segments:", len(aligned))
        print("Speaker counts:", counts)
        print("Unknown segments:", unknown_count)
        print(
            "Multi-speaker segments:",
            len(multi_speaker_segments)
        )
        print(
            "Alignment seconds:",
            round(alignment_seconds, 6)
        )

        transcript_lines.append(
            f"\n=== {mode} | K={k} ==="
        )

        for row in aligned:
            line = (
                f'{row["start_sec"]:.3f} - '
                f'{row["end_sec"]:.3f} | '
                f'{row["speaker_id"]} | '
                f'{row["text"]}'
            )

            print(line)
            transcript_lines.append(line)

        results[mode]["alignment_by_k"][str(k)] = {
            "alignment_seconds": alignment_seconds,
            "speaker_counts": counts,
            "unknown_count": unknown_count,
            "multi_speaker_segments": multi_speaker_segments,
            "aligned_segments": aligned
        }

        print("ALIGNMENT CONTRACT: PASS")

# Stage 3: Save all results.

total_seconds = time.perf_counter() - pipeline_started

peak_gpu_gib = (
    torch.cuda.max_memory_allocated() / 1024**3
    if torch.cuda.is_available()
    else None
)

needs_review = bool(all_review_items) or any(
    item["empty_chunks"]
    or any(
        result["unknown_count"]
        or result["multi_speaker_segments"]
        for result in item["alignment_by_k"].values()
    )
    for item in results.values()
)

output = ROOT / "results" / "hana_alignment"
output.mkdir(parents=True, exist_ok=True)

json_path = output / "phase5_validation_results.json"
text_path = output / "phase5_validation_transcript.txt"

payload = {
    "recording": path.name,
    "start_sec": start_sec,
    "duration_sec": duration,
    "vad": "temporary_energy_diagnostic",
    "energy_threshold": threshold,
    "speech_chunks": len(chunks),
    "windows": len(windows),
    "embedding_seconds": embedding_seconds,
    "diarization_seconds_by_k": diarization_times,
    "turns_by_k": turns_by_k,
    "results": results,
    "review_items": all_review_items,
    "total_seconds": total_seconds,
    "peak_gpu_gib": peak_gpu_gib,
    "functional_status": "PASS",
    "review_status": "REVIEW" if needs_review else "CLEAR"
}

json_path.write_text(
    json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)

text_path.write_text(
    "\n".join(transcript_lines),
    encoding="utf-8"
)

print("\n=== FINAL SUMMARY ===")
print("Combinations tested: 6")
print("Total seconds:", round(total_seconds, 3))
print("Peak GPU GiB:", peak_gpu_gib)
print("ASR review items:", len(all_review_items))
print("Saved JSON:", json_path)
print("Saved transcript:", text_path)
print("REAL ALIGNMENT PIPELINE: PASS")
print("REVIEW STATUS:", payload["review_status"])
