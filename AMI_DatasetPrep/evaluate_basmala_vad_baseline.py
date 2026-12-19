"""Baseline VAD evaluation on Train/Validation recordings only."""

import hashlib
import json
import math
import time

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.audio_preprocessing import preprocess_audio
from src.vad import detect_speech, VADConfig
from src.vad_reference import load_reference_intervals
from src.vad_evaluation import evaluate_vad, safe_ratio


ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "data/raw/audio/audio"
ANNOTATIONS = ROOT / "data/raw/annotations/annotations"

MEETINGS = [
    ("ES2002a", "train"),
    *[
        (session + part, "validation")
        for session in ("ES2003", "ES2011")
        for part in "abcd"
    ],
]

CONFIG = VADConfig()

PREPROCESS_CONFIG = {
    "normalize": True,
    "target_peak": 0.95,
    "silence_floor": 0.0001,
    "max_gain": 20.0,
}


def save_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            allow_nan=False,
        )


def percent(value):
    if value is None:
        return "N/A"
    return f"{100 * value:.2f}%"


def print_metrics(kind, metrics):

    print(
        f"  {kind:8s}"
        f" Precision={percent(metrics['precision'])}"
        f" Recall={percent(metrics['recall'])}"
        f" F1={percent(metrics['f1'])}"
    )

    print(
        f"           TP={metrics['tp_sec']:.3f}s"
        f" FP={metrics['fp_sec']:.3f}s"
        f" FN={metrics['fn_sec']:.3f}s"
        f" TN={metrics['tn_sec']:.3f}s"
    )


def validate_chunks(audio, chunks):

    previous_end = 0

    for chunk in chunks:

        start = round(chunk.start_sec * 16000)
        end = round(chunk.end_sec * 16000)

        assert 0 <= previous_end <= start < end
        assert end <= len(audio.audio_array)
        assert 0 < end - start <= 480000

        assert chunk.sample_rate == 16000
        assert chunk.channels == 1
        assert chunk.audio_array.dtype == np.float32
        assert len(chunk.audio_array) == end - start

        np.testing.assert_array_equal(
            chunk.audio_array,
            audio.audio_array[start:end],
        )

        previous_end = end


def run_meeting(meeting, split, output_dir):

    print(f"\n=== {meeting} | {split.upper()} ===")

    audio_path = AUDIO_DIR / f"{meeting}.Mix-Headset.wav"

    start = time.perf_counter()

    audio = preprocess_audio(
        audio_path,
        **PREPROCESS_CONFIG,
    )

    assert audio.sample_rate == 16000
    assert audio.channels == 1

    elapsed_preprocessing = time.perf_counter() - start

    start = time.perf_counter()

    chunks = detect_speech(audio, CONFIG)

    elapsed_vad = time.perf_counter() - start

    validate_chunks(audio, chunks)

    predicted = [
        (c.start_sec, c.end_sec)
        for c in chunks
    ]

    retained = sum(
        len(c.audio_array)
        for c in chunks
    ) / 16000

    prediction_record = {
        "meeting": meeting,
        "split": split,
        "source_file": audio_path.name,
        "source_bytes": audio_path.stat().st_size,
        "duration_sec": audio.duration_sec,
        "sample_rate": audio.sample_rate,
        "normalization_gain": audio.normalization_gain,
        "config": asdict(CONFIG),
        "chunk_count": len(chunks),
        "retained_sec": retained,
        "predicted_intervals": predicted,
        "preprocessing_seconds": elapsed_preprocessing,
        "vad_seconds": elapsed_vad,
    }

    # Preserve predictions before reference scoring.
    save_json(
        output_dir / f"{meeting}_predictions.json",
        prediction_record,
    )

    print("Duration:", round(audio.duration_sec, 3))
    print("Chunks:", len(chunks))
    print("Retained seconds:", round(retained, 3))
    print(
        "Retained percentage:",
        percent(retained / audio.duration_sec),
    )
    print("VAD seconds:", round(elapsed_vad, 3))
    print("Chunk contract: PASS")

    rows = []
    review_rows = []

    for kind in ["word", "segment"]:

        reference = load_reference_intervals(
            ANNOTATIONS,
            meeting,
            kind,
        )

        metrics = evaluate_vad(
            reference["intervals"],
            predicted,
            0.0,
            audio.duration_sec,
        )

        row = {
            "meeting": meeting,
            "split": split,
            "reference_kind": kind,
            "reference_count": len(reference["intervals"]),
            "reference_exclusions": reference["exclusions"],
            "chunk_count": len(chunks),
            **metrics,
        }

        rows.append(row)

        print_metrics(kind, metrics)

        if reference["exclusions"]:
            print("  Exclusions:", reference["exclusions"])

        if meeting == "ES2003a":

            # Use full-recording predictions, then score
            # the original 590-650 second window.
            review_metrics = evaluate_vad(
                reference["intervals"],
                predicted,
                590.0,
                650.0,
            )

            review_rows.append({
                "meeting": meeting,
                "reference_kind": kind,
                "start_sec": 590.0,
                "end_sec": 650.0,
                **review_metrics,
            })

    save_json(
        output_dir / f"{meeting}_evaluation.json",
        rows,
    )

    if review_rows:

        save_json(
            output_dir / "ES2003a_review_590_650.json",
            review_rows,
        )

        print("\n  SHARED REVIEW WINDOW: 590-650 seconds")

        for row in review_rows:
            print_metrics(
                row["reference_kind"],
                row,
            )

    return rows


def pooled_metrics(rows, reference_kind):

    selected = [
        row for row in rows
        if row["split"] == "validation"
        and row["reference_kind"] == reference_kind
    ]

    assert len(selected) == 8

    totals = {
        key: math.fsum(row[key] for row in selected)
        for key in [
            "tp_sec", "fp_sec", "fn_sec",
            "tn_sec", "duration_sec",
        ]
    }

    tp = totals["tp_sec"]
    fp = totals["fp_sec"]
    fn = totals["fn_sec"]
    tn = totals["tn_sec"]

    return {
        "reference_kind": reference_kind,
        "recordings": len(selected),
        **totals,
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "accuracy": safe_ratio(
            tp + tn,
            totals["duration_sec"],
        ),
        "miss_rate": safe_ratio(fn, tp + fn),
        "false_alarm_rate": safe_ratio(fp, fp + tn),
    }


def main():

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        ROOT / "results" /
        "basmala_vad_baseline" / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("Results directory:", output_dir)
    print("VAD configuration:", CONFIG)
    print("TEST RECORDINGS: EXCLUDED")

    source_hashes = {}

    for name in [
        "audio_preprocessing.py",
        "vad.py",
        "vad_reference.py",
        "vad_evaluation.py",
    ]:

        path = ROOT / "src" / name

        source_hashes[name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    save_json(
        output_dir / "run_config.json",
        {
            "vad": asdict(CONFIG),
            "preprocessing": PREPROCESS_CONFIG,
            "meetings": MEETINGS,
            "source_sha256": source_hashes,
        },
    )

    all_rows = []

    for meeting, split in MEETINGS:

        all_rows.extend(
            run_meeting(
                meeting,
                split,
                output_dir,
            )
        )

    pooled = [
        pooled_metrics(all_rows, kind)
        for kind in ["word", "segment"]
    ]

    save_json(
        output_dir / "all_evaluation_results.json",
        all_rows,
    )

    save_json(
        output_dir / "validation_pooled_metrics.json",
        pooled,
    )

    print("\n" + "=" * 60)
    print("POOLED VALIDATION RESULTS - 8 RECORDINGS")
    print("=" * 60)

    for row in pooled:
        print_metrics(
            row["reference_kind"],
            row,
        )

    print("\nTotal evaluated recordings:", len(MEETINGS))
    print("Reference evaluations:", len(all_rows))
    print("Saved results:", output_dir)
    print("BASELINE VAD EVALUATION COMPLETE")


if __name__ == "__main__":
    main()