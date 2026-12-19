"""Compare fixed and adaptive VAD thresholds on Validation only."""

import hashlib
import json
import time

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from src.audio_preprocessing import preprocess_audio
from src.vad import detect_speech, VADConfig
from src.vad_reference import load_reference_intervals
from src.vad_evaluation import evaluate_vad

from evaluate_basmala_vad_baseline import (
    validate_chunks,
    pooled_metrics,
    save_json,
    PREPROCESS_CONFIG,
)


ROOT = Path(__file__).resolve().parent

AUDIO_DIR = ROOT / "data/raw/audio/audio"
ANNOTATIONS = ROOT / "data/raw/annotations/annotations"

BASELINE_DIR = (
    ROOT / "results" / "basmala_vad_baseline" /
    "20261219_022052_036210"
)

MEETINGS = [
    session + part
    for session in ["ES2003", "ES2011"]
    for part in "abcd"
]

BASE_CONFIG = VADConfig()

CANDIDATES = [
    ("fixed_005", "fixed", 0.005),
    ("fixed_002", "fixed", 0.002),
    ("fixed_001", "fixed", 0.001),
    ("adaptive_010", "adaptive", 0.10),
    ("adaptive_020", "adaptive", 0.20),
    ("adaptive_040", "adaptive", 0.40),
]

ADAPTIVE_FLOOR = 0.001


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def check_baseline():

    config = read_json(
        BASELINE_DIR / "run_config.json"
    )

    for name, expected in config["source_sha256"].items():

        actual = hashlib.sha256(
            (ROOT / "src" / name).read_bytes()
        ).hexdigest()

        if actual != expected:
            raise RuntimeError(
                f"Source changed since baseline: {name}"
            )

    print("Baseline source compatibility: PASS")


def frame_rms_p90(audio):

    y = audio.audio_array
    sr = audio.sample_rate

    frame_size = round(
        BASE_CONFIG.frame_ms * sr / 1000
    )

    hop_size = round(
        BASE_CONFIG.hop_ms * sr / 1000
    )

    def frame_rms():

        for start in range(0, len(y), hop_size):

            end = min(
                start + frame_size,
                len(y),
            )

            frame = y[start:end].astype(
                np.float64,
                copy=False,
            )

            yield np.sqrt(
                np.mean(frame * frame)
            )

    rms_values = np.fromiter(
        frame_rms(),
        dtype=np.float64,
    )

    return float(
        np.percentile(rms_values, 90)
    )


def make_summary(name, rows, review):

    word = pooled_metrics(rows, "word")
    segment = pooled_metrics(rows, "segment")

    worst_word_recall = min(
        r["recall"]
        for r in rows
        if r["split"] == "validation"
        and r["reference_kind"] == "word"
    )

    worst_segment_recall = min(
        r["recall"]
        for r in rows
        if r["split"] == "validation"
        and r["reference_kind"] == "segment"
    )

    return {
        "candidate": name,
        "word": word,
        "segment": segment,

        "mean_reference_f1": (
            word["f1"] + segment["f1"]
        ) / 2,

        "worst_word_recall": worst_word_recall,
        "worst_segment_recall": worst_segment_recall,

        "review_window": review,
    }


def main():

    check_baseline()

    output = (
        ROOT / "results" /
        "basmala_vad_comparison" /
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("Results directory:", output)
    print("Validation recordings:", len(MEETINGS))
    print("New configurations:", len(CANDIDATES))
    print("Test recordings: EXCLUDED")

    save_json(
        output / "comparison_config.json",
        {
            "meetings": MEETINGS,
            "candidates": CANDIDATES,
            "adaptive_percentile": 90,
            "adaptive_floor": ADAPTIVE_FLOOR,
            "preprocessing": PREPROCESS_CONFIG,
            "baseline_run": BASELINE_DIR.name,
            "selection_metric": (
                "mean of pooled word and segment F1"
            ),
        },
    )

    all_results = {
        name: [] for name, _, _ in CANDIDATES
    }

    review_results = {
        name: [] for name, _, _ in CANDIDATES
    }

    for meeting in MEETINGS:

        print("\n" + "=" * 60)
        print("MEETING:", meeting)
        print("=" * 60)

        audio = preprocess_audio(
            AUDIO_DIR / f"{meeting}.Mix-Headset.wav",
            **PREPROCESS_CONFIG,
        )

        p90 = frame_rms_p90(audio)

        print("RMS P90:", round(p90, 8))

        meeting_predictions = {}

        for name, mode, value in CANDIDATES:

            threshold = (
                value if mode == "fixed"
                else max(
                    ADAPTIVE_FLOOR,
                    value * p90,
                )
            )

            config = replace(
                BASE_CONFIG,
                energy_threshold=threshold,
            )

            start = time.perf_counter()

            chunks = detect_speech(
                audio,
                config,
            )

            elapsed = time.perf_counter() - start

            validate_chunks(audio, chunks)

            meeting_predictions[name] = {
                "threshold": threshold,
                "chunk_count": len(chunks),
                "vad_seconds": elapsed,

                "intervals": [
                    (c.start_sec, c.end_sec)
                    for c in chunks
                ],
            }

            del chunks

            print(
                f"{name:15s}"
                f" threshold={threshold:.6f}"
                f" chunks={meeting_predictions[name]['chunk_count']}"
                f" time={elapsed:.2f}s",
                flush=True,
            )

        # Save audio-only predictions before reading references.
        save_json(
            output / f"{meeting}_predictions.json",
            meeting_predictions,
        )

        references = {
            kind: load_reference_intervals(
                ANNOTATIONS,
                meeting,
                kind,
            )
            for kind in ["word", "segment"]
        }

        meeting_scores = []

        for name, prediction in meeting_predictions.items():

            for kind, reference in references.items():

                metrics = evaluate_vad(
                    reference["intervals"],
                    prediction["intervals"],
                    0.0,
                    audio.duration_sec,
                )

                row = {
                    "candidate": name,
                    "meeting": meeting,
                    "split": "validation",
                    "reference_kind": kind,
                    "threshold": prediction["threshold"],
                    "chunk_count": prediction["chunk_count"],
                    "reference_exclusions": reference["exclusions"],
                    **metrics,
                }

                all_results[name].append(row)
                meeting_scores.append(row)

                if meeting == "ES2003a":

                    review = evaluate_vad(
                        reference["intervals"],
                        prediction["intervals"],
                        590.0,
                        650.0,
                    )

                    review_results[name].append({
                        "reference_kind": kind,
                        **review,
                    })

        save_json(
            output / f"{meeting}_evaluation.json",
            meeting_scores,
        )

    summary = [
        make_summary(
            "baseline_010",
            read_json(
                BASELINE_DIR /
                "all_evaluation_results.json"
            ),
            read_json(
                BASELINE_DIR /
                "ES2003a_review_590_650.json"
            ),
        )
    ]

    for name, _, _ in CANDIDATES:

        summary.append(
            make_summary(
                name,
                all_results[name],
                review_results[name],
            )
        )

    summary.sort(
        key=lambda x: x["mean_reference_f1"],
        reverse=True,
    )

    save_json(
        output / "all_candidate_results.json",
        all_results,
    )

    save_json(
        output / "pooled_comparison.json",
        summary,
    )

    print("\n" + "=" * 60)
    print("POOLED VALIDATION COMPARISON")
    print("=" * 60)

    for row in summary:

        w = row["word"]
        s = row["segment"]

        print("\nCandidate:", row["candidate"])

        print(
            f" Word:    P={w['precision']:.2%}"
            f" R={w['recall']:.2%}"
            f" F1={w['f1']:.2%}"
        )

        print(
            f" Segment: P={s['precision']:.2%}"
            f" R={s['recall']:.2%}"
            f" F1={s['f1']:.2%}"
        )

        print(
            " Mean reference F1:",
            f"{row['mean_reference_f1']:.2%}",
        )

        print(
            " Worst word recall:",
            f"{row['worst_word_recall']:.2%}",
        )

        print(
            " Worst segment recall:",
            f"{row['worst_segment_recall']:.2%}",
        )

        print(
            " Word missed speech:",
            round(w["fn_sec"], 3),
            "seconds",
        )

        print(
            " Word false alarm:",
            round(w["fp_sec"], 3),
            "seconds",
        )

        print(" Review window 590-650:")

        for review in row["review_window"]:
            print(
                " ",
                review["reference_kind"],
                "F1=", round(
                    review["f1"] * 100, 2
                ),
                "Missed=", round(
                    review["fn_sec"], 3
                ),
                "False alarm=", round(
                    review["fp_sec"], 3
                ),
            )

    print("\nNew candidate runs:", 8 * len(CANDIDATES))
    print("Top F1 candidate:", summary[0]["candidate"])
    print("Saved results:", output)
    print("PARAMETER COMPARISON COMPLETE")
    print("Final configuration selection remains pending.")


if __name__ == "__main__":
    main()