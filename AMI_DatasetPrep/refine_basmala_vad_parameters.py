"""Targeted VAD merge-gap refinement on Validation only."""

import time

from datetime import datetime
from dataclasses import replace, asdict

from compare_basmala_vad_parameters import (
    ROOT,
    AUDIO_DIR,
    ANNOTATIONS,
    MEETINGS,
    BASE_CONFIG,
    ADAPTIVE_FLOOR,
    PREPROCESS_CONFIG,
    frame_rms_p90,
    check_baseline,
    read_json,
    make_summary,
)

from evaluate_basmala_vad_baseline import (
    validate_chunks,
    save_json,
)

from src.audio_preprocessing import preprocess_audio
from src.vad import detect_speech
from src.vad_reference import load_reference_intervals
from src.vad_evaluation import evaluate_vad


PREVIOUS_RUN = (
    ROOT / "results" / "basmala_vad_comparison" /
    "20261219_022433_387255"
)

CANDIDATES = [
    ("fixed_001_gap020", "fixed", 0.001, 0.20),
    ("fixed_001_gap010", "fixed", 0.001, 0.10),
    ("fixed_002_gap020", "fixed", 0.002, 0.20),
    ("adaptive_010_gap020", "adaptive", 0.10, 0.20),
]


def main():

    check_baseline()

    previous = read_json(
        PREVIOUS_RUN / "pooled_comparison.json"
    )

    output = (
        ROOT / "results" /
        "basmala_vad_refinement" /
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("Output:", output)
    print("Validation only:", MEETINGS)

    save_json(
        output / "refinement_config.json",
        {
            "candidates": CANDIDATES,
            "base_config": asdict(BASE_CONFIG),
            "preprocessing": PREPROCESS_CONFIG,
            "previous_run": PREVIOUS_RUN.name,
            "adaptive_percentile": 90,
            "adaptive_floor": ADAPTIVE_FLOOR,
        },
    )

    rows = {
        name: [] for name, _, _, _ in CANDIDATES
    }

    reviews = {
        name: [] for name, _, _, _ in CANDIDATES
    }

    for meeting in MEETINGS:

        print("\nMEETING:", meeting)

        audio = preprocess_audio(
            AUDIO_DIR / f"{meeting}.Mix-Headset.wav",
            **PREPROCESS_CONFIG,
        )

        p90 = frame_rms_p90(audio)

        predictions = {}

        for name, mode, value, gap in CANDIDATES:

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
                merge_gap_sec=gap,
            )

            start = time.perf_counter()

            chunks = detect_speech(audio, config)

            elapsed = time.perf_counter() - start

            validate_chunks(audio, chunks)

            predictions[name] = {
                "threshold": threshold,
                "merge_gap_sec": gap,
                "chunk_count": len(chunks),
                "vad_seconds": elapsed,

                "intervals": [
                    (c.start_sec, c.end_sec)
                    for c in chunks
                ],
            }

            del chunks

            print(
                f" {name:23s}"
                f" chunks={predictions[name]['chunk_count']}"
                f" time={elapsed:.2f}s",
                flush=True,
            )

        save_json(
            output / f"{meeting}_predictions.json",
            predictions,
        )

        references = {
            kind: load_reference_intervals(
                ANNOTATIONS,
                meeting,
                kind,
            )
            for kind in ["word", "segment"]
        }

        meeting_results = []

        for name, pred in predictions.items():

            for kind, reference in references.items():

                metrics = evaluate_vad(
                    reference["intervals"],
                    pred["intervals"],
                    0.0,
                    audio.duration_sec,
                )

                row = {
                    "candidate": name,
                    "meeting": meeting,
                    "split": "validation",
                    "reference_kind": kind,
                    "threshold": pred["threshold"],
                    "merge_gap_sec": pred["merge_gap_sec"],
                    "chunk_count": pred["chunk_count"],
                    "reference_exclusions": reference["exclusions"],
                    **metrics,
                }

                rows[name].append(row)
                meeting_results.append(row)

                if meeting == "ES2003a":

                    review = evaluate_vad(
                        reference["intervals"],
                        pred["intervals"],
                        590.0,
                        650.0,
                    )

                    reviews[name].append({
                        "reference_kind": kind,
                        **review,
                    })

        save_json(
            output / f"{meeting}_evaluation.json",
            meeting_results,
        )

    new_summary = []

    for name, _, _, _ in CANDIDATES:

        summary = make_summary(
            name,
            rows[name],
            reviews[name],
        )

        word_rows = [
            row
            for row in rows[name]
            if row["reference_kind"] == "word"
        ]

        summary["total_chunks"] = sum(
            row["chunk_count"]
            for row in word_rows
        )

        new_summary.append(summary)

    combined = sorted(
        previous + new_summary,
        key=lambda x: x["mean_reference_f1"],
        reverse=True,
    )

    save_json(
        output / "refinement_results.json",
        rows,
    )

    save_json(
        output / "combined_comparison.json",
        combined,
    )

    print("\n=== FINAL COMPARISON ===")

    for item in combined:

        w = item["word"]
        s = item["segment"]

        print("\nCandidate:", item["candidate"])

        print(
            f" Word: P={w['precision']:.2%}"
            f" R={w['recall']:.2%}"
            f" F1={w['f1']:.2%}"
        )

        print(
            f" Segment: P={s['precision']:.2%}"
            f" R={s['recall']:.2%}"
            f" F1={s['f1']:.2%}"
        )

        print(
            " Mean F1:",
            f"{item['mean_reference_f1']:.2%}",
        )

        print(
            " Worst word recall:",
            f"{item['worst_word_recall']:.2%}",
        )

        print(
            " Worst segment recall:",
            f"{item['worst_segment_recall']:.2%}",
        )

        print(
            " Word missed:",
            round(w["fn_sec"], 3),
        )

        print(
            " Word false alarm:",
            round(w["fp_sec"], 3),
        )

        if "total_chunks" in item:
            print(" Total chunks:", item["total_chunks"])

        for review in item["review_window"]:
            print(
                " Review", review["reference_kind"],
                "Missed:", round(review["fn_sec"], 3),
                "False alarm:", round(review["fp_sec"], 3),
            )

    print("\nNew runs:", len(MEETINGS) * len(CANDIDATES))
    print("Highest mean F1:", combined[0]["candidate"])
    print("Results:", output)
    print("REFINEMENT COMPLETE")


if __name__ == "__main__":
    main()