"""Scoring-only evaluation for annotation-independent ASR."""

from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
import jiwer

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "results/hana_asr_evaluation"

RECORDINGS = (
    "ES2004a", "ES2004b", "ES2004c", "ES2004d",
    "ES2014a", "ES2014b", "ES2014c", "ES2014d",
)

MODES = ("baseline", "fine_tuned")

RUNNER_HASH = (
    "95bbe3a6b9335812ead1a906fd3362e690062ef9ab76fc518629f34d18d30b9e"
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    text = re.sub(r"[^\w\s']", "", text.lower())
    return " ".join(text.split())


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(
            data, f, indent=2,
            ensure_ascii=False, allow_nan=False
        )


def load_predictions(recording):
    parent = BASE / "held_out_predictions" / recording

    folders = sorted(p for p in parent.iterdir() if p.is_dir())

    assert len(folders) == 1, (
        f"{recording}: expected exactly one prediction run"
    )

    folder = folders[0]

    config = load(folder / "run_config.json")
    summary = load(folder / "prediction_summary.json")

    assert config["split"] == "test"
    assert config["recording"] == recording
    assert config["runner_sha256"] == RUNNER_HASH
    assert config["reference_used"] is False
    assert config["retry"] is False
    assert config["max_new_tokens"] == 225
    assert config["num_beams"] == 1
    assert config["do_sample"] is False
    assert config["no_repeat_ngram_size"] == 0
    assert config["return_timestamps"] is True

    predictions = {}
    boundaries = {}
    hashes = {}

    for mode in MODES:
        path = folder / f"{mode}_predictions.json"

        hashes[mode] = sha256(path)

        assert hashes[mode] == summary[mode]["prediction_sha256"]

        rows = load(path)

        n = config["chunk_count"]

        assert n > 0
        assert len(rows) == n == summary[mode]["chunks"]

        assert [r["chunk_id"] for r in rows] == list(
            range(1, n + 1)
        )

        previous = 0.0

        for row in rows:
            a = row["start_sec"]
            b = row["end_sec"]

            assert 0 <= previous <= a < b
            assert b <= config["duration_sec"] + 1e-6
            assert b - a <= 30.000001

            assert math.isfinite(row["processing_seconds"])
            assert row["processing_seconds"] >= 0

            assert row["text"] == " ".join(
                p[2] for p in row["parts"]
            )

            previous = b

        boundaries[mode] = [
            (r["chunk_id"], r["start_sec"], r["end_sec"])
            for r in rows
        ]

        predictions[mode] = normalize(
            " ".join(r["text"] for r in rows)
        )

        elapsed = sum(r["processing_seconds"] for r in rows)

        assert math.isclose(
            elapsed,
            summary[mode]["inference_seconds"],
            abs_tol=1e-6
        )

        assert sum(
            not r["text"].strip() for r in rows
        ) == summary[mode]["empty_chunks"]

    assert boundaries["baseline"] == boundaries["fine_tuned"]

    return {
        "folder": str(folder.relative_to(ROOT)),
        "config": config,
        "summary": summary,
        "predictions": predictions,
        "prediction_hashes": hashes,
        "config_sha256": sha256(folder / "run_config.json"),
        "summary_sha256": sha256(
            folder / "prediction_summary.json"
        ),
    }


def load_reference(recording):
    words = []
    skipped = Counter()
    counts = Counter()
    hashes = {}

    for speaker in "ABCD":
        path = (
            ROOT / "data/raw/annotations/words"
            / f"{recording}.{speaker}.words.xml"
        )

        hashes[path.name] = sha256(path)

        for index, node in enumerate(ET.parse(path).getroot()):
            tag = node.tag.rsplit("}", 1)[-1]

            if tag != "w":
                skipped[tag] += 1
                continue

            if node.get("punc") == "true":
                skipped["punctuation"] += 1
                continue

            text = normalize("".join(node.itertext()))

            if not text:
                skipped["empty_word"] += 1
                continue

            if (
                node.get("starttime") is None
                or node.get("endtime") is None
            ):
                skipped["missing_timestamp"] += 1
                continue

            start = float(node.get("starttime"))
            end = float(node.get("endtime"))

            assert math.isfinite(start)
            assert math.isfinite(end)
            assert 0 <= start <= end

            words.append((start, speaker, index, text))

            counts[speaker] += 1

            if node.get("trunc") == "true":
                counts["truncated_retained"] += 1

    words.sort(key=lambda w: (w[0], w[1], w[2]))

    reference = " ".join(w[3] for w in words)

    assert reference
    assert jiwer.wer(reference, reference) == 0
    assert jiwer.wer(reference, "") == 1

    return reference, dict(counts), dict(skipped), hashes


def score(reference, hypothesis, seconds):
    result = jiwer.process_words(reference, hypothesis)

    n = result.hits + result.substitutions + result.deletions

    errors = (
        result.substitutions
        + result.deletions
        + result.insertions
    )

    assert n == len(reference.split())
    assert n > 0
    assert math.isclose(result.wer, errors / n)

    return {
        "reference_words": n,
        "hypothesis_words": len(hypothesis.split()),
        "hits": result.hits,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "total_errors": errors,
        "wer_percent": 100 * errors / n,
        "inference_seconds": seconds,
    }


def main():
    assert sha256(
        ROOT / "check_hana_asr_meeting_test.py"
    ) == RUNNER_HASH

    # Verify all predictions before accessing references.
    verified = {}

    for recording in RECORDINGS:
        verified[recording] = load_predictions(recording)
        print(recording, "| PREDICTION INTEGRITY: PASS")

    print("ALL PREDICTIONS VERIFIED: PASS")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output = BASE / "held_out_evaluation" / stamp
    output.mkdir(parents=True, exist_ok=False)

    per_recording = []

    for recording in RECORDINGS:
        data = verified[recording]

        reference, counts, skipped, hashes = load_reference(
            recording
        )

        row = {
            "recording": recording,
            "duration_sec": data["config"]["duration_sec"],
            "chunk_count": data["config"]["chunk_count"],
            "reference_counts": counts,
            "reference_skipped": skipped,
            "reference_sha256": hashes,
            "prediction_folder": data["folder"],
            "prediction_sha256": data["prediction_hashes"],
            "config_sha256": data["config_sha256"],
            "prediction_summary_sha256": data["summary_sha256"],
            "metrics": {},
        }

        for mode in MODES:
            row["metrics"][mode] = score(
                reference,
                data["predictions"][mode],
                data["summary"][mode]["inference_seconds"],
            )

        save(output / f"{recording}_evaluation.json", row)
        per_recording.append(row)

        print(
            recording,
            "| Baseline WER:",
            round(row["metrics"]["baseline"]["wer_percent"], 4),
            "| Fine-tuned WER:",
            round(row["metrics"]["fine_tuned"]["wer_percent"], 4),
            flush=True
        )

    pooled = {}

    fields = (
        "reference_words", "hypothesis_words",
        "hits", "substitutions", "deletions",
        "insertions", "total_errors", "inference_seconds",
    )

    duration = sum(r["duration_sec"] for r in per_recording)

    for mode in MODES:
        totals = {
            key: sum(r["metrics"][mode][key] for r in per_recording)
            for key in fields
        }

        totals["wer_percent"] = (
            100 * totals["total_errors"]
            / totals["reference_words"]
        )

        totals["asr_rtf"] = totals["inference_seconds"] / duration

        pooled[mode] = totals

    baseline = pooled["baseline"]["wer_percent"]
    fine = pooled["fine_tuned"]["wer_percent"]

    assert len(per_recording) == 8

    assert (
        pooled["baseline"]["reference_words"]
        == pooled["fine_tuned"]["reference_words"]
    )

    result = {
        "status": "EVALUATION_COMPLETE",
        "split": "test",
        "recordings_completed": len(per_recording),
        "total_duration_sec": duration,
        "total_chunks": sum(r["chunk_count"] for r in per_recording),
        "prediction_runner_sha256": RUNNER_HASH,
        "scoring_runner_sha256": sha256(Path(__file__)),
        "metric": "chronologically_serialized_meeting_wer",
        "reference_used_during_inference": False,
        "model_inference_repeated": False,
        "per_recording": per_recording,
        "pooled": pooled,
        "absolute_wer_reduction_pp": baseline - fine,
        "relative_wer_reduction_percent": (
            100 * (baseline - fine) / baseline
            if baseline > 0 else None
        ),
    }

    target = output / "held_out_asr_evaluation_summary.json"

    save(target, result)

    print("\n=== POOLED METRICS ===")
    print(json.dumps(pooled, indent=2))

    print("OUTPUT:", output)
    print("SUMMARY SHA256:", sha256(target))
    print("HELD-OUT ASR SCORING: COMPLETE")


if __name__ == "__main__":
    main()
