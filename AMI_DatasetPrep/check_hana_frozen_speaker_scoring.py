"""Frozen held-out speaker evaluation: scoring only."""

from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import hashlib
import json
import math
import sys


ROOT = Path(
    "results/hana_speaker_evaluation/"
    "held_out_predictions/20261219_044157_430705"
)

PROTOCOL = Path(
    "results/hana_speaker_evaluation/"
    "frozen_protocol/20261219_043806_592676/"
    "speaker_evaluation_protocol.json"
)

MANIFEST_HASH = (
    "26edac38a909a642631060062794a51db172943f9327bef1a882bacda1dfbd7d"
)

PROTOCOL_HASH = (
    "d284b4985735885d6eb647c46b159e6e9dc956d3ed83f9d6b2f3eba9cb594db1"
)

RECORDINGS = [
    f"{session}{part}"
    for session in ("ES2004", "ES2014")
    for part in "abcd"
]

DURATION_KEYS = (
    "correct_speaker_sec",
    "speaker_confusion_sec",
    "missed_speech_sec",
    "false_alarm_sec",
    "excluded_overlap_sec",
    "reference_speech_sec",
    "predicted_speech_sec",
    "reference_silence_sec"
)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save(path, payload):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def verify_hashes(items):
    for name, digest in items.items():
        assert Path(name).is_file(), name
        assert sha256(name) == digest, name


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-6)


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def rates(m):
    correct = m["correct_speaker_sec"]
    confusion = m["speaker_confusion_sec"]
    missed = m["missed_speech_sec"]
    false_alarm = m["false_alarm_sec"]
    reference = m["reference_speech_sec"]
    predicted = m["predicted_speech_sec"]
    silence = m["reference_silence_sec"]

    return {
        "speaker_agreement": ratio(correct, reference),
        "conditional_speaker_accuracy": ratio(
            correct, correct + confusion
        ),
        "speech_recall": ratio(
            correct + confusion, reference
        ),
        "speech_precision": ratio(
            correct + confusion, predicted
        ),
        "missed_speech_rate": ratio(missed, reference),
        "speaker_confusion_rate": ratio(confusion, reference),
        "false_alarm_rate": ratio(false_alarm, silence),
    }


def verify_accounting(m, duration):

    for key in DURATION_KEYS:
        assert math.isfinite(m[key]), key
        assert m[key] >= -1e-8, key

    correct = m["correct_speaker_sec"]
    confusion = m["speaker_confusion_sec"]
    missed = m["missed_speech_sec"]
    false_alarm = m["false_alarm_sec"]

    assert close(
        correct + confusion + missed,
        m["reference_speech_sec"]
    )

    assert close(
        correct + confusion + false_alarm,
        m["predicted_speech_sec"]
    )

    assert close(
        m["reference_speech_sec"]
        + m["reference_silence_sec"]
        + m["excluded_overlap_sec"],
        duration
    )

    assert false_alarm <= m["reference_silence_sec"] + 1e-6

    for key, expected in rates(m).items():
        actual = m[key]

        if expected is None:
            assert actual is None, key
        else:
            assert actual is not None, key
            assert math.isclose(
                actual, expected,
                rel_tol=0, abs_tol=1e-8
            ), key


def main():

    if not __debug__:
        raise RuntimeError("Assertions must remain enabled.")

    # No annotations are loaded before these integrity checks.

    manifest_path = ROOT / "prediction_manifest.json"

    assert sha256(manifest_path) == MANIFEST_HASH
    assert sha256(PROTOCOL) == PROTOCOL_HASH

    manifest = load(manifest_path)
    protocol = load(PROTOCOL)
    config = load(ROOT / "run_config.json")

    assert manifest["status"] == "ALL_PREDICTIONS_SAVED"
    assert manifest["ground_truth_used"] is False
    assert manifest["recordings_completed"] == 8
    assert manifest["protocol_sha256"] == PROTOCOL_HASH

    assert protocol["scope"] == "speaker_diarization_only"
    assert protocol["status"] == "FROZEN_BEFORE_HELD_OUT_INFERENCE"

    assert sorted(manifest["recordings"]) == sorted(RECORDINGS)

    assert sorted(
        protocol["held_out_recordings"]
    ) == sorted(RECORDINGS)

    assert not (
        set(RECORDINGS) & set(protocol["validation_recordings"])
    )

    assert sha256(ROOT / "run_config.json") == (
        manifest["run_config_sha256"]
    )

    assert sha256("check_hana_frozen_speaker_test.py") == (
        manifest["runner_sha256"]
    )

    assert config["split"] == "test"
    assert config["stage"] == "predictions_only"
    assert config["reference_usage"] == "none"

    assert config["n_speakers"] == 4
    assert protocol["diarization"]["n_speakers"] == 4
    assert config["vad"] == protocol["vad"]

    for group in ("source_sha256", "ecapa_sha256"):
        assert config[group] == protocol[group]
        verify_hashes(protocol[group])

    environment = protocol["environment"]

    assert config["environment"] == environment
    assert sys.version == environment["python"]

    for package, expected in environment["packages"].items():
        assert version(package) == expected

    validation = protocol["validation_summary"]

    assert sha256(validation["path"]) == validation["sha256"]

    from src.vad_runtime import FINAL_CONFIG

    assert vars(FINAL_CONFIG) == protocol["vad"]

    assert set(manifest["prediction_sha256"]) == {
        r + "_predictions.json" for r in RECORDINGS
    }

    predictions = {}

    for recording in RECORDINGS:

        filename = recording + "_predictions.json"
        path = ROOT / filename

        assert sha256(path) == manifest["prediction_sha256"][filename]

        payload = load(path)

        assert payload["recording"] == recording
        assert payload["n_speakers"] == 4

        entry = protocol["held_out_audio_inventory"][recording]
        audio = Path(entry["path"])

        assert audio.stat().st_size == entry["size_bytes"]
        assert sha256(audio) == entry["sha256"]
        assert payload["source_audio_sha256"] == entry["sha256"]

        predictions[recording] = payload

    total_duration = math.fsum(
        p["duration_sec"] for p in predictions.values()
    )

    assert close(total_duration, manifest["total_duration_sec"])
    assert sum(p["chunks"] for p in predictions.values()) == 2742
    assert sum(len(p["turns"]) for p in predictions.values()) == 4118

    print("ALL PRE-SCORING INTEGRITY CHECKS: PASS")
    print("PREDICTIONS VERIFIED: 8/8")
    print("MODEL INFERENCE: NOT REQUIRED")

    # Reference scoring starts only after all predictions are verified.

    from src.speaker_evaluation import (
        load_reference_turns,
        load_word_reference_turns,
        evaluate_speakers,
    )

    annotations = Path("data/raw/annotations")

    assert annotations.is_dir()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output = (
        Path("results/hana_speaker_evaluation")
        / "held_out_evaluation"
        / stamp
    )

    output.mkdir(parents=True, exist_ok=False)

    runner_hash = sha256(Path(__file__).resolve())

    print("\nOUTPUT:", output.resolve(), flush=True)

    save(output / "run_config.json", {
        "split": "test",
        "stage": "scoring_only",
        "recordings": RECORDINGS,
        "prediction_directory": str(ROOT),
        "prediction_manifest_sha256": MANIFEST_HASH,
        "protocol_path": str(PROTOCOL),
        "protocol_sha256": PROTOCOL_HASH,
        "runner_sha256": runner_hash,
        "validation_summary_sha256": validation["sha256"],
        "evaluation": protocol["evaluation"],
        "n_speakers": 4,
        "model_inference_repeated": False,
        "standard_DER_claim": False
    })

    results = []
    reference_hashes = {}

    recording = None
    scope = None

    try:

        for recording in RECORDINGS:

            print(f"\n=== {recording} ===", flush=True)

            prediction = predictions[recording]
            duration = prediction["duration_sec"]
            turns = prediction["turns"]

            scores = {}

            for scope, loader, suffix in (
                ("word", load_word_reference_turns, "words.xml"),
                ("segment", load_reference_turns, "segments.xml")
            ):

                reference_files = sorted(
                    annotations.rglob(f"{recording}.*.{suffix}")
                )

                assert reference_files, (
                    f"Missing {scope} annotations: {recording}"
                )

                for path in reference_files:
                    reference_hashes[str(path)] = sha256(path)

                references = loader(annotations, recording)

                metrics = evaluate_speakers(
                    references,
                    turns,
                    start_sec=0,
                    end_sec=duration
                )

                verify_accounting(metrics, duration)

                scores[scope] = metrics

                agreement = metrics["speaker_agreement"]

                value = (
                    f"{agreement * 100:.4f}%"
                    if agreement is not None else "undefined"
                )

                print(
                    scope.upper(),
                    "| Reference entries:", len(references),
                    "| Speaker agreement:", value,
                    "| Accounting: PASS",
                    flush=True
                )

            save(output / f"{recording}_evaluation.json", {
                "recording": recording,
                "duration_sec": duration,
                "prediction_sha256": manifest[
                    "prediction_sha256"
                ][recording + "_predictions.json"],
                "scores": scores
            })

            results.append({
                "recording": recording,
                "duration_sec": duration,
                "scores": scores
            })

            print("RECORDING EVALUATION: COMPLETE", flush=True)

        assert len(results) == 8

        pooled = {}

        for scope in ("word", "segment"):

            totals = {
                key: math.fsum(
                    row["scores"][scope][key]
                    for row in results
                )
                for key in DURATION_KEYS
            }

            totals.update(rates(totals))

            verify_accounting(totals, total_duration)

            pooled[scope] = totals

        # Ensure no frozen inputs changed during scoring.

        assert sha256(manifest_path) == MANIFEST_HASH
        assert sha256(PROTOCOL) == PROTOCOL_HASH
        assert sha256(Path(__file__).resolve()) == runner_hash

        assert sha256(ROOT / "run_config.json") == (
            manifest["run_config_sha256"]
        )

        assert sha256("check_hana_frozen_speaker_test.py") == (
            manifest["runner_sha256"]
        )

        assert sha256(validation["path"]) == validation["sha256"]

        verify_hashes(protocol["source_sha256"])
        verify_hashes(protocol["ecapa_sha256"])
        verify_hashes(reference_hashes)

        for filename, digest in manifest["prediction_sha256"].items():
            assert sha256(ROOT / filename) == digest

        save(output / "held_out_evaluation_summary.json", {
            "status": "EVALUATION_COMPLETE",
            "split": "test",
            "recordings": RECORDINGS,
            "recordings_completed": 8,
            "total_duration_sec": total_duration,
            "prediction_manifest_sha256": MANIFEST_HASH,
            "protocol_sha256": PROTOCOL_HASH,
            "runner_sha256": runner_hash,
            "reference_sha256": reference_hashes,
            "per_recording": results,
            "pooled": pooled,
            "model_inference_repeated": False,
            "standard_DER_claim": False
        })

    except Exception as exc:

        save(output / "failure.json", {
            "status": "REVIEW_REQUIRED",
            "recording": recording,
            "reference_scope": scope,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "recordings_completed": len(results)
        })

        print("\nEVALUATION STOPPED: REVIEW REQUIRED")
        print("Partial evidence:", output.resolve())
        raise

    print("\nPOST-SCORING INTEGRITY: PASS")
    print("DURATION ACCOUNTING: PASS")

    print("\n=== FINAL POOLED HELD-OUT METRICS ===")

    for scope, metrics in pooled.items():

        print(f"\n--- {scope.upper()} ---")

        for key, value in metrics.items():

            if value is None:
                print(key, "undefined")

            elif key.endswith("_sec"):
                print(key, round(value, 6))

            else:
                print(key, f"{value * 100:.4f}%")

    print("\n=== FINAL SUMMARY ===")
    print("Recordings evaluated: 8/8")
    print("Reference scopes: word and segment")
    print("Duration:", total_duration)
    print("Model inference repeated: NO")
    print("Standard DER claim: NO")

    print(
        "Summary SHA256:",
        sha256(output / "held_out_evaluation_summary.json")
    )

    print("Saved:", output.resolve())
    print("FINAL HELD-OUT SPEAKER EVALUATION: COMPLETE")


if __name__ == "__main__":
    main()
