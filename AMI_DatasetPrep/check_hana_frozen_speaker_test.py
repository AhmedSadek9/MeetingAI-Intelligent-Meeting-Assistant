"""Frozen held-out speaker diarization: predictions only."""

from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import hashlib
import json
import math
import sys
import time


PROTOCOL_PATH = Path(
    "results/hana_speaker_evaluation/frozen_protocol/"
    "20261219_043806_592676/speaker_evaluation_protocol.json"
)

EXPECTED_PROTOCOL_SHA256 = (
    "d284b4985735885d6eb647c46b159e6e9dc956d3ed83f9d6b2f3eba9cb594db1"
)

TEST_RECORDINGS = [
    f"{session}{part}"
    for session in ("ES2004", "ES2014")
    for part in "abcd"
]

VALIDATION_RECORDINGS = [
    f"{session}{part}"
    for session in ("ES2003", "ES2011")
    for part in "abcd"
]


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def save(path, payload):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def verify_hashes(items):
    for name, expected in items.items():
        path = Path(name)

        assert path.is_file(), f"Missing file: {path}"
        assert sha256(path) == expected, f"Changed file: {path}"


def main():

    if not __debug__:
        raise RuntimeError("Run without Python optimization.")

    assert Path("src/diarization.py").is_file()
    assert sha256(PROTOCOL_PATH) == EXPECTED_PROTOCOL_SHA256

    protocol = json.loads(
        PROTOCOL_PATH.read_text(encoding="utf-8-sig")
    )

    assert protocol["status"] == "FROZEN_BEFORE_HELD_OUT_INFERENCE"
    assert protocol["scope"] == "speaker_diarization_only"

    print("FROZEN PROTOCOL INTEGRITY: PASS")

    assert set(protocol["validation_recordings"]) == set(
        VALIDATION_RECORDINGS
    )

    assert set(protocol["held_out_recordings"]) == set(
        TEST_RECORDINGS
    )

    assert len(protocol["held_out_recordings"]) == 8

    assert not (
        set(VALIDATION_RECORDINGS) & set(TEST_RECORDINGS)
    )

    print("SPLIT ISOLATION: PASS")

    verify_hashes(protocol["source_sha256"])
    verify_hashes(protocol["ecapa_sha256"])

    validation = protocol["validation_summary"]

    assert sha256(validation["path"]) == validation["sha256"]

    print("SOURCE, MODEL AND VALIDATION INTEGRITY: PASS")

    environment = protocol["environment"]

    assert sys.version == environment["python"]

    for package, expected in environment["packages"].items():
        assert version(package) == expected, (
            f"Changed package: {package}"
        )

    print("ENVIRONMENT INTEGRITY: PASS")

    assert protocol["diarization"]["n_speakers"] == 4

    inventory = protocol["held_out_audio_inventory"]

    assert set(inventory) == set(TEST_RECORDINGS)

    print("\n=== VERIFY ALL HELD-OUT AUDIO ===")

    for recording in TEST_RECORDINGS:

        entry = inventory[recording]
        path = Path(entry["path"])

        assert path.is_file()
        assert path.name == f"{recording}.Mix-Headset.wav"
        assert path.resolve().is_relative_to(
            Path("data/raw/audio").resolve()
        )

        assert path.stat().st_size == entry["size_bytes"]
        assert sha256(path) == entry["sha256"]

        print(recording, "PASS", flush=True)

    from src.vad_runtime import prepare_runtime_audio, FINAL_CONFIG
    from src.diarization import diarize

    assert vars(FINAL_CONFIG) == protocol["vad"]

    print("\nFINAL VAD CONFIGURATION: PASS")
    print("SPEAKER COUNT: 4")
    print("GROUND TRUTH USAGE: NONE")

    runner_path = Path(__file__).resolve()
    runner_hash = sha256(runner_path)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    root = (
        Path("results/hana_speaker_evaluation")
        / "held_out_predictions"
        / stamp
    )

    root.mkdir(parents=True, exist_ok=False)

    save(root / "run_config.json", {
        "split": "test",
        "stage": "predictions_only",
        "recordings": TEST_RECORDINGS,
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "runner_sha256": runner_hash,
        "n_speakers": 4,
        "vad": vars(FINAL_CONFIG),
        "source_sha256": protocol["source_sha256"],
        "ecapa_sha256": protocol["ecapa_sha256"],
        "environment": environment,
        "reference_usage": "none"
    })

    print("\nOUTPUT:", root.resolve(), flush=True)

    summary = []
    prediction_hashes = {}

    for recording in TEST_RECORDINGS:

        print(f"\n=== {recording} ===", flush=True)

        entry = inventory[recording]
        path = Path(entry["path"])

        assert sha256(path) == entry["sha256"]

        started = time.perf_counter()

        audio, chunks = prepare_runtime_audio(path)

        duration = float(audio.duration_sec)

        assert math.isfinite(duration) and duration > 0

        retained = sum(
            len(chunk["audio_array"]) / 16000
            for chunk in chunks
        )

        print("Duration:", round(duration, 3))
        print("Chunks:", len(chunks))
        print("Retained seconds:", round(retained, 3))
        print("Running ECAPA + K-means...", flush=True)

        turns = diarize(chunks, n_speakers=4)

        elapsed = time.perf_counter() - started

        previous_end = 0.0

        for turn in turns:

            start = float(turn["start_sec"])
            end = float(turn["end_sec"])

            assert math.isfinite(start)
            assert math.isfinite(end)
            assert 0 <= start < end <= duration + 1e-6
            assert start >= previous_end - 1e-6

            assert turn["speaker_id"] in {
                "Speaker 1", "Speaker 2",
                "Speaker 3", "Speaker 4"
            }

            previous_end = end

        output = root / f"{recording}_predictions.json"

        save(output, {
            "recording": recording,
            "source_audio_sha256": entry["sha256"],
            "duration_sec": duration,
            "chunks": len(chunks),
            "retained_sec": retained,
            "elapsed_sec": elapsed,
            "n_speakers": 4,
            "turns": turns
        })

        prediction_hashes[output.name] = sha256(output)

        summary.append({
            "recording": recording,
            "duration_sec": duration,
            "chunks": len(chunks),
            "retained_sec": retained,
            "predicted_turns": len(turns),
            "elapsed_sec": elapsed
        })

        print("Predicted turns:", len(turns))
        print("Prediction seconds:", round(elapsed, 3))
        print("PREDICTIONS SAVED", flush=True)

    assert len(summary) == 8
    assert len(prediction_hashes) == 8

    assert sha256(PROTOCOL_PATH) == EXPECTED_PROTOCOL_SHA256
    assert sha256(runner_path) == runner_hash

    verify_hashes(protocol["source_sha256"])
    verify_hashes(protocol["ecapa_sha256"])

    for name, expected in prediction_hashes.items():
        assert sha256(root / name) == expected

    print("\nPOST-INFERENCE INTEGRITY: PASS")

    manifest = {
        "status": "ALL_PREDICTIONS_SAVED",
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "runner_sha256": runner_hash,
        "run_config_sha256": sha256(root / "run_config.json"),
        "recordings_completed": len(summary),
        "recordings": TEST_RECORDINGS,
        "prediction_sha256": prediction_hashes,
        "total_duration_sec": sum(
            row["duration_sec"] for row in summary
        ),
        "total_chunks": sum(
            row["chunks"] for row in summary
        ),
        "total_predicted_turns": sum(
            row["predicted_turns"] for row in summary
        ),
        "total_prediction_seconds": sum(
            row["elapsed_sec"] for row in summary
        ),
        "per_recording": summary,
        "ground_truth_used": False
    }

    save(root / "prediction_manifest.json", manifest)

    print("\n=== HELD-OUT PREDICTION SUMMARY ===")
    print("Recordings completed:", len(summary), "/ 8")
    print("Total duration:", manifest["total_duration_sec"])
    print("Total chunks:", manifest["total_chunks"])
    print("Total turns:", manifest["total_predicted_turns"])
    print("Total prediction seconds:", round(
        manifest["total_prediction_seconds"], 3
    ))

    print("Manifest SHA256:", sha256(
        root / "prediction_manifest.json"
    ))

    print("Saved:", root.resolve())
    print("HELD-OUT PREDICTIONS: COMPLETE")
    print("GROUND TRUTH EVALUATION: NOT STARTED")


if __name__ == "__main__":
    main()
