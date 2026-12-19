"""Verify the frozen annotation-independent ASR protocol."""

from pathlib import Path
from importlib.metadata import version
from huggingface_hub import snapshot_download
import hashlib
import json
import torch

ROOT = Path(__file__).resolve().parent

PROTOCOL = (
    ROOT / "results/hana_asr_evaluation"
    / "frozen_protocol"
    / "20261219_054012_777533"
    / "asr_evaluation_protocol.json"
)

EXPECTED_HASH = (
    "f6687ac80d3731c59b43f5fa2971a4faa1c5aea853f32697ad2cb576cd7f8044"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def inventory(folder):
    return {
        p.relative_to(folder).as_posix(): sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def verify():
    assert PROTOCOL.is_file()

    assert sha256(PROTOCOL) == EXPECTED_HASH

    assert (
        (PROTOCOL.parent / "protocol.sha256")
        .read_text(encoding="utf-8").strip()
        == EXPECTED_HASH
    )

    protocol = json.loads(
        PROTOCOL.read_text(encoding="utf-8")
    )

    assert protocol["status"] == "FROZEN"

    assert protocol["test_recordings"] == [
        "ES2004a", "ES2004b", "ES2004c", "ES2004d",
        "ES2014a", "ES2014b", "ES2014c", "ES2014d"
    ]

    print("FROZEN PROTOCOL INTEGRITY: PASS")

    for name, expected in protocol["source_sha256"].items():
        assert sha256(ROOT / name) == expected, name

    print("SOURCE AND RUNNER INTEGRITY: PASS")

    baseline = protocol["baseline_model"]

    snapshot = Path(snapshot_download(
        repo_id=baseline["id"],
        local_files_only=True
    ))

    assert snapshot.name == baseline["revision"]

    assert inventory(snapshot) == baseline["files_sha256"]

    print("BASELINE MODEL INTEGRITY: PASS")

    adapter = protocol["fine_tuned_adapter"]

    assert inventory(
        ROOT / adapter["path"]
    ) == adapter["files_sha256"]

    print("FINE-TUNED ADAPTER INTEGRITY: PASS")

    environment = protocol["environment"]

    for package, expected in environment["packages"].items():
        assert version(package) == expected, package

    assert torch.cuda.is_available()
    assert torch.version.cuda == environment["cuda"]

    assert (
        torch.cuda.get_device_name(0)
        == environment["gpu"]
    )

    print("ENVIRONMENT INTEGRITY: PASS")

    validation = protocol["validation_pilot"]

    assert inventory(
        ROOT / validation["folder"]
    ) == validation["files_sha256"]

    print("VALIDATION EVIDENCE INTEGRITY: PASS")

    assert protocol["restrictions"] == {
        "reference_annotations_during_inference": False,
        "test_based_tuning": False,
        "training_allowed": False
    }

    print("EVALUATION RESTRICTIONS: PASS")
    print("\nASR FROZEN PROTOCOL VERIFICATION: PASS")

    return protocol


if __name__ == "__main__":
    verify()
