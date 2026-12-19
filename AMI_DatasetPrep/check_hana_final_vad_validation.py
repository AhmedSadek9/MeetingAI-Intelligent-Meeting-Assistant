from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import argparse
import hashlib
import json
import sys
import time

from src.vad_runtime import prepare_runtime_audio, FINAL_CONFIG
from src.diarization import diarize
from src.speaker_evaluation import (
    load_reference_turns,
    load_word_reference_turns,
    evaluate_speakers,
)

ALLOWED = [
    prefix + part
    for prefix in ("ES2003", "ES2011")
    for part in "abcd"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--recordings",
    nargs="+",
    choices=ALLOWED,
    required=True
)

args = parser.parse_args()

assert len(args.recordings) == len(set(args.recordings))

def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()

def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(
            data, f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

sources = [
    "src/audio_preprocessing.py",
    "src/vad.py",
    "src/vad_runtime.py",
    "src/diarization.py",
    "src/speaker_evaluation.py",
    "check_hana_final_vad_validation.py"
]

model_files = sorted(
    p for p in Path("models/ecapa").iterdir()
    if p.is_file() and not p.is_symlink()
)

assert model_files, "ECAPA model files missing"

fingerprints = {
    p: sha256(p)
    for p in sources
}

model_hashes = {
    str(p): sha256(p)
    for p in model_files
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

root = (
    Path("results/hana_speaker_evaluation")
    / "final_vad_validation"
    / stamp
)

root.mkdir(parents=True, exist_ok=False)

config = {
    "split": "validation",
    "recordings": args.recordings,
    "n_speakers": 4,
    "vad": vars(FINAL_CONFIG),
    "source_sha256": fingerprints,
    "ecapa_sha256": model_hashes,
    "python": sys.version,
    "packages": {
        p: version(p)
        for p in (
            "numpy",
            "scipy",
            "soundfile",
            "torch",
            "speechbrain",
            "scikit-learn"
        )
    },
    "reference_scopes": ["word", "segment"],
    "protocol": "custom_single_speaker_agreement",
    "overlap_policy": "exclude_simultaneous_reference_speakers"
}

save(root / "run_config.json", config)

print("OUTPUT:", root.resolve(), flush=True)

summary = []

for recording in args.recordings:

    print(f"\n=== {recording} ===", flush=True)

    paths = list(
        Path("data/raw/audio").rglob(
            f"{recording}.Mix-Headset.wav"
        )
    )

    assert len(paths) == 1, "Missing or duplicate audio"

    path = paths[0]

    started = time.perf_counter()

    audio, chunks = prepare_runtime_audio(path)

    duration = audio.duration_sec

    print("Duration:", round(duration, 3))
    print("Chunks:", len(chunks))

    retained = sum(
        len(c["audio_array"]) / 16000
        for c in chunks
    )

    print("Retained seconds:", round(retained, 3))
    print("Running ECAPA + K-means...", flush=True)

    turns = diarize(chunks, n_speakers=4)

    elapsed = time.perf_counter() - started

    save(root / f"{recording}_predictions.json", {
        "recording": recording,
        "source_audio_sha256": sha256(path),
        "duration_sec": duration,
        "chunks": len(chunks),
        "retained_sec": retained,
        "elapsed_sec": elapsed,
        "n_speakers": 4,
        "turns": turns
    })

    print("Predicted turns:", len(turns))
    print("Prediction seconds:", round(elapsed, 3))
    print("PREDICTIONS SAVED", flush=True)

    annotations = Path("data/raw/annotations")

    references = {
        "word": load_word_reference_turns(
            annotations, recording
        ),
        "segment": load_reference_turns(
            annotations, recording
        )
    }

    scores = {}

    for kind, refs in references.items():

        metrics = evaluate_speakers(
            refs,
            turns,
            start_sec=0,
            end_sec=duration
        )

        scores[kind] = metrics

        print(f"\n--- {kind.upper()} ---")

        for key in (
            "speaker_agreement",
            "conditional_speaker_accuracy",
            "speech_recall",
            "speech_precision",
            "correct_speaker_sec",
            "speaker_confusion_sec",
            "missed_speech_sec",
            "false_alarm_sec",
            "excluded_overlap_sec"
        ):
            value = metrics[key]

            print(
                key,
                round(value, 4) if value is not None else None
            )

    save(root / f"{recording}_evaluation.json", scores)

    summary.append({
        "recording": recording,
        "duration_sec": duration,
        "scores": scores
    })

    print("\nRECORDING EVALUATION: COMPLETE")

save(root / "summary.json", summary)

print("\nVALIDATION EVALUATION COMPLETE")
print("Recordings completed:", len(summary))
print("Saved:", root.resolve())
