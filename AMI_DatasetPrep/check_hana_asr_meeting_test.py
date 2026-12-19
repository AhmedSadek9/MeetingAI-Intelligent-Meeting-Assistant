"""Annotation-independent ASR held-out prediction runner."""

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from src import asr
from src.vad_runtime import prepare_runtime_audio

ROOT = Path(__file__).resolve().parent
import argparse

TEST_RECORDINGS = (
    "ES2004a", "ES2004b", "ES2004c", "ES2004d",
    "ES2014a", "ES2014b", "ES2014c", "ES2014d",
)

parser = argparse.ArgumentParser()
parser.add_argument("recording", choices=TEST_RECORDINGS)
RECORDING = parser.parse_args().recording
MODES = ("baseline", "fine_tuned")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(
            data, f, ensure_ascii=False,
            indent=2, allow_nan=False
        )


def main():
    assert torch.cuda.is_available(), "CUDA unavailable"

    path = ROOT / "data/raw/audio" / (
        RECORDING + ".Mix-Headset.wav"
    )

    assert path.is_file(), path

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output = (
        ROOT / "results/hana_asr_evaluation"
        / "held_out_predictions" / RECORDING / stamp
    )

    output.mkdir(parents=True, exist_ok=False)

    start = time.perf_counter()
    audio, chunks = prepare_runtime_audio(path)
    vad_seconds = time.perf_counter() - start

    assert chunks, "No VAD chunks"

    for mode in MODES:
        asr._validate(chunks, mode)

    engine = asr._load("fine_tuned")
    assert engine.adapter is not None

    config = {
        "split": "test",
        "recording": RECORDING,
        "audio_sha256": sha256(path),
        "device": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "base_model": asr.BASE,
        "adapter_sha256": sha256(
            asr.ADAPTER / "adapter_model.safetensors"
        ),
        "adapter_config_sha256": sha256(
            asr.ADAPTER / "adapter_config.json"
        ),
        "asr_source_sha256": sha256(ROOT / "src/asr.py"),
        "vad_source_sha256": sha256(ROOT / "src/vad.py"),
        "vad_runtime_sha256": sha256(
            ROOT / "src/vad_runtime.py"
        ),
        "preprocessing_sha256": sha256(
            ROOT / "src/audio_preprocessing.py"
        ),
        "runner_sha256": sha256(Path(__file__)),
        "chunk_count": len(chunks),
        "duration_sec": len(audio.audio_array) / 16000,
        "preprocessing_vad_seconds": vad_seconds,
        "max_new_tokens": 225,
        "num_beams": 1,
        "do_sample": False,
        "retry": False,
        "no_repeat_ngram_size": 0,
        "return_timestamps": True,
        "reference_used": False,
    }

    save_json(output / "run_config.json", config)

    # Warm up both modes outside measured inference.
    for mode in MODES:
        engine.decode(
            chunks[0]["audio_array"], mode, False
        )

    torch.cuda.synchronize()

    predictions = {mode: [] for mode in MODES}

    for index, chunk in enumerate(chunks):

        # Alternate execution order to reduce timing bias.
        order = MODES if index % 2 == 0 else MODES[::-1]

        for mode in order:
            torch.cuda.synchronize()
            start = time.perf_counter()

            parts = engine.decode(
                chunk["audio_array"], mode, False
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            text = " ".join(p[2] for p in parts)

            predictions[mode].append({
                "chunk_id": chunk["chunk_id"],
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "text": text,
                "parts": parts,
                "processing_seconds": elapsed,
            })

        if (index + 1) % 10 == 0 or index == 0:
            print(
                f"Completed {index+1}/{len(chunks)} chunks",
                flush=True
            )

    summary = {}

    for mode in MODES:
        rows = predictions[mode]

        assert len(rows) == len(chunks)
        assert [r["chunk_id"] for r in rows] == [
            c["chunk_id"] for c in chunks
        ]

        target = output / f"{mode}_predictions.json"
        save_json(target, rows)

        summary[mode] = {
            "chunks": len(rows),
            "empty_chunks": sum(
                not r["text"].strip() for r in rows
            ),
            "inference_seconds": sum(
                r["processing_seconds"] for r in rows
            ),
            "prediction_sha256": sha256(target),
        }

    save_json(output / "prediction_summary.json", summary)

    print("\n=== HELD-OUT PREDICTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("OUTPUT:", output)
    print("PREDICTION COVERAGE: PASS")
    print("HELD-OUT PREDICTIONS: COMPLETE")


if __name__ == "__main__":
    main()
