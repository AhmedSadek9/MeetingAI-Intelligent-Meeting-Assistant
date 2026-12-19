"""Run from AMI_DatasetPrep with the activated project interpreter."""
import csv
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["HF_HUB_OFFLINE"] = "1"
from src import asr

CLIP_IDS = ["ES2003A_A_591p160_597p920", "ES2003A_B_711p120_716p330"]


def get_chunks():
    import soundfile as sf
    import numpy as np
    from scipy.signal import resample_poly

    data = ROOT/"data"/"processed_final"
    with (data/"validation_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["clip_id"] in CLIP_IDS]
    if sorted(r["clip_id"] for r in rows) != sorted(CLIP_IDS):
        raise ValueError("Expected exactly the two validation clips from the previous runs")
    chunks = []
    for i,r in enumerate(sorted(rows,key=lambda r:float(r["start_sec"])),1):
        if r["split"].lower() != "validation" or r["meeting_id"].upper()!="ES2003A":
            raise ValueError("Expected ES2003a validation data only")
        path = (data/r["clip_path"].replace(chr(92),"/")).resolve()
        if not path.is_relative_to((data/"clips/validation").resolve()):
            raise ValueError("Unexpected audio folder")
        audio,sr = sf.read(path, dtype="float32", always_2d=True)
        y = audio.mean(axis=1)
        if sr != 16000:
            y = resample_poly(y,16000,sr)
        y = y.astype(np.float32)
        y /= max(1.0,float(np.max(np.abs(y))))
        a = float(r["start_sec"])
        b = a + len(y)/16000
        chunks.append(dict(chunk_id=i,source_file="ES2003a.Mix-Headset.wav",start_sec=a,
                           end_sec=b,audio_array=y,sample_rate=16000,channels=1))
        print(f"Chunk {i}: {path.name} -> [{a:.3f}, {b:.3f}]")
    return chunks


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_hana_asr.py")
    if not suite.countTestCases() or not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        raise SystemExit("Contract checks failed")
    if "--unit-only" in sys.argv:
        print("Unit tests only. Model checks skipped.")
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the project .venv.")
    print("Device:",torch.cuda.get_device_name(0))
    chunks = get_chunks()
    results=[]
    issues=[]
    for mode in ("baseline","fine_tuned","baseline"):
        print("\nRUN",mode,flush=True)
        rows, logs=asr.transcribe_with_report(chunks,model_id=mode)
        json.dumps([rows,logs],allow_nan=False)
        for log in logs:
            print("chunk",log["chunk_id"],"attempts",log["attempts"],"retry",log["retry_reason"],
                  "timing",log["timing"],"review",log["review"],"time",round(log["processing_time"],3))
            if log["review"] or log["rows"] == 0:
                issues.append((mode,log["chunk_id"],log["review"]))
        last=0.0
        for row in rows:
            c=chunks[row["chunk_id"]-1]
            a,b=row["start_sec"],row["end_sec"]
            if not (last<=a<b<=c["end_sec"] and c["start_sec"]<=a and row["model_id"]==mode):
                raise ValueError("Invalid meeting-relative interval or engine")
            last=b
            print(f"  [{a:.3f} - {b:.3f}] {row['text'][:260]}")
        results.append([(r["chunk_id"],r["start_sec"],r["end_sec"],r["text"]) for r in rows])
    restored = bool(results[0]) and results[0]==results[2]
    print("\nPHASE 3 SUMMARY")
    print("Baseline restored (times and text):",restored)
    print("Peak allocated GiB:",round(torch.cuda.max_memory_allocated()/1024**3,3))
    print("Review items:",issues)
    print("STATUS:", "PASS" if restored and not issues else "REVIEW")
    print("Only validation clips. No benchmark or model files were changed.")


if __name__=="__main__":
    main()
