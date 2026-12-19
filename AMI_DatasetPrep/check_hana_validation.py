"""Phase 6.5.4. Validation only. Run from AMI_DatasetPrep with the project interpreter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings
import numpy as np
from scipy.io import wavfile

ROOT = Path.cwd()
IDS = [f"ES{m}{p}" for m in (2003, 2011) for p in "abcd"]
SR = 16000
K = 4  # fixed meeting-level setting, not inferred from reference intervals
BASE = ROOT / "results/hana_speaker_evaluation/diagnostic_energy_k4"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)

def energy_chunks(wav):
    """Replicate Phase 4's temporary VAD for 16 kHz mono validation recordings."""
    sr, a = wavfile.read(wav)
    if sr != SR or a.ndim != 1 or not a.size:
        raise ValueError(f"Expected 16 kHz mono: {wav}")
    if a.dtype.kind == "i":
        y = a.astype(np.float32) / float(2 ** (8*a.itemsize-1))
    elif a.dtype.kind == "f":
        y = a.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV encoding {a.dtype}")
    if not np.isfinite(y).all():
        raise ValueError("Non-finite waveform")
    peak = float(np.max(np.abs(y)))
    if peak > 1:
        y /= peak
    n = 480
    frames = y[:len(y)//n*n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    threshold = max(.001, float(np.percentile(rms,90))*.1)
    active = np.flatnonzero(rms >= threshold)
    chunks = []
    for g in np.split(active, np.where(np.diff(active)>10)[0]+1):
        if not len(g):
            continue
        lo, hi = int(g[0])*n, (int(g[-1])+1)*n
        if hi-lo < SR//2:
            continue
        for i in range(lo, hi, 30*SR):
            j = min(i + 30*SR, hi)
            chunks.append(dict(chunk_id=len(chunks)+1, source_file=str(wav),
                               start_sec=i/SR, end_sec=j/SR, channels=1,
                               sample_rate=SR, audio_array=y[i:j].copy()))
    return len(y)/SR, threshold, chunks

def predict(rec, folder, diarize):
    paths = list((ROOT/"data/raw/audio").rglob(rec+".Mix-Headset.wav"))
    if len(paths)!=1:
        raise RuntimeError(f"{rec}: expected one WAV, found {len(paths)}")
    wav = paths[0]
    target = folder/(rec+".json")
    sha = digest(wav)
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if saved["wav_sha256"] != sha or saved["recording"] != rec or saved["k"] != K:
            raise ValueError(f"Checkpoint mismatch: {target}. Use --fresh")
        print("RESUMED",rec,flush=True)
        return
    t = time.perf_counter()
    duration, threshold, chunks = energy_chunks(wav)
    print(rec, "duration",round(duration,3),"chunks",len(chunks),"threshold",threshold,flush=True)
    turns = diarize(chunks,n_speakers=K)
    if len({r["speaker_id"] for r in turns}) != K:
        raise RuntimeError(f"{rec}: expected {K} clusters")
    prev = 0
    for row in turns:
        s,e = row["start_sec"],row["end_sec"]
        if not prev-1e-9 <= s < e <= duration+1e-9:
            raise ValueError(f"Bad turn: {row}")
        prev = e
    coverage = sum(r["end_sec"]-r["start_sec"] for r in turns)
    if abs(coverage-sum(len(c["audio_array"])/SR for c in chunks))>1e-5:
        raise ValueError("Turn coverage mismatch")
    save(target,dict(recording=rec,wav_sha256=sha,duration_sec=duration,k=K,
                     vad="temporary_energy_diagnostic",threshold=threshold,
                     chunks=len(chunks),coverage_sec=coverage,turns=turns,
                     elapsed_sec=time.perf_counter()-t))
    print("SAVED",rec,len(turns),"turns",round(time.perf_counter()-t,2),"s",flush=True)

def aggregate(rows):
    totals = {key:sum(r[key] for r in rows) for key in rows[0] if key.endswith("_sec")}
    c,m,f = (totals[k+"_sec"] for k in ("correct_speaker","missed_speech","false_alarm"))
    ref,pred = totals["reference_speech_sec"],totals["predicted_speech_sec"]
    confusion = totals["speaker_confusion_sec"]
    detected = c + confusion
    def div(x,y):
        return x/y if y else None
    return dict(**totals,speaker_agreement=div(c,ref),speech_recall=div(detected,ref),
                speech_precision=div(detected,pred),conditional_speaker_accuracy=div(c,detected),
                false_alarm_rate=div(f,totals["reference_silence_sec"]),
                missed_speech_rate=div(m,ref),speaker_confusion_rate=div(confusion,ref))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all",action="store_true",help="All eight validation parts")
    parser.add_argument("--fresh",action="store_true",help="Recompute predictions in a new folder")
    args = parser.parse_args()
    if not (ROOT/"src/speaker_evaluation.py").is_file():
        raise SystemExit("Run from AMI_DatasetPrep")
    sys.path.insert(0,str(ROOT))
    from src.diarization import diarize
    from src.speaker_evaluation import load_reference_turns, load_word_reference_turns, evaluate_speakers
    ids = IDS if args.all else IDS[:1]
    assets = [ROOT/"src/diarization.py", Path(__file__).resolve(),
              ROOT/"models/ecapa/embedding_model.ckpt", ROOT/"models/ecapa/hyperparams.yaml"]
    version = hashlib.sha256("".join(map(digest,assets)).encode()).hexdigest()[:16]
    folder = BASE/version
    if args.fresh:
        folder = folder/str(time.time_ns())
    folder.mkdir(parents=True,exist_ok=True)
    print("OUTPUT",folder,flush=True)
    for rec in ids:
        predict(rec,folder,diarize)
    print("Predictions saved. Reading validation references now.",flush=True)
    ann = ROOT/"data/raw/annotations"
    rows, notes = [], []
    for rec in ids:
        data = json.loads((folder/(rec+".json")).read_text(encoding="utf-8"))
        for kind,load in [("word",load_word_reference_turns),("segment",load_reference_turns)]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                refs = load(ann,rec)
            for w in caught:
                notes.append(f"{rec} {kind}: {w.message}")
                print(notes[-1])
            if not refs:
                raise RuntimeError(f"{rec}: empty {kind} reference")
            metrics = evaluate_speakers(refs,data["turns"],start_sec=0,end_sec=data["duration_sec"])
            rows.append(dict(recording=rec,reference=kind,**metrics))
    summary = {kind:aggregate([r for r in rows if r["reference"]==kind])
               for kind in ("word","segment")}
    tag = "validation8" if args.all else "pilot_ES2003a"
    out = folder/(tag+"_"+str(time.time_ns()))
    save(out.with_suffix(".json"),dict(k=K,vad="temporary_energy_diagnostic",
        excluded="simultaneous reference speakers",warnings=notes,per_recording=rows,
        pooled=summary,unit="seconds and fractions",scorer_sha256=digest(ROOT/"src/speaker_evaluation.py")))
    with out.with_suffix(".csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys([*rows[0], *summary["word"]])))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row,speaker_mapping=json.dumps(row["speaker_mapping"])))
        for kind,metrics in summary.items():
            writer.writerow(dict(recording="POOLED",reference=kind,**metrics))
    print("=== VALIDATION SUMMARY ===")
    print("Recording | Reference | Agreement | Recall | Precision | Missed s | False alarm s | Excluded s")
    def pct(x):
        return "N/A" if x is None else f"{x:.2%}"
    for r in rows+[dict(recording="POOLED",reference=k,**v) for k,v in summary.items()]:
        print(r["recording"],r["reference"],pct(r["speaker_agreement"]),pct(r["speech_recall"]),
              pct(r["speech_precision"]),round(r["missed_speech_sec"],3),
              round(r["false_alarm_sec"],3),round(r["excluded_overlap_sec"],3),sep=" | ")
    print("Saved JSON + CSV:",out)
    print("DIAGNOSTIC COMPLETE",len(ids),"/",len(IDS))

if __name__=="__main__":
    main()
