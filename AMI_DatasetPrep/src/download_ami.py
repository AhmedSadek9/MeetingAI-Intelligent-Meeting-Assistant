#!/usr/bin/env python3
"""Download the required AMI manual annotations and 60 Edinburgh Mix-Headset WAVs.

Audio is fetched from a Hugging Face mirror of the upstream AMI release because
AMI's audio host may return HTTP 503. The mirror carries the corpus under CC BY 4.0.
Annotation ZIP is fetched from the official AMI URL. Existing complete files are
kept; interrupted downloads resume when the server supports HTTP Range.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

SESSIONS = ["ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009", "ES2010", "ES2012", "ES2013", "ES2015", "ES2016", "ES2003", "ES2011", "ES2004", "ES2014"]
PARTS = "abcd"
ANN_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
HF_BASE = "https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/main/amicorpus"
UA = "MeetingAI-AMICorpus-StudentProject/1.0"


def request(url: str, headers: dict | None = None, timeout: int = 60):
    hdr = {"User-Agent": UA, **(headers or {})}
    return urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout)


def download(url: str, destination: Path, retries: int = 5) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        offset = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with request(url, headers, timeout=120) as response:
                status = getattr(response, "status", 200)
                if offset and status != 206:
                    offset = 0
                    part.unlink(missing_ok=True)
                mode = "ab" if offset and status == 206 else "wb"
                with part.open(mode) as f:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block: break
                        f.write(block)
            if not part.exists() or part.stat().st_size == 0:
                raise IOError("Server returned an empty file")
            part.replace(destination)
            return
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed after {retries} attempts: {url}: {exc}") from exc
            print(f"Retry {attempt}/{retries} in {2 * attempt}s: {destination.name} ({exc})", flush=True)
            time.sleep(2 * attempt)


def install_annotations(raw_dir: Path) -> Path:
    target = raw_dir / "annotations"
    needed = (target / "words").is_dir() and (target / "segments").is_dir() and (target / "corpusResources").is_dir()
    if needed:
        print("Manual annotations already present; skipping.", flush=True)
        return target
    archive = raw_dir / "ami_public_manual_1.6.2.zip"
    if not archive.exists() or archive.stat().st_size < 100_000:
        print("Downloading official AMI manual annotations v1.6.2...", flush=True)
        download(ANN_URL, archive)
    stage = raw_dir / "_annotation_extract"
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(stage)
    roots = [stage] + [p for p in stage.rglob("*") if p.is_dir()]
    source_root = next((p for p in roots if all((p / name).is_dir() for name in ("words", "segments", "corpusResources"))), None)
    if source_root is None:
        raise RuntimeError("Could not locate words/, segments/, and corpusResources/ inside annotations ZIP")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("words", "segments", "corpusResources"):
        dest = target / name
        if dest.exists(): shutil.rmtree(dest)
        shutil.copytree(source_root / name, dest)
    shutil.rmtree(stage)
    print("Manual annotation folders installed.", flush=True)
    return target


def download_audio(raw_dir: Path, workers: int = 3) -> dict:
    audio_dir = raw_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meetings = [f"{session}{part}" for session in SESSIONS for part in PARTS]
    jobs = []
    skipped = []
    for meeting in meetings:
        dest = audio_dir / f"{meeting}.Mix-Headset.wav"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            skipped.append(meeting)
        else:
            url = f"{HF_BASE}/{meeting}/audio/{meeting}.Mix-Headset.wav"
            jobs.append((meeting, url, dest))
    print(f"Audio: {len(skipped)} already present; downloading {len(jobs)} required recordings (3 concurrent streams).", flush=True)
    failures = []
    def one(job):
        meeting, url, dest = job
        download(url, dest)
        print(f"Downloaded {meeting} ({dest.stat().st_size / 1_000_000:.1f} MB)", flush=True)
        return meeting
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(one, job): job[0] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            meeting = futures[future]
            try: future.result()
            except Exception as e:
                failures.append({"meeting_id": meeting, "error": str(e)})
                print(f"FAILED {meeting}: {e}", file=sys.stderr, flush=True)
    missing = [m for m in meetings if not (audio_dir / f"{m}.Mix-Headset.wav").exists() or (audio_dir / f"{m}.Mix-Headset.wav").stat().st_size < 1_000_000]
    result = {"expected": 60, "present": 60 - len(missing), "missing": missing, "failures": failures, "audio_dir": str(audio_dir)}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-annotations", action="store_true")
    args = ap.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_annotations:
        install_annotations(args.raw_dir)
    audio_result = download_audio(args.raw_dir, args.workers)
    result = {"annotations_ready": (args.raw_dir / "annotations/words").is_dir() and (args.raw_dir / "annotations/segments").is_dir() and (args.raw_dir / "annotations/corpusResources").is_dir(), **audio_result}
    (args.raw_dir / "download_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["annotations_ready"] and result["present"] == 60 else 1

if __name__ == "__main__":
    raise SystemExit(main())
