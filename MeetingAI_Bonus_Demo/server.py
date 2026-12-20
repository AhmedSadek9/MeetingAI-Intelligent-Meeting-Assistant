import os, subprocess, tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
import multilingual as ml

app = FastAPI(title="MeetingAI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def home(): return FileResponse("static/index.html")

@app.get("/api/health")
def health(): return {"ok": True, "device": ml.DEV}

@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), n_speakers: str = Form("auto")):
    try: count = None if n_speakers in ("", "auto") else max(1, min(int(n_speakers), 8))
    except ValueError: raise HTTPException(400, "Speaker count must be auto or an integer from 1 to 8.")
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as t:
        t.write(await file.read()); src = t.name
    wav = src + ".wav"
    try:
        try: ok = subprocess.run(["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "16000", wav], capture_output=True).returncode == 0
        except FileNotFoundError: ok = None
        if ok is False: raise HTTPException(400, "Invalid or unreadable audio file.")
        try: segs = await run_in_threadpool(ml.process, wav if ok else src, count)
        except Exception as e: raise HTTPException(400, f"Transcription failed: {e}")
    finally:
        for f in (src, wav):
            if os.path.exists(f): os.remove(f)
    speakers = sorted({s["speaker"] for s in segs}, key=lambda x: int(x.split()[-1]))
    return {"segments": segs, "empty": len(segs) == 0, "speaker_count": len(speakers), "speakers": speakers}
