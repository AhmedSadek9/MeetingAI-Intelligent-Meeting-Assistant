"""MeetingAI processing pipeline."""

import base64
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_preprocessing import preprocess_audio
from src.vad_runtime import detect_runtime_chunks
from src.audio_visualizations import render_audio_plots


SUPPORTED_MODELS = {"baseline", "fine_tuned"}
SUPPORTED_SPEAKERS = {2, 3, 4}
MAX_AUDIO_DURATION_SEC = 3600


class PipelineError(Exception):

    def __init__(self, code, message, status_code):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_options(model_id, n_speakers):

    if model_id not in SUPPORTED_MODELS:
        raise PipelineError(
            "INVALID_OPTIONS",
            "Select Original Whisper or Fine-tuned Whisper.",
            422,
        )

    if (
        type(n_speakers) is not int
        or n_speakers not in SUPPORTED_SPEAKERS
    ):
        raise PipelineError(
            "INVALID_OPTIONS",
            "Speaker count must be 2, 3 or 4.",
            422,
        )


def mock_inference(chunks, model_id, n_speakers):
    """Explicit demo fixture. Not real speech recognition."""

    rows = []
    report = []

    for index, chunk in enumerate(chunks[:4]):

        row = {
            "chunk_id": chunk["chunk_id"],
            "start_sec": chunk["start_sec"],
            "end_sec": chunk["end_sec"],
            "text": (
                f"[DEMO ONLY] Example transcript "
                f"for chunk {chunk['chunk_id']}."
            ),
            "language": "English",
            "model_id": model_id,
            "processing_time": 0.0,
            "speaker_id": (
                f"Speaker {index % n_speakers + 1}"
            ),
        }

        rows.append(row)

        report.append({
            "chunk_id": chunk["chunk_id"],
            "review": ["demo_only"],
            "timing": ["chunk_bounds"],
        })

    return rows, report


def encode_plots(paths):

    return {
        name: (
            "data:image/png;base64,"
            + base64.b64encode(path.read_bytes()).decode("ascii")
        )
        for name, path in paths.items()
    }


def run_pipeline(
    file_path,
    workspace,
    model_id,
    n_speakers,
    source_name=None,
    mode="real",
    engine=None,
):
    """Process one recording and return JSON-compatible results."""

    started = time.perf_counter()

    validate_options(model_id, n_speakers)

    if mode not in {"real", "mock"}:
        raise ValueError("Invalid pipeline mode.")

    path = Path(file_path)
    workspace = Path(workspace)

    if not path.is_file() or path.stat().st_size == 0:
        raise PipelineError(
            "INVALID_AUDIO",
            "Please upload a readable WAV or MP3 file.",
            400,
        )

    if path.suffix.lower() not in {".wav", ".mp3"}:
        raise PipelineError(
            "INVALID_AUDIO",
            "Only WAV and MP3 files are supported.",
            400,
        )

    try:
        info = sf.info(path)
    except Exception as exc:
        raise PipelineError(
            "INVALID_AUDIO",
            "Unable to decode the uploaded audio.",
            400,
        ) from exc

    valid_formats = {
        ".wav": {"WAV", "WAVEX", "RF64"},
        ".mp3": {"MP3", "MPEG"},
    }

    if info.format not in valid_formats[path.suffix.lower()]:
        raise PipelineError(
            "INVALID_AUDIO",
            "Audio content does not match its file extension.",
            400,
        )

    if not np.isfinite(info.duration) or info.duration <= 0:
        raise PipelineError(
            "INVALID_AUDIO",
            "Recording is empty or invalid.",
            400,
        )

    if info.duration > MAX_AUDIO_DURATION_SEC:
        raise PipelineError(
            "AUDIO_TOO_LONG",
            "Maximum recording duration is 60 minutes.",
            413,
        )

    try:
        audio = preprocess_audio(path)
    except (ValueError, FileNotFoundError) as exc:
        raise PipelineError(
            "INVALID_AUDIO",
            "Unable to preprocess the uploaded audio.",
            400,
        ) from exc

    chunks = detect_runtime_chunks(
        audio,
        source_name=source_name,
    )

    if chunks and mode == "real" and engine is None:
        raise PipelineError(
            "MODEL_UNAVAILABLE",
            "Real ASR and diarization are not integrated yet.",
            503,
        )

    plots = encode_plots(
        render_audio_plots(
            audio,
            workspace / "plots",
        )
    )

    if not chunks:
        rows = []
        report = []
        reason = "NO_SPEECH"

    else:
        inference = (
            mock_inference
            if mode == "mock"
            else engine
        )

        rows, report = inference(
            chunks,
            model_id=model_id,
            n_speakers=n_speakers,
        )

        if not isinstance(rows, list):
            raise ValueError("Invalid inference rows.")

        if not isinstance(report, list):
            raise ValueError("Invalid inference report.")

        reason = None if rows else "NO_TRANSCRIPT"

    speakers = list(dict.fromkeys(
        row["speaker_id"]
        for row in rows
        if row["speaker_id"] != "Unknown"
    ))

    result = {
        "inference_mode": mode,
        "model_id": model_id,
        "requested_speakers": n_speakers,
        "speaker_count": len(speakers),
        "speakers": speakers,
        "empty": not bool(rows),
        "reason": reason,
        "duration_sec": audio.duration_sec,
        "sample_rate": audio.sample_rate,
        "chunk_count": len(chunks),
        "elapsed_sec": time.perf_counter() - started,
        "plots": plots,
        "segments": rows,
        "asr_report": report,
        "chunk_bounds": [
            {
                "chunk_id": chunk["chunk_id"],
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
            }
            for chunk in chunks
        ],
    }

    json.dumps(result, allow_nan=False)

    return result