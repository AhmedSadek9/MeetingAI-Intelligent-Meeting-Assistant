"""Local MeetingAI FastAPI backend."""

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.pipeline import (
    PipelineError,
    run_pipeline,
    validate_options,
)


LOGGER = logging.getLogger("meetingai")

MAX_UPLOAD_BYTES = 128 * 1024 * 1024
COPY_BLOCK_BYTES = 1024 * 1024


def api_error(status, code, message):
    return HTTPException(
        status_code=status,
        detail={
            "code": code,
            "message": message,
        },
    )


def create_app(
    mode="real",
    engine=None,
    temp_root=None,
    max_upload_bytes=MAX_UPLOAD_BYTES,
):

    if mode not in {"real", "mock"}:
        raise ValueError("MEETINGAI_MODE must be real or mock.")

    if max_upload_bytes <= 0:
        raise ValueError("Invalid upload size limit.")

    application = FastAPI(
        title="MeetingAI",
        version="1.0.0",
    )

    processing_lock = threading.Lock()

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, exc):

        missing_file = any(
            error.get("loc", ())[-1:] == ("file",)
            or error.get("loc", ())[-1:] == ["file"]
            for error in exc.errors()
        )

        if missing_file:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": {
                        "code": "INVALID_AUDIO",
                        "message": "Please upload an audio file.",
                    }
                },
            )

        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "INVALID_OPTIONS",
                    "message": (
                        "Select a valid model and speaker count."
                    ),
                }
            },
        )

    @application.get("/api/health")
    def health():

        device = "cpu"

        if mode == "real" and engine is not None:
            import torch

            device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        return {
            "ok": True,
            "device": device,
            "inference_mode": mode,
            "real_engine_configured": (
                mode == "real" and engine is not None
            ),
            "busy": processing_lock.locked(),
        }

    @application.post("/api/transcribe")
    def transcribe(
        file: UploadFile = File(...),
        n_speakers: str = Form(...),
        model_id: str = Form(...),
    ):

        started = time.perf_counter()

        if n_speakers not in {"2", "3", "4"}:
            raise api_error(
                422,
                "INVALID_OPTIONS",
                "Speaker count must be 2, 3 or 4.",
            )

        count = int(n_speakers)

        try:
            validate_options(model_id, count)
        except PipelineError as exc:
            raise api_error(
                exc.status_code,
                exc.code,
                exc.message,
            ) from exc

        filename = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        extension = Path(filename).suffix.lower()

        if extension not in {".wav", ".mp3"}:
            raise api_error(
                400,
                "INVALID_AUDIO",
                "Please upload a WAV or MP3 file.",
            )

        if not processing_lock.acquire(blocking=False):
            raise api_error(
                429,
                "BUSY",
                "Another recording is being processed.",
            )

        try:

            with tempfile.TemporaryDirectory(
                prefix="meetingai-",
                dir=temp_root,
            ) as folder:

                workspace = Path(folder)

                # Never use the uploaded filename as a disk path.
                audio_path = workspace / f"upload{extension}"

                size = 0

                with audio_path.open("xb") as target:

                    while True:

                        block = file.file.read(COPY_BLOCK_BYTES)

                        if not block:
                            break

                        size += len(block)

                        if size > max_upload_bytes:
                            raise api_error(
                                413,
                                "FILE_TOO_LARGE",
                                "The uploaded file is too large.",
                            )

                        target.write(block)

                if size == 0:
                    raise api_error(
                        400,
                        "INVALID_AUDIO",
                        "The uploaded file is empty.",
                    )

                result = run_pipeline(
                    file_path=audio_path,
                    workspace=workspace,
                    model_id=model_id,
                    n_speakers=count,
                    source_name=filename,
                    mode=mode,
                    engine=engine,
                )

                result["elapsed_sec"] = (
                    time.perf_counter() - started
                )

                return result

        except HTTPException:
            raise

        except PipelineError as exc:
            raise api_error(
                exc.status_code,
                exc.code,
                exc.message,
            ) from exc

        except Exception:
            LOGGER.exception(
                "Meeting processing failed."
            )

            raise api_error(
                500,
                "PROCESSING_FAILED",
                "Unable to process the recording.",
            )

        finally:
            processing_lock.release()

    return application


_mode = os.environ.get("MEETINGAI_MODE", "real")

if _mode == "real":
    from src.real_engine import real_inference

    app = create_app(
        mode=_mode,
        engine=real_inference,
    )
else:
    app = create_app(mode=_mode)