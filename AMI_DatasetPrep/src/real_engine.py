"""Real inference adapter for MeetingAI."""

from src.asr import ModelUnavailable, transcribe_with_report
from src.diarization import diarize
from src.alignment import align_segments
from src.pipeline import PipelineError, validate_options


_INSUFFICIENT_SPEECH_ERRORS = {
    "Insufficient speech windows",
    "Insufficient windows for speaker count",
    "Insufficient distinct speaker clusters",
}


def real_inference(chunks, *, model_id, n_speakers):
    """Connect ASR, diarization and temporal alignment."""

    validate_options(model_id, n_speakers)

    try:
        rows, report = transcribe_with_report(
            chunks,
            model_id=model_id,
        )
    except ModelUnavailable as exc:
        raise PipelineError(
            "MODEL_UNAVAILABLE",
            "The selected Whisper model is unavailable.",
            503,
        ) from exc

    if not rows:
        return [], report

    try:
        turns = diarize(
            chunks,
            n_speakers=n_speakers,
        )
    except FileNotFoundError as exc:
        raise PipelineError(
            "MODEL_UNAVAILABLE",
            "Required speaker model files are unavailable.",
            503,
        ) from exc
    except ValueError as exc:
        if str(exc) in _INSUFFICIENT_SPEECH_ERRORS:
            raise PipelineError(
                "INSUFFICIENT_SPEECH",
                "Unable to identify the requested number of speakers. "
                "Check the recording and speaker count.",
                422,
            ) from exc
        raise

    aligned = align_segments(rows, turns)

    return aligned, report
