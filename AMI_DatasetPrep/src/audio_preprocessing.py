"""Runtime audio preprocessing for MeetingAI."""

from dataclasses import dataclass
from pathlib import Path
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000


@dataclass
class PreprocessedAudio:
    source_file: str
    audio_array: np.ndarray
    sample_rate: int
    channels: int
    original_sample_rate: int
    original_channels: int
    original_duration_sec: float
    duration_sec: float
    peak_before_normalization: float
    peak_after_normalization: float
    normalization_gain: float


def preprocess_audio(
    file_path,
    normalize=True,
    target_peak=0.95,
    silence_floor=1e-4,
    max_gain=20.0,
):
    """Load WAV/MP3 audio and convert to mono float32 at 16 kHz."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() not in {".wav", ".mp3"}:
        raise ValueError("Only WAV and MP3 files are supported.")

    if not 0 < target_peak <= 1:
        raise ValueError("target_peak must be in (0, 1].")

    if not np.isfinite(silence_floor) or silence_floor < 0:
        raise ValueError("Invalid silence_floor.")

    if not np.isfinite(max_gain) or max_gain < 1:
        raise ValueError("Invalid max_gain.")

    try:
        audio, original_sr = sf.read(
            str(path),
            dtype="float32",
            always_2d=True,
        )
    except Exception as exc:
        raise ValueError(f"Unable to decode audio: {path}") from exc

    if audio.size == 0 or original_sr <= 0:
        raise ValueError("Empty or invalid audio.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite values.")

    original_channels = audio.shape[1]
    original_duration = audio.shape[0] / original_sr

    # Convert multichannel audio to mono.
    audio = np.mean(audio, axis=1, dtype=np.float32)

    # Resample without removing silence or changing the timeline.
    if original_sr != TARGET_SAMPLE_RATE:
        factor = gcd(original_sr, TARGET_SAMPLE_RATE)

        audio = resample_poly(
            audio,
            TARGET_SAMPLE_RATE // factor,
            original_sr // factor,
        )

    audio = np.asarray(audio, dtype=np.float32)

    if not np.all(np.isfinite(audio)):
        raise ValueError("Preprocessing produced invalid samples.")

    peak_before = float(np.max(np.abs(audio)))
    gain = 1.0

    # Avoid excessive amplification of near-silent recordings.
    if normalize and peak_before > silence_floor:
        gain = min(target_peak / peak_before, max_gain)
        audio = audio * gain

    audio = np.clip(audio, -1.0, 1.0)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    peak_after = float(np.max(np.abs(audio)))

    return PreprocessedAudio(
        source_file=str(path.resolve()),
        audio_array=audio,
        sample_rate=TARGET_SAMPLE_RATE,
        channels=1,
        original_sample_rate=original_sr,
        original_channels=original_channels,
        original_duration_sec=original_duration,
        duration_sec=len(audio) / TARGET_SAMPLE_RATE,
        peak_before_normalization=peak_before,
        peak_after_normalization=peak_after,
        normalization_gain=float(gain),
    )