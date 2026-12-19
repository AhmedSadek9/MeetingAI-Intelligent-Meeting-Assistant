"""Validated runtime VAD configuration and integration adapter."""

from pathlib import Path

import numpy as np

from src.audio_preprocessing import preprocess_audio
from src.vad import VADConfig, detect_speech


FINAL_CONFIG = VADConfig(
    frame_ms=30.0,
    hop_ms=10.0,
    energy_threshold=0.001,
    min_speech_sec=0.3,
    merge_gap_sec=0.4,
    max_chunk_sec=30.0,
)


def detect_runtime_chunks(audio, source_name=None):
    """Convert speech chunks to the shared Hana-Basmala contract."""

    if audio.sample_rate != 16000 or audio.channels != 1:
        raise ValueError("Expected mono 16 kHz audio.")

    name = (
        str(source_name)
        if source_name is not None
        else str(audio.source_file)
    )

    name = Path(name.replace("\\", "/")).name.strip()

    if not name or name in {".", ".."}:
        raise ValueError("Invalid source filename.")

    detected = detect_speech(audio, FINAL_CONFIG)

    chunks = []
    previous_end = 0

    for index, chunk in enumerate(detected, start=1):
        start = round(chunk.start_sec * 16000)
        end = round(chunk.end_sec * 16000)

        samples = np.ascontiguousarray(
            chunk.audio_array,
            dtype=np.float32,
        )

        if not (
            0 <= start < end <= len(audio.audio_array)
        ):
            raise ValueError("Invalid chunk bounds.")

        if start < previous_end:
            raise ValueError("Overlapping speech chunks.")

        if samples.ndim != 1:
            raise ValueError("Invalid chunk waveform shape.")

        if len(samples) != end - start:
            raise ValueError("Sample and timestamp mismatch.")

        if not 1 <= len(samples) <= 480000:
            raise ValueError("Invalid chunk length.")

        if not np.all(np.isfinite(samples)):
            raise ValueError("Non-finite chunk samples.")

        if np.max(np.abs(samples)) > 1.0:
            raise ValueError("Invalid waveform amplitude.")

        chunks.append({
            "chunk_id": index,
            "source_file": name,
            "start_sec": start / 16000,
            "end_sec": end / 16000,
            "sample_rate": 16000,
            "channels": 1,
            "audio_array": samples,
        })

        previous_end = end

    return chunks


def prepare_runtime_audio(file_path, source_name=None):
    """Preprocess an upload and return audio plus runtime chunks."""

    audio = preprocess_audio(file_path)

    chunks = detect_runtime_chunks(
        audio,
        source_name=source_name,
    )

    return audio, chunks