"""Energy-based voice activity detection for MeetingAI."""

from dataclasses import dataclass

import numpy as np

from src.audio_preprocessing import PreprocessedAudio


@dataclass(frozen=True)
class VADConfig:
    frame_ms: float = 30.0
    hop_ms: float = 10.0
    energy_threshold: float = 0.01
    min_speech_sec: float = 0.3
    merge_gap_sec: float = 0.4
    max_chunk_sec: float = 30.0


@dataclass
class SpeechChunk:
    chunk_id: str
    source_file: str
    start_sec: float
    end_sec: float
    audio_array: np.ndarray
    sample_rate: int
    channels: int = 1

    @property
    def duration_sec(self):
        return self.end_sec - self.start_sec


def validate_config(config):
    values = [
        config.frame_ms,
        config.hop_ms,
        config.energy_threshold,
        config.min_speech_sec,
        config.merge_gap_sec,
        config.max_chunk_sec,
    ]

    if not all(np.isfinite(v) for v in values):
        raise ValueError("VAD parameters must be finite.")

    if not 0 < config.hop_ms <= config.frame_ms:
        raise ValueError("Invalid frame or hop duration.")

    if not 0 < config.energy_threshold <= 1:
        raise ValueError("Invalid energy threshold.")

    if config.min_speech_sec <= 0:
        raise ValueError("Minimum speech duration must be positive.")

    if config.merge_gap_sec < 0:
        raise ValueError("Merge gap cannot be negative.")

    if not config.min_speech_sec <= config.max_chunk_sec <= 30:
        raise ValueError("Invalid maximum chunk duration.")


def detect_speech(
    audio: PreprocessedAudio,
    config: VADConfig = VADConfig(),
):
    """Return ordered speech chunks on the original audio timeline."""

    validate_config(config)

    sr = audio.sample_rate
    samples = np.asarray(audio.audio_array)

    if sr != 16000 or audio.channels != 1:
        raise ValueError("VAD requires mono 16 kHz audio.")

    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional waveform.")

    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio contains invalid samples.")

    if samples.size == 0:
        return []

    frame_size = round(config.frame_ms * sr / 1000)
    hop_size = round(config.hop_ms * sr / 1000)

    if frame_size < 1 or hop_size < 1:
        raise ValueError("Frame and hop must contain samples.")

    min_samples = int(np.ceil(config.min_speech_sec * sr))
    gap_samples = round(config.merge_gap_sec * sr)
    max_samples = int(config.max_chunk_sec * sr)

    if max_samples < min_samples:
        raise ValueError("Invalid chunk duration in samples.")

    total_samples = len(samples)

    # Detect active frames using RMS energy.
    regions = []

    for start in range(0, total_samples, hop_size):
        end = min(start + frame_size, total_samples)

        frame = samples[start:end].astype(
            np.float64, copy=False
        )

        rms = np.sqrt(np.mean(frame * frame))

        if rms >= config.energy_threshold:

            # Merge overlapping frames and short silent gaps.
            if regions and start - regions[-1][1] <= gap_samples:
                regions[-1][1] = max(regions[-1][1], end)
            else:
                regions.append([start, end])

    # Remove short isolated regions.
    regions = [
        (start, end)
        for start, end in regions
        if end - start >= min_samples
    ]

    # Split long regions without dropping their final samples.
    chunks = []

    for region_start, region_end in regions:

        start = region_start

        while start < region_end:

            end = min(start + max_samples, region_end)

            chunk_audio = np.array(
                samples[start:end],
                dtype=np.float32,
                copy=True,
            )

            chunks.append(
                SpeechChunk(
                    chunk_id=f"chunk_{len(chunks) + 1:06d}",
                    source_file=audio.source_file,
                    start_sec=start / sr,
                    end_sec=end / sr,
                    audio_array=chunk_audio,
                    sample_rate=sr,
                    channels=1,
                )
            )

            start = end

    return chunks