"""Memory-bounded audio visualizations for MeetingAI."""

from pathlib import Path

import librosa
import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


N_FFT = 512
HOP_LENGTH = 160
N_MFCC = 13
N_MELS = 40

MAX_WAVEFORM_POINTS = 6000
MAX_FEATURE_COLUMNS = 1200
BATCH_FRAMES = 512


def render_audio_plots(audio, output_dir):
    """Render complete recording on a shared original time axis."""

    samples = np.asarray(audio.audio_array)
    sr = audio.sample_rate

    if sr != 16000 or audio.channels != 1:
        raise ValueError("Expected mono 16 kHz audio.")

    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Expected a nonempty waveform.")

    if not np.all(np.isfinite(samples)):
        raise ValueError("Invalid waveform samples.")

    duration = len(samples) / sr

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    paths = {
        "waveform": output / "waveform.png",
        "spectrogram": output / "spectrogram.png",
        "mfcc": output / "mfcc.png",
    }

    def create_figure():
        fig = Figure(figsize=(12, 3.5), layout="constrained")
        FigureCanvasAgg(fig)
        return fig, fig.subplots()

    def save_figure(fig, ax, path):
        ax.set_xlim(0, duration)
        ax.set_xlabel("Time (seconds)")

        try:
            fig.savefig(path, dpi=140)
        finally:
            fig.clear()

    # 1. Waveform with bounded display resolution.
    fig, ax = create_figure()

    if len(samples) <= MAX_WAVEFORM_POINTS:
        times = np.arange(len(samples)) / sr

        ax.plot(
            times,
            samples,
            color="#2563eb",
            linewidth=0.8,
            marker="." if len(samples) == 1 else None,
        )
    else:
        edges = np.linspace(
            0,
            len(samples),
            MAX_WAVEFORM_POINTS + 1,
            dtype=np.int64,
        )

        low = np.minimum.reduceat(samples, edges[:-1])
        high = np.maximum.reduceat(samples, edges[:-1])

        times = (edges[:-1] + edges[1:]) / (2 * sr)

        ax.fill_between(
            times,
            low,
            high,
            color="#2563eb",
            linewidth=0,
        )

    ax.set_title("Waveform")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.15)

    save_figure(fig, ax, paths["waveform"])

    # 2. Batched spectrogram and MFCC computation.
    n_frames = (
        len(samples) + HOP_LENGTH - 1
    ) // HOP_LENGTH

    n_columns = min(n_frames, MAX_FEATURE_COLUMNS)

    power_sum = np.zeros(
        (N_FFT // 2 + 1, n_columns),
        dtype=np.float64,
    )

    mfcc_sum = np.zeros(
        (N_MFCC, n_columns),
        dtype=np.float64,
    )

    counts = np.zeros(n_columns, dtype=np.int64)

    mel_filter = librosa.filters.mel(
        sr=sr,
        n_fft=N_FFT,
        n_mels=N_MELS,
    )

    for first_frame in range(0, n_frames, BATCH_FRAMES):

        count = min(
            BATCH_FRAMES,
            n_frames - first_frame,
        )

        start = first_frame * HOP_LENGTH

        needed = (
            (count - 1) * HOP_LENGTH + N_FFT
        )

        block = samples[start:start + needed]

        if len(block) < needed:
            block = np.pad(
                block,
                (0, needed - len(block)),
            )

        stft = librosa.stft(
            block.astype(np.float32, copy=False),
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window="hann",
            center=False,
        )

        power = (
            np.abs(stft) / (N_FFT / 2)
        ) ** 2

        assert power.shape[1] == count

        mel_power = mel_filter @ power

        log_mel = librosa.power_to_db(
            mel_power,
            ref=1.0,
            top_db=None,
        )

        mfcc = librosa.feature.mfcc(
            S=log_mel,
            n_mfcc=N_MFCC,
        )

        indices = (
            np.arange(first_frame, first_frame + count)
            * n_columns // n_frames
        )

        np.add.at(power_sum.T, indices, power.T)
        np.add.at(mfcc_sum.T, indices, mfcc.T)
        np.add.at(counts, indices, 1)

    if np.any(counts == 0):
        raise RuntimeError("Empty visualization columns.")

    power_mean = power_sum / counts
    mfcc_mean = mfcc_sum / counts

    spectrogram_db = 10 * np.log10(
        np.maximum(power_mean, 1e-10)
    )

    if np.max(power_mean) > 1e-10:
        spectrogram_db -= np.max(spectrogram_db)
        spectrogram_db = np.clip(spectrogram_db, -80, 0)
    else:
        spectrogram_db.fill(-80)

    time_edges = (
        np.ceil(
            np.arange(n_columns + 1)
            * n_frames / n_columns
        ) * HOP_LENGTH / sr
    )

    time_edges[-1] = duration

    if not (
        np.all(np.isfinite(spectrogram_db))
        and np.all(np.isfinite(mfcc_mean))
    ):
        raise RuntimeError("Invalid visualization values.")

    # Spectrogram.
    frequency_edges = np.concatenate([
        [0.0],
        (
            np.arange(N_FFT // 2) + 0.5
        ) * sr / N_FFT,
        [sr / 2],
    ])

    fig, ax = create_figure()

    image = ax.pcolormesh(
        time_edges,
        frequency_edges,
        spectrogram_db,
        shading="flat",
        cmap="inferno",
        vmin=-80,
        vmax=0,
    )

    fig.colorbar(image, ax=ax, label="Relative power (dB)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram")

    save_figure(fig, ax, paths["spectrogram"])

    # MFCC with separate scales for C0 and C1-C12.
    fig = Figure(figsize=(12, 4.5), layout="constrained")
    FigureCanvasAgg(fig)

    ax, ax0 = fig.subplots(
        2, 1,
        sharex=True,
        gridspec_kw={"height_ratios": [5, 1]},
    )

    limit = max(
        float(np.max(np.abs(mfcc_mean[1:]))),
        1e-6,
    )

    image = ax.pcolormesh(
        time_edges,
        np.arange(1, N_MFCC + 1) - 0.5,
        mfcc_mean[1:],
        shading="flat",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )

    fig.colorbar(image, ax=ax, label="C1-C12 value")

    ax.set_title("MFCC")
    ax.set_ylabel("Coefficient index")
    ax.set_yticks(range(1, N_MFCC))

    image0 = ax0.pcolormesh(
        time_edges,
        [-0.5, 0.5],
        mfcc_mean[:1],
        shading="flat",
        cmap="viridis",
    )

    fig.colorbar(image0, ax=ax0, label="C0 value")
    ax0.set_yticks([0])
    ax0.set_ylabel("C0")

    save_figure(fig, ax0, paths["mfcc"])

    return paths