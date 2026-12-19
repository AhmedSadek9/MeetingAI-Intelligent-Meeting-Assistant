import hashlib
import tempfile
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import soundfile as sf
from matplotlib.image import imread

from src.audio_preprocessing import preprocess_audio
from src.audio_visualizations import render_audio_plots


def verify(path, destination, name):

    audio = preprocess_audio(path)

    before = hashlib.sha256(
        audio.audio_array
    ).hexdigest()

    start = time.perf_counter()

    plots = render_audio_plots(
        audio,
        destination / name,
    )

    elapsed = time.perf_counter() - start

    after = hashlib.sha256(
        audio.audio_array
    ).hexdigest()

    assert before == after

    assert set(plots) == {
        "waveform",
        "spectrogram",
        "mfcc",
    }

    print(f"\n=== {name.upper()} ===")
    print("Duration:", audio.duration_sec)
    print("Sample rate:", audio.sample_rate)

    for plot_name, file in plots.items():

        assert file.is_file()
        assert file.stat().st_size > 0

        image = imread(file)

        assert image.ndim == 3
        assert np.all(np.isfinite(image))
        assert np.std(image[:, :, :3]) > 0

        print(
            plot_name,
            "PASS",
            image.shape,
            f"{file.stat().st_size / 1024:.2f} KB",
        )

    print("Original waveform unchanged: PASS")
    print("Rendering time:", round(elapsed, 3))
    print("Verification: PASS")


def main():

    destination = (
        Path("results/basmala_visualizations")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    sr = 16000

    with tempfile.TemporaryDirectory() as folder:

        folder = Path(folder)

        # Synthetic audio with silence and two frequencies.
        signal = np.zeros(sr * 6, dtype=np.float32)

        t = np.arange(sr * 2) / sr

        signal[sr:3*sr] = (
            0.3 * np.sin(2 * np.pi * 440 * t)
        )

        signal[4*sr:6*sr] = (
            0.3 * np.sin(2 * np.pi * 880 * t)
        )

        synthetic = folder / "synthetic.wav"

        sf.write(
            synthetic, signal, sr, subtype="FLOAT"
        )

        verify(
            synthetic, destination, "synthetic"
        )

        # Silent recording.
        silent = folder / "silent.wav"

        sf.write(
            silent,
            np.zeros(sr, dtype=np.float32),
            sr,
            subtype="FLOAT",
        )

        verify(
            silent, destination, "silence"
        )

        # Recording shorter than one FFT window.
        short = folder / "short.wav"

        sf.write(
            short,
            np.array([0.1, -0.1] * 40,
                     dtype=np.float32),
            sr,
            subtype="FLOAT",
        )

        verify(
            short, destination, "short_audio"
        )

    # Full training meeting.
    real_audio = Path(
        "data/raw/audio/audio/ES2002a.Mix-Headset.wav"
    )

    verify(
        real_audio, destination, "full_meeting"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Four audio cases: PASS")
    print("Expected images:", 12)
    print("Actual images:", len(
        list(destination.rglob("*.png"))
    ))

    assert len(list(destination.rglob("*.png"))) == 12

    print("Results:", destination.resolve())
    print("ALL VISUALIZATION CHECKS PASSED")


if __name__ == "__main__":
    main()