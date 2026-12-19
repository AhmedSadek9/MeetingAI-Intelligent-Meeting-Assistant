import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.image import imread

from src.audio_visualizations import render_audio_plots


class TestAudioVisualizations(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_audio(self, samples, sr=16000, channels=1):
        return SimpleNamespace(
            audio_array=np.asarray(samples, dtype=np.float32),
            sample_rate=sr,
            channels=channels,
        )

    def verify_images(self, paths):
        self.assertEqual(
            set(paths),
            {"waveform", "spectrogram", "mfcc"},
        )

        for path in paths.values():
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

            image = imread(path)

            self.assertEqual(image.ndim, 3)
            self.assertTrue(np.all(np.isfinite(image)))

    def test_three_valid_images(self):
        t = np.arange(16000) / 16000
        audio = self.make_audio(
            0.5 * np.sin(2 * np.pi * 440 * t)
        )

        paths = render_audio_plots(
            audio, self.root / "normal"
        )

        self.verify_images(paths)

    def test_silence(self):
        audio = self.make_audio(np.zeros(16000))

        paths = render_audio_plots(
            audio, self.root / "silence"
        )

        self.verify_images(paths)

    def test_very_short_audio(self):
        audio = self.make_audio([0.1, -0.1] * 40)

        paths = render_audio_plots(
            audio, self.root / "short"
        )

        self.verify_images(paths)

    def test_single_sample(self):
        audio = self.make_audio([0.1])

        paths = render_audio_plots(
            audio, self.root / "single"
        )

        self.verify_images(paths)

    def test_audio_not_modified(self):
        audio = self.make_audio(
            np.linspace(-0.5, 0.5, 16000)
        )

        original = audio.audio_array.copy()

        render_audio_plots(
            audio, self.root / "unchanged"
        )

        np.testing.assert_array_equal(
            audio.audio_array, original
        )

    def test_empty_audio_rejected(self):
        audio = self.make_audio([])

        with self.assertRaises(ValueError):
            render_audio_plots(
                audio, self.root / "empty"
            )

    def test_nonfinite_audio_rejected(self):
        audio = self.make_audio([0.1, np.nan])

        with self.assertRaises(ValueError):
            render_audio_plots(
                audio, self.root / "nan"
            )

    def test_invalid_sample_rate_rejected(self):
        audio = self.make_audio(
            np.zeros(8000), sr=8000
        )

        with self.assertRaises(ValueError):
            render_audio_plots(
                audio, self.root / "invalid_sr"
            )

    def test_stereo_rejected(self):
        audio = self.make_audio(
            np.zeros((100, 2)), channels=2
        )

        with self.assertRaises(ValueError):
            render_audio_plots(
                audio, self.root / "stereo"
            )

    def test_existing_output_preserved(self):
        destination = self.root / "existing"
        destination.mkdir()

        sentinel = destination / "waveform.png"
        sentinel.write_bytes(b"original content")

        audio = self.make_audio(np.zeros(16000))

        with self.assertRaises(FileExistsError):
            render_audio_plots(audio, destination)

        self.assertEqual(
            sentinel.read_bytes(),
            b"original content",
        )

    def test_batched_feature_aggregation(self):
        t = np.arange(32000) / 16000

        audio = self.make_audio(
            0.5 * np.sin(2 * np.pi * 880 * t)
        )

        with patch(
            "src.audio_visualizations.BATCH_FRAMES", 16
        ), patch(
            "src.audio_visualizations.MAX_FEATURE_COLUMNS", 20
        ):
            paths = render_audio_plots(
                audio, self.root / "batched"
            )

        self.verify_images(paths)


if __name__ == "__main__":
    unittest.main()