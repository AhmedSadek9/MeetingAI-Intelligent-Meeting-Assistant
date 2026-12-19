import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_preprocessing import preprocess_audio


class AudioPreprocessingTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_audio(self, name, audio, sr=16000):
        path = self.root / name
        sf.write(path, audio, sr, subtype="FLOAT")
        return path

    def tone(self, sr=16000, duration=1.0, amplitude=0.2):
        t = np.arange(int(sr * duration)) / sr
        return (
            amplitude * np.sin(2 * np.pi * 440 * t)
        ).astype(np.float32)

    def test_mono_16khz(self):
        audio = self.tone()
        path = self.make_audio("mono.wav", audio)
        result = preprocess_audio(path, normalize=False)

        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(result.channels, 1)
        self.assertEqual(result.audio_array.ndim, 1)
        self.assertEqual(result.audio_array.dtype, np.float32)
        np.testing.assert_allclose(
            result.audio_array, audio, atol=1e-6
        )

    def test_stereo_to_mono(self):
        left = self.tone(amplitude=0.2)
        right = self.tone(amplitude=0.4)
        stereo = np.column_stack([left, right])

        path = self.make_audio("stereo.wav", stereo)
        result = preprocess_audio(path, normalize=False)

        self.assertEqual(result.original_channels, 2)
        self.assertEqual(result.channels, 1)

        np.testing.assert_allclose(
            result.audio_array,
            (left + right) / 2,
            atol=1e-6,
        )

    def test_resampling_44100(self):
        audio = self.tone(sr=44100)
        path = self.make_audio("44k.wav", audio, 44100)
        result = preprocess_audio(path)

        self.assertEqual(result.original_sample_rate, 44100)
        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(len(result.audio_array), 16000)

    def test_resampling_48000(self):
        audio = self.tone(sr=48000)
        path = self.make_audio("48k.wav", audio, 48000)
        result = preprocess_audio(path)

        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(len(result.audio_array), 16000)

    def test_resampling_8000(self):
        audio = self.tone(sr=8000)
        path = self.make_audio("8k.wav", audio, 8000)
        result = preprocess_audio(path)

        self.assertEqual(result.sample_rate, 16000)
        self.assertEqual(len(result.audio_array), 16000)

    def test_normalization(self):
        path = self.make_audio("normal.wav", self.tone())
        result = preprocess_audio(path)

        self.assertAlmostEqual(
            result.peak_after_normalization,
            0.95,
            places=5,
        )

    def test_maximum_gain(self):
        audio = self.tone(amplitude=0.001)
        path = self.make_audio("quiet.wav", audio)
        result = preprocess_audio(path)

        self.assertEqual(result.normalization_gain, 20.0)
        self.assertLessEqual(
            result.peak_after_normalization, 0.021
        )

    def test_silent_audio(self):
        audio = np.zeros(16000, dtype=np.float32)
        path = self.make_audio("silence.wav", audio)
        result = preprocess_audio(path)

        self.assertEqual(result.normalization_gain, 1.0)
        self.assertEqual(result.peak_after_normalization, 0.0)
        self.assertEqual(len(result.audio_array), 16000)

    def test_near_silent_audio(self):
        audio = self.tone(amplitude=1e-6)
        path = self.make_audio("near_silent.wav", audio)
        result = preprocess_audio(path)

        self.assertEqual(result.normalization_gain, 1.0)

    def test_timeline_preservation(self):
        audio = np.zeros(44100 * 3, dtype=np.float32)
        audio[44100:88200] = self.tone(sr=44100)

        path = self.make_audio("timeline.wav", audio, 44100)
        result = preprocess_audio(path, normalize=False)

        self.assertEqual(len(result.audio_array), 48000)

        active = np.flatnonzero(
            np.abs(result.audio_array) > 0.02
        )

        self.assertGreater(len(active), 0)

        self.assertAlmostEqual(
            active[0] / 16000, 1.0, delta=0.002
        )

        self.assertAlmostEqual(
            active[-1] / 16000, 2.0, delta=0.002
        )

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            preprocess_audio(self.root / "missing.wav")

    def test_invalid_extension(self):
        path = self.root / "invalid.txt"
        path.write_text("Not audio")

        with self.assertRaises(ValueError):
            preprocess_audio(path)

    def test_corrupted_audio(self):
        path = self.root / "corrupted.wav"
        path.write_bytes(b"Invalid WAV content")

        with self.assertRaises(ValueError):
            preprocess_audio(path)

    def test_empty_audio(self):
        path = self.make_audio(
            "empty.wav",
            np.array([], dtype=np.float32),
        )

        with self.assertRaises(ValueError):
            preprocess_audio(path)

    def test_non_finite_audio(self):
        audio = self.tone()
        audio[100] = np.nan
        path = self.make_audio("nan.wav", audio)

        with self.assertRaises(ValueError):
            preprocess_audio(path)

    def test_invalid_parameters(self):
        path = self.make_audio("params.wav", self.tone())

        for kwargs in (
            {"target_peak": 1.5},
            {"target_peak": 0},
            {"silence_floor": -1},
            {"max_gain": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    preprocess_audio(path, **kwargs)


if __name__ == "__main__":
    unittest.main()