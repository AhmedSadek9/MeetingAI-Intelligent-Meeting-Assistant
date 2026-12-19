import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.vad_runtime import (
    FINAL_CONFIG,
    prepare_runtime_audio,
)


class VADRuntimeTests(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

        self.root = Path(self.folder.name)
        self.sr = 16000

    def write_audio(self, samples, name="meeting.wav", sr=16000):
        path = self.root / name
        sf.write(path, samples, sr, subtype="FLOAT")
        return path

    def test_selected_configuration(self):
        self.assertEqual(FINAL_CONFIG.energy_threshold, 0.001)
        self.assertEqual(FINAL_CONFIG.frame_ms, 30.0)
        self.assertEqual(FINAL_CONFIG.hop_ms, 10.0)
        self.assertEqual(FINAL_CONFIG.merge_gap_sec, 0.4)
        self.assertEqual(FINAL_CONFIG.min_speech_sec, 0.3)
        self.assertEqual(FINAL_CONFIG.max_chunk_sec, 30.0)

    def test_shared_chunk_contract(self):
        samples = np.zeros(8 * self.sr, dtype=np.float32)

        samples[self.sr:3*self.sr] = 0.2
        samples[5*self.sr:7*self.sr] = 0.2

        path = self.write_audio(samples)

        audio, chunks = prepare_runtime_audio(path)

        self.assertEqual(len(chunks), 2)

        required = {
            "chunk_id",
            "source_file",
            "start_sec",
            "end_sec",
            "sample_rate",
            "channels",
            "audio_array",
        }

        previous_end = 0.0

        for index, chunk in enumerate(chunks, start=1):
            self.assertEqual(set(chunk), required)
            self.assertIs(type(chunk["chunk_id"]), int)
            self.assertEqual(chunk["chunk_id"], index)
            self.assertEqual(chunk["source_file"], path.name)

            self.assertEqual(chunk["sample_rate"], self.sr)
            self.assertEqual(chunk["channels"], 1)

            self.assertGreaterEqual(
                chunk["start_sec"],
                previous_end,
            )

            first = round(chunk["start_sec"] * self.sr)
            last = round(chunk["end_sec"] * self.sr)

            waveform = chunk["audio_array"]

            self.assertEqual(waveform.dtype, np.float32)
            self.assertEqual(waveform.ndim, 1)
            self.assertTrue(waveform.flags.c_contiguous)
            self.assertTrue(np.all(np.isfinite(waveform)))
            self.assertLessEqual(np.max(np.abs(waveform)), 1.0)

            self.assertEqual(len(waveform), last - first)

            np.testing.assert_array_equal(
                waveform,
                audio.audio_array[first:last],
            )

            previous_end = chunk["end_sec"]

    def test_silence(self):
        path = self.write_audio(
            np.zeros(2 * self.sr, dtype=np.float32)
        )

        _, chunks = prepare_runtime_audio(path)

        self.assertEqual(chunks, [])

    def test_long_speech_splitting(self):
        samples = np.full(
            65 * self.sr,
            0.2,
            dtype=np.float32,
        )

        path = self.write_audio(samples)

        audio, chunks = prepare_runtime_audio(path)

        self.assertEqual(len(chunks), 3)

        lengths = [
            len(chunk["audio_array"])
            for chunk in chunks
        ]

        self.assertEqual(
            lengths,
            [480000, 480000, 80000],
        )

        merged = np.concatenate([
            chunk["audio_array"]
            for chunk in chunks
        ])

        np.testing.assert_array_equal(
            merged,
            audio.audio_array,
        )

    def test_display_filename(self):
        path = self.write_audio(
            np.full(self.sr, 0.2, dtype=np.float32)
        )

        _, chunks = prepare_runtime_audio(
            path,
            source_name=r"C:\private\uploaded_meeting.wav",
        )

        self.assertGreater(len(chunks), 0)

        self.assertEqual(
            chunks[0]["source_file"],
            "uploaded_meeting.wav",
        )

    def test_invalid_display_filename(self):
        path = self.write_audio(
            np.full(self.sr, 0.2, dtype=np.float32)
        )

        with self.assertRaises(ValueError):
            prepare_runtime_audio(path, source_name=" ")

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            prepare_runtime_audio(
                self.root / "missing.wav"
            )

    def test_corrupted_file(self):
        path = self.root / "corrupted.wav"
        path.write_bytes(b"invalid wav content")

        with self.assertRaises(ValueError):
            prepare_runtime_audio(path)

    def test_stereo_resampling(self):
        stereo = np.full(
            (44100, 2),
            0.2,
            dtype=np.float32,
        )

        path = self.write_audio(stereo, sr=44100)

        audio, chunks = prepare_runtime_audio(path)

        self.assertEqual(audio.sample_rate, 16000)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(len(audio.audio_array), 16000)
        self.assertGreater(len(chunks), 0)


if __name__ == "__main__":
    unittest.main()