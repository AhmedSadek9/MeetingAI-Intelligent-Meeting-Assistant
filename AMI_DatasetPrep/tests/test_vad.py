import unittest
from dataclasses import replace

import numpy as np

from src.audio_preprocessing import PreprocessedAudio
from src.vad import detect_speech, VADConfig


class VADTests(unittest.TestCase):

    SR = 16000

    def make_audio(self, duration, regions=()):
        samples = np.zeros(
            round(duration * self.SR),
            dtype=np.float32,
        )

        for start, end, amplitude in regions:
            first = round(start * self.SR)
            last = round(end * self.SR)

            t = np.arange(last - first) / self.SR

            samples[first:last] = (
                amplitude * np.sin(2 * np.pi * 440 * t)
            )

        peak = (
            float(np.max(np.abs(samples)))
            if samples.size else 0.0
        )

        return PreprocessedAudio(
            source_file="synthetic.wav",
            audio_array=samples,
            sample_rate=self.SR,
            channels=1,
            original_sample_rate=self.SR,
            original_channels=1,
            original_duration_sec=len(samples) / self.SR,
            duration_sec=len(samples) / self.SR,
            peak_before_normalization=peak,
            peak_after_normalization=peak,
            normalization_gain=1.0,
        )

    def assert_valid_chunks(self, audio, chunks):
        previous_end = 0.0

        for index, chunk in enumerate(chunks, start=1):

            self.assertEqual(
                chunk.chunk_id,
                f"chunk_{index:06d}",
            )

            self.assertEqual(
                chunk.source_file,
                audio.source_file,
            )

            self.assertGreaterEqual(
                chunk.start_sec,
                previous_end,
            )

            self.assertGreater(
                chunk.end_sec,
                chunk.start_sec,
            )

            self.assertLessEqual(
                chunk.end_sec,
                audio.duration_sec,
            )

            self.assertLessEqual(
                chunk.duration_sec,
                30.0 + 1e-9,
            )

            self.assertEqual(chunk.sample_rate, 16000)
            self.assertEqual(chunk.channels, 1)
            self.assertEqual(chunk.audio_array.ndim, 1)
            self.assertEqual(chunk.audio_array.dtype, np.float32)

            start = round(chunk.start_sec * self.SR)
            end = round(chunk.end_sec * self.SR)

            self.assertEqual(
                len(chunk.audio_array),
                end - start,
            )

            np.testing.assert_array_equal(
                chunk.audio_array,
                audio.audio_array[start:end],
            )

            previous_end = chunk.end_sec

    def test_silent_audio(self):
        audio = self.make_audio(5)
        self.assertEqual(detect_speech(audio), [])

    def test_empty_audio(self):
        audio = self.make_audio(0)
        self.assertEqual(detect_speech(audio), [])

    def test_near_silent_audio(self):
        audio = self.make_audio(
            3, [(0, 3, 1e-6)]
        )
        self.assertEqual(detect_speech(audio), [])

    def test_single_speech_region(self):
        audio = self.make_audio(
            5, [(1, 3, 0.2)]
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 1)
        self.assertAlmostEqual(
            chunks[0].start_sec, 1, delta=0.04
        )
        self.assertAlmostEqual(
            chunks[0].end_sec, 3, delta=0.04
        )

        self.assert_valid_chunks(audio, chunks)

    def test_short_gap_merging(self):
        audio = self.make_audio(
            6,
            [(1, 2, 0.2), (2.2, 4, 0.2)],
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 1)
        self.assert_valid_chunks(audio, chunks)

    def test_long_gap_separation(self):
        audio = self.make_audio(
            8,
            [(1, 2, 0.2), (4, 6, 0.2)],
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 2)
        self.assert_valid_chunks(audio, chunks)

    def test_short_isolated_region_removed(self):
        audio = self.make_audio(
            3, [(1, 1.1, 0.2)]
        )

        self.assertEqual(detect_speech(audio), [])

    def test_exact_30_second_region(self):
        audio = self.make_audio(
            30, [(0, 30, 0.2)]
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].duration_sec, 30)
        self.assert_valid_chunks(audio, chunks)

    def test_long_region_splitting(self):
        audio = self.make_audio(
            65, [(0, 65, 0.2)]
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 3)

        self.assertEqual(
            [c.duration_sec for c in chunks],
            [30, 30, 5],
        )

        self.assert_valid_chunks(audio, chunks)

    def test_no_sample_loss_during_splitting(self):
        audio = self.make_audio(
            61, [(0, 61, 0.2)]
        )

        chunks = detect_speech(audio)

        reconstructed = np.concatenate(
            [c.audio_array for c in chunks]
        )

        np.testing.assert_array_equal(
            reconstructed,
            audio.audio_array,
        )

    def test_short_final_chunk_preserved(self):
        audio = self.make_audio(
            30.1, [(0, 30.1, 0.2)]
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 2)

        self.assertAlmostEqual(
            chunks[1].duration_sec,
            0.1,
            places=6,
        )

        self.assert_valid_chunks(audio, chunks)

    def test_speech_at_recording_end(self):
        audio = self.make_audio(
            5, [(4, 5, 0.2)]
        )

        chunks = detect_speech(audio)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].end_sec, 5)
        self.assert_valid_chunks(audio, chunks)

    def test_configurable_threshold(self):
        audio = self.make_audio(
            3, [(0, 3, 0.05)]
        )

        low = detect_speech(
            audio,
            VADConfig(energy_threshold=0.01),
        )

        high = detect_speech(
            audio,
            VADConfig(energy_threshold=0.1),
        )

        self.assertEqual(len(low), 1)
        self.assertEqual(len(high), 0)

    def test_configurable_merge_gap(self):
        audio = self.make_audio(
            6,
            [(1, 2, 0.2), (2.3, 4, 0.2)],
        )

        merged = detect_speech(
            audio,
            VADConfig(merge_gap_sec=0.4),
        )

        separate = detect_speech(
            audio,
            VADConfig(merge_gap_sec=0.1),
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(len(separate), 2)

    def test_configurable_max_chunk(self):
        audio = self.make_audio(
            25, [(0, 25, 0.2)]
        )

        chunks = detect_speech(
            audio,
            VADConfig(max_chunk_sec=10),
        )

        self.assertEqual(
            [c.duration_sec for c in chunks],
            [10, 10, 5],
        )

        self.assert_valid_chunks(audio, chunks)

    def test_invalid_sample_rate(self):
        audio = replace(
            self.make_audio(2),
            sample_rate=44100,
        )

        with self.assertRaises(ValueError):
            detect_speech(audio)

    def test_invalid_channels(self):
        audio = replace(
            self.make_audio(2),
            channels=2,
        )

        with self.assertRaises(ValueError):
            detect_speech(audio)

    def test_invalid_waveform_shape(self):
        audio = self.make_audio(2)

        audio.audio_array = np.column_stack(
            [audio.audio_array, audio.audio_array]
        )

        with self.assertRaises(ValueError):
            detect_speech(audio)

    def test_non_finite_audio(self):
        audio = self.make_audio(2)
        audio.audio_array[100] = np.nan

        with self.assertRaises(ValueError):
            detect_speech(audio)

    def test_invalid_configurations(self):
        audio = self.make_audio(2)

        invalid_configs = [
            VADConfig(frame_ms=0),
            VADConfig(hop_ms=0),
            VADConfig(hop_ms=40),
            VADConfig(energy_threshold=0),
            VADConfig(energy_threshold=1.5),
            VADConfig(min_speech_sec=0),
            VADConfig(merge_gap_sec=-1),
            VADConfig(max_chunk_sec=31),
            VADConfig(max_chunk_sec=0.1),
            VADConfig(energy_threshold=float("nan")),
            VADConfig(frame_ms=0.001, hop_ms=0.001),
        ]

        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    detect_speech(audio, config)

    def test_deterministic_output(self):
        audio = self.make_audio(
            8,
            [(1, 3, 0.2), (5, 7, 0.2)],
        )

        first = detect_speech(audio)
        second = detect_speech(audio)

        self.assertEqual(len(first), len(second))

        for a, b in zip(first, second):
            self.assertEqual(a.chunk_id, b.chunk_id)
            self.assertEqual(a.start_sec, b.start_sec)
            self.assertEqual(a.end_sec, b.end_sec)

            np.testing.assert_array_equal(
                a.audio_array,
                b.audio_array,
            )


if __name__ == "__main__":
    unittest.main()