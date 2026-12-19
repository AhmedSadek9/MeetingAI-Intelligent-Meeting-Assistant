import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.diarization import (
    make_windows,
    normalize_embeddings,
    cluster_embeddings,
    merge_speaker_turns,
    diarize,
)


def chunk(cid=1, start=10.0, duration=5.0):
    audio = np.zeros(
        int(duration * 16000),
        dtype=np.float32
    )

    return {
        "chunk_id": cid,
        "source_file": "synthetic.wav",
        "start_sec": start,
        "end_sec": start + len(audio) / 16000,
        "sample_rate": 16000,
        "channels": 1,
        "audio_array": audio,
    }


class TestDiarization(unittest.TestCase):

    def test_windows(self):
        windows = make_windows([chunk()])
        self.assertEqual(len(windows), 6)
        self.assertEqual(windows[0]["start_sec"], 10)
        self.assertEqual(windows[-1]["end_sec"], 15)

        for w in windows:
            self.assertEqual(w["audio_array"].shape, (24000,))

    def test_short_window(self):
        windows = make_windows([chunk(duration=0.5)])
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["valid_samples"], 8000)
        self.assertEqual(windows[0]["audio_array"].shape, (24000,))
        self.assertEqual(windows[0]["end_sec"], 10.5)

    def test_normalization(self):
        x = np.ones((3, 192), dtype=np.float32)
        normalized = normalize_embeddings(x)
        np.testing.assert_allclose(
            np.linalg.norm(normalized, axis=1),
            1.0,
            atol=1e-6
        )

    def test_zero_embedding(self):
        with self.assertRaises(ValueError):
            normalize_embeddings(np.zeros((2, 192)))

    def test_nonfinite_embedding(self):
        x = np.ones((2, 192))
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            normalize_embeddings(x)

    def test_clustering(self):
        rng = np.random.default_rng(20261218)

        for k in (2, 3, 4):
            with self.subTest(k=k):
                centers = np.eye(192)[:k]
                x = np.vstack([
                    c + rng.normal(0, 0.01, (8, 192))
                    for c in centers
                ])

                expected = np.repeat(
                    np.arange(1, k + 1), 8
                )

                labels = cluster_embeddings(x, k)

                self.assertEqual(
                    adjusted_rand_score(expected, labels),
                    1.0
                )

    def test_insufficient_embeddings(self):
        with self.assertRaises(ValueError):
            cluster_embeddings(np.ones((1, 192)), 2)

    def test_speaker_change(self):
        windows = make_windows([chunk()])
        turns = merge_speaker_turns(
            windows, [1, 1, 1, 2, 2, 2]
        )

        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["end_sec"], 12.625)
        self.assertEqual(turns[1]["start_sec"], 12.625)
        self.assertEqual(turns[-1]["end_sec"], 15)

    def test_preserve_silence(self):
        windows = make_windows([
            chunk(1, 10, 1.5),
            chunk(2, 15, 1.5)
        ])

        turns = merge_speaker_turns(windows, [1, 1])

        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["end_sec"], 11.5)
        self.assertEqual(turns[1]["start_sec"], 15)

    def test_contiguous_merge(self):
        windows = make_windows([
            chunk(1, 10, 1.5),
            chunk(2, 11.5, 1.5)
        ])

        turns = merge_speaker_turns(windows, [1, 1])

        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["end_sec"], 13)

    def test_label_mismatch(self):
        with self.assertRaises(ValueError):
            merge_speaker_turns(make_windows([chunk()]), [1])

    def test_empty_input(self):
        self.assertEqual(diarize([], n_speakers=2), [])

    def test_invalid_speaker_count(self):
        for k in (0, 1, 5, True, 2.5):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    diarize([], n_speakers=k)

    def test_invalid_sample_rate(self):
        c = chunk()
        c["sample_rate"] = 8000

        with self.assertRaises(ValueError):
            diarize([c], n_speakers=2)

    def test_invalid_dtype(self):
        c = chunk()
        c["audio_array"] = c["audio_array"].astype(np.float64)

        with self.assertRaises(ValueError):
            diarize([c], n_speakers=2)

    def test_invalid_duration(self):
        c = chunk()
        c["end_sec"] += 1

        with self.assertRaises(ValueError):
            diarize([c], n_speakers=2)

    def test_overlapping_chunks(self):
        with self.assertRaises(ValueError):
            diarize([
                chunk(1, 10, 5),
                chunk(2, 12, 5)
            ], n_speakers=2)

    def test_duplicate_chunk_id(self):
        with self.assertRaises(ValueError):
            diarize([
                chunk(1, 10, 5),
                chunk(1, 20, 5)
            ], n_speakers=2)

    def test_mixed_recordings(self):
        c1 = chunk(1, 10, 5)
        c2 = chunk(2, 20, 5)
        c2["source_file"] = "another.wav"

        with self.assertRaises(ValueError):
            diarize([c1, c2], n_speakers=2)

    def test_insufficient_windows(self):
        with self.assertRaises(ValueError):
            diarize([chunk(duration=0.5)], n_speakers=2)

    @patch("src.diarization.extract_embeddings")
    def test_complete_pipeline_mocked(self, mock_extract):
        x = np.zeros((6, 192), dtype=np.float32)
        x[:3, 0] = 1
        x[3:, 1] = 1

        mock_extract.return_value = x

        turns = diarize([chunk()], n_speakers=2)

        mock_extract.assert_called_once()
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["speaker_id"], "Speaker 1")
        self.assertEqual(turns[1]["speaker_id"], "Speaker 2")
        self.assertEqual(turns[0]["start_sec"], 10)
        self.assertEqual(turns[0]["end_sec"], 12.625)
        self.assertEqual(turns[-1]["end_sec"], 15)


if __name__ == "__main__":
    unittest.main()
