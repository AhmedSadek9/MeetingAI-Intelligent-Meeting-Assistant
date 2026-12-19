import unittest
from unittest.mock import patch

import numpy as np

from src import asr
from src.diarization import diarize


def chunk():
    return dict(
        chunk_id=1,
        source_file="synthetic.wav",
        start_sec=10.0,
        end_sec=11.5,
        sample_rate=16000,
        channels=1,
        audio_array=np.full(24000, 0.25, dtype=np.float32)
    )


class TestSharedContract(unittest.TestCase):

    def reject(self, chunks):
        for mode in ("baseline", "fine_tuned"):
            with self.assertRaises(ValueError):
                asr._validate(chunks, mode)

        with patch("src.diarization.extract_embeddings") as extract:
            with self.assertRaises(ValueError):
                diarize(chunks, n_speakers=2)

            extract.assert_not_called()

    def test_non_dictionary(self):
        self.reject([None])

    def test_missing_fields(self):
        for key in chunk():
            with self.subTest(key=key):
                c = chunk()
                del c[key]
                self.reject([c])

    def test_invalid_chunk_ids(self):
        for value in (0, -1, True, "1", 1.5, None):
            with self.subTest(value=value):
                self.reject([{**chunk(), "chunk_id": value}])

    def test_invalid_source(self):
        for value in ("", " ", None, 123):
            with self.subTest(value=value):
                self.reject([{**chunk(), "source_file": value}])

    def test_invalid_timestamp_types(self):
        for key in ("start_sec", "end_sec"):
            for value in ("10.0", True, None):
                with self.subTest(key=key, value=value):
                    self.reject([{**chunk(), key: value}])

    def test_tiny_overlap(self):
        c = {
            **chunk(),
            "chunk_id": 2,
            "start_sec": 11.5 - 0.0000005,
            "end_sec": 13.0 - 0.0000005
        }
        self.reject([chunk(), c])

    def test_duration_over_limit(self):
        c = {
            **chunk(),
            "end_sec": 40.00001,
            "audio_array": np.full(
                480000, 0.25, dtype=np.float32
            )
        }
        self.reject([c])


if __name__ == "__main__":
    unittest.main()
