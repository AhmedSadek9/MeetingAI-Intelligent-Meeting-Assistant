import base64
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.pipeline import run_pipeline, PipelineError


class PipelineTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        sr = 16000
        samples = np.zeros(5 * sr, dtype=np.float32)
        t = np.arange(sr) / sr

        samples[sr:2*sr] = (
            0.3 * np.sin(2 * np.pi * 440 * t)
        )

        samples[3*sr:4*sr] = (
            0.3 * np.sin(2 * np.pi * 880 * t)
        )

        self.active = self.root / "active.wav"
        self.silent = self.root / "silent.wav"

        sf.write(self.active, samples, sr)

        sf.write(
            self.silent,
            np.zeros(sr, dtype=np.float32),
            sr,
        )

    def process(
        self,
        path=None,
        mode="mock",
        model="baseline",
        speakers=2,
        engine=None,
    ):
        return run_pipeline(
            path if path is not None else self.active,
            self.root,
            model_id=model,
            n_speakers=speakers,
            mode=mode,
            engine=engine,
        )

    def test_mock_pipeline(self):
        result = self.process()

        self.assertEqual(result["inference_mode"], "mock")
        self.assertEqual(result["model_id"], "baseline")
        self.assertEqual(result["sample_rate"], 16000)
        self.assertEqual(result["duration_sec"], 5.0)
        self.assertEqual(result["requested_speakers"], 2)
        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual(result["speaker_count"], 2)
        self.assertFalse(result["empty"])
        self.assertEqual(len(result["segments"]), 2)

        for row, chunk in zip(
            result["segments"],
            result["chunk_bounds"],
        ):
            self.assertTrue(
                row["text"].startswith("[DEMO ONLY]")
            )

            self.assertEqual(
                row["chunk_id"], chunk["chunk_id"]
            )

            self.assertEqual(
                row["start_sec"], chunk["start_sec"]
            )

            self.assertEqual(
                row["end_sec"], chunk["end_sec"]
            )

        self.assertEqual(
            set(result["plots"]),
            {"waveform", "spectrogram", "mfcc"},
        )

        for value in result["plots"].values():
            self.assertTrue(
                value.startswith("data:image/png;base64,")
            )

            decoded = base64.b64decode(
                value.split(",", 1)[1],
                validate=True,
            )

            self.assertTrue(
                decoded.startswith(b"\x89PNG\r\n\x1a\n")
            )

    def test_real_unavailable_no_fake_transcript(self):

        with self.assertRaises(PipelineError) as ctx:
            self.process(mode="real")

        self.assertEqual(
            ctx.exception.code,
            "MODEL_UNAVAILABLE",
        )

        self.assertEqual(ctx.exception.status_code, 503)

    def test_silent_real_mode(self):

        def forbidden_engine(*args, **kwargs):
            self.fail("Inference must not run on silence.")

        result = self.process(
            path=self.silent,
            mode="real",
            engine=forbidden_engine,
        )

        self.assertTrue(result["empty"])
        self.assertEqual(result["reason"], "NO_SPEECH")
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["asr_report"], [])
        self.assertEqual(result["speaker_count"], 0)

    def test_invalid_speaker_count(self):

        with self.assertRaises(PipelineError) as ctx:
            self.process(speakers=5)

        self.assertEqual(ctx.exception.code, "INVALID_OPTIONS")
        self.assertEqual(ctx.exception.status_code, 422)

    def test_invalid_model(self):

        with self.assertRaises(PipelineError) as ctx:
            self.process(model="invalid_model")

        self.assertEqual(ctx.exception.code, "INVALID_OPTIONS")

    def test_empty_file(self):

        path = self.root / "empty.wav"
        path.write_bytes(b"")

        with self.assertRaises(PipelineError) as ctx:
            self.process(path=path)

        self.assertEqual(ctx.exception.code, "INVALID_AUDIO")

    def test_corrupt_file(self):

        path = self.root / "corrupt.wav"
        path.write_bytes(b"not valid audio")

        with self.assertRaises(PipelineError) as ctx:
            self.process(path=path)

        self.assertEqual(ctx.exception.status_code, 400)

    def test_unsupported_extension(self):

        path = self.root / "recording.txt"
        path.write_bytes(self.active.read_bytes())

        with self.assertRaises(PipelineError):
            self.process(path=path)

    def test_extension_content_mismatch(self):

        path = self.root / "fake.mp3"
        path.write_bytes(self.active.read_bytes())

        with self.assertRaises(PipelineError) as ctx:
            self.process(path=path)

        self.assertEqual(ctx.exception.code, "INVALID_AUDIO")

    def test_detected_speech_no_transcript(self):

        calls = []

        def fake_engine(chunks, **kwargs):
            calls.append(len(chunks))

            return [], [{
                "chunk_id": chunks[0]["chunk_id"],
                "review": ["test_empty_response"],
            }]

        result = self.process(
            mode="real",
            engine=fake_engine,
        )

        self.assertEqual(len(calls), 1)
        self.assertTrue(result["empty"])
        self.assertEqual(result["reason"], "NO_TRANSCRIPT")
        self.assertGreater(len(result["asr_report"]), 0)

    def test_unknown_speaker(self):

        def fake_engine(chunks, model_id, n_speakers):

            chunk = chunks[0]

            return [{
                "chunk_id": chunk["chunk_id"],
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "text": "Test fixture.",
                "language": "English",
                "model_id": model_id,
                "processing_time": 0.0,
                "speaker_id": "Unknown",
            }], []

        result = self.process(
            mode="real",
            engine=fake_engine,
        )

        self.assertFalse(result["empty"])
        self.assertEqual(result["speaker_count"], 0)
        self.assertEqual(result["speakers"], [])
        self.assertEqual(
            result["segments"][0]["speaker_id"],
            "Unknown",
        )


if __name__ == "__main__":
    unittest.main()