"""Unit tests for the real MeetingAI inference adapter."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from src.real_engine import real_inference
from src.pipeline import PipelineError


class TestRealEngine(unittest.TestCase):

    def setUp(self):
        self.chunks = [{"chunk_id": 1}]

        self.rows = [{
            "chunk_id": 1,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "text": "Hello everyone.",
            "language": "English",
            "model_id": "baseline",
            "processing_time": 0.1,
        }]

        self.report = [{
            "chunk_id": 1,
            "attempts": 1,
            "review": [],
        }]

        self.turns = [{
            "start_sec": 0.0,
            "end_sec": 1.0,
            "speaker_id": "Speaker 1",
        }]

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_successful_alignment(self, asr, diarize):
        asr.return_value = (self.rows, self.report)
        diarize.return_value = self.turns

        original_rows = deepcopy(self.rows)
        original_turns = deepcopy(self.turns)
        original_chunks = deepcopy(self.chunks)

        rows, report = real_inference(
            self.chunks,
            model_id="baseline",
            n_speakers=2,
        )

        asr.assert_called_once_with(
            self.chunks,
            model_id="baseline",
        )

        diarize.assert_called_once_with(
            self.chunks,
            n_speakers=2,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["speaker_id"], "Speaker 1")
        self.assertEqual(rows[0]["text"], "Hello everyone.")
        self.assertEqual(report, self.report)
        self.assertEqual(self.rows, original_rows)
        self.assertEqual(self.turns, original_turns)
        self.assertEqual(self.chunks, original_chunks)

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_model_and_speaker_forwarding(self, asr, diarize):
        for model in ("baseline", "fine_tuned"):
            for count in (2, 3, 4):
                with self.subTest(model=model, count=count):
                    asr.reset_mock()
                    diarize.reset_mock()

                    asr.return_value = (self.rows, self.report)
                    diarize.return_value = self.turns

                    real_inference(
                        self.chunks,
                        model_id=model,
                        n_speakers=count,
                    )

                    asr.assert_called_once_with(
                        self.chunks,
                        model_id=model,
                    )

                    diarize.assert_called_once_with(
                        self.chunks,
                        n_speakers=count,
                    )

    @patch("src.real_engine.align_segments")
    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_empty_transcript(self, asr, diarize, align):
        asr.return_value = ([], self.report)

        rows, report = real_inference(
            self.chunks,
            model_id="baseline",
            n_speakers=2,
        )

        self.assertEqual(rows, [])
        self.assertEqual(report, self.report)

        diarize.assert_not_called()
        align.assert_not_called()

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_unknown_speaker(self, asr, diarize):
        asr.return_value = (self.rows, self.report)
        diarize.return_value = []

        rows, report = real_inference(
            self.chunks,
            model_id="baseline",
            n_speakers=2,
        )

        self.assertEqual(rows[0]["speaker_id"], "Unknown")
        self.assertEqual(report, self.report)


class TestRealEngineErrors(unittest.TestCase):

    @patch("src.real_engine.transcribe_with_report")
    def test_invalid_options(self, asr):
        for model, count in (
            ("invalid", 2),
            ("baseline", 1),
            ("baseline", 5),
            ("baseline", True),
            ("baseline", 2.0),
        ):
            with self.subTest(model=model, count=count):
                with self.assertRaises(PipelineError) as ctx:
                    real_inference(
                        [],
                        model_id=model,
                        n_speakers=count,
                    )

                self.assertEqual(ctx.exception.code, "INVALID_OPTIONS")
                self.assertEqual(ctx.exception.status_code, 422)

        asr.assert_not_called()

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_whisper_unavailable(self, asr, diarize):
        from src.asr import ModelUnavailable

        asr.side_effect = ModelUnavailable("Private model path")

        with self.assertRaises(PipelineError) as ctx:
            real_inference(
                [],
                model_id="fine_tuned",
                n_speakers=2,
            )

        self.assertEqual(ctx.exception.code, "MODEL_UNAVAILABLE")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertNotIn("Private model path", ctx.exception.message)
        asr.assert_called_once_with([], model_id="fine_tuned")
        diarize.assert_not_called()

    @patch("src.real_engine.align_segments")
    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_ecapa_unavailable(self, asr, diarize, align):
        asr.return_value = ([{"text": "Hello"}], [])
        diarize.side_effect = FileNotFoundError("Private model path")

        with self.assertRaises(PipelineError) as ctx:
            real_inference(
                [],
                model_id="baseline",
                n_speakers=2,
            )

        self.assertEqual(ctx.exception.code, "MODEL_UNAVAILABLE")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertNotIn("Private model path", ctx.exception.message)
        align.assert_not_called()

    @patch("src.real_engine.align_segments")
    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_insufficient_speech(self, asr, diarize, align):
        asr.return_value = ([{"text": "Hello"}], [])

        for message in (
            "Insufficient speech windows",
            "Insufficient windows for speaker count",
            "Insufficient distinct speaker clusters",
        ):
            with self.subTest(message=message):
                diarize.side_effect = ValueError(message)

                with self.assertRaises(PipelineError) as ctx:
                    real_inference(
                        [],
                        model_id="baseline",
                        n_speakers=4,
                    )

                self.assertEqual(ctx.exception.code, "INSUFFICIENT_SPEECH")
                self.assertEqual(ctx.exception.status_code, 422)

        align.assert_not_called()

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_unexpected_diarization_error(self, asr, diarize):
        asr.return_value = ([{"text": "Hello"}], [])

        for error in (
            ValueError("Zero-norm embeddings"),
            RuntimeError("Unexpected embedding dimension"),
        ):
            with self.subTest(error=error):
                diarize.side_effect = error

                with self.assertRaises(type(error)) as ctx:
                    real_inference(
                        [],
                        model_id="baseline",
                        n_speakers=2,
                    )

                self.assertIs(ctx.exception, error)

    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_unexpected_asr_error(self, asr, diarize):
        error = RuntimeError("Unexpected inference failure")
        asr.side_effect = error

        with self.assertRaises(RuntimeError) as ctx:
            real_inference(
                [],
                model_id="baseline",
                n_speakers=2,
            )

        self.assertIs(ctx.exception, error)
        diarize.assert_not_called()

    @patch("src.real_engine.align_segments")
    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_alignment_error_propagates(self, asr, diarize, align):
        asr.return_value = ([{"text": "Hello"}], [])
        diarize.return_value = []
        error = ValueError("Overlapping ASR segments")
        align.side_effect = error

        with self.assertRaises(ValueError) as ctx:
            real_inference(
                [],
                model_id="baseline",
                n_speakers=2,
            )

        self.assertIs(ctx.exception, error)

    @patch("src.real_engine.align_segments")
    @patch("src.real_engine.diarize")
    @patch("src.real_engine.transcribe_with_report")
    def test_execution_order(self, asr, diarize, align):
        from unittest.mock import Mock, call

        tracker = Mock()
        tracker.attach_mock(asr, "asr")
        tracker.attach_mock(diarize, "diarize")
        tracker.attach_mock(align, "align")

        chunks = [{"chunk_id": 1}]
        rows = [{"text": "Hello"}]
        turns = [{"speaker_id": "Speaker 1"}]
        report = [{"chunk_id": 1}]
        aligned = [{"text": "Hello", "speaker_id": "Speaker 1"}]

        asr.return_value = (rows, report)
        diarize.return_value = turns
        align.return_value = aligned

        result = real_inference(
            chunks,
            model_id="fine_tuned",
            n_speakers=3,
        )

        self.assertEqual(tracker.mock_calls, [
            call.asr(chunks, model_id="fine_tuned"),
            call.diarize(chunks, n_speakers=3),
            call.align(rows, turns),
        ])

        self.assertIs(result[0], aligned)
        self.assertIs(result[1], report)


if __name__ == "__main__":
    unittest.main()
