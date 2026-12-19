"""Permanent unit tests for MeetingAI alignment."""

import unittest
from copy import deepcopy

from src.alignment import (
    overlap_duration,
    assign_speaker,
    align_segments
)


def turn(start, end, speaker):
    return {
        "start_sec": start,
        "end_sec": end,
        "speaker_id": speaker
    }


def segment(start, end, text="Example text", chunk_id=1):
    return {
        "chunk_id": chunk_id,
        "start_sec": start,
        "end_sec": end,
        "text": text,
        "language": "en",
        "model_id": "fine_tuned",
        "processing_time": 0.75
    }


class TestTemporalOverlap(unittest.TestCase):

    def test_partial_overlap(self):
        self.assertAlmostEqual(
            overlap_duration(10, 15, 13, 18), 2
        )

    def test_containment(self):
        self.assertAlmostEqual(
            overlap_duration(10, 20, 12, 16), 4
        )
        self.assertAlmostEqual(
            overlap_duration(12, 16, 10, 20), 4
        )

    def test_identical_intervals(self):
        self.assertAlmostEqual(
            overlap_duration(10, 15, 10, 15), 5
        )

    def test_no_overlap(self):
        self.assertEqual(
            overlap_duration(10, 12, 15, 17), 0
        )

    def test_touching_boundaries(self):
        self.assertEqual(
            overlap_duration(10, 12, 12, 15), 0
        )

    def test_fractional_timestamps(self):
        self.assertAlmostEqual(
            overlap_duration(10.25, 12.75, 11.5, 14),
            1.25
        )

    def test_invalid_intervals(self):
        cases = [
            (-1, 5, 0, 4),
            (5, 2, 0, 4),
            (5, 5, 0, 4),
            (float("nan"), 5, 0, 4),
            (0, float("inf"), 0, 4)
        ]

        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    overlap_duration(*case)


class TestSpeakerAssignment(unittest.TestCase):

    def test_single_speaker(self):
        self.assertEqual(
            assign_speaker(
                10, 15, [turn(10, 15, "Speaker 1")]
            ),
            "Speaker 1"
        )

    def test_dominant_speaker(self):
        cases = [
            (
                [
                    turn(10, 14, "Speaker 1"),
                    turn(14, 16, "Speaker 2")
                ],
                "Speaker 1"
            ),
            (
                [
                    turn(10, 12, "Speaker 1"),
                    turn(12, 16, "Speaker 2")
                ],
                "Speaker 2"
            )
        ]

        for turns, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    assign_speaker(10, 16, turns),
                    expected
                )

    def test_accumulated_overlap(self):
        turns = [
            turn(10, 13, "Speaker 1"),
            turn(13, 17, "Speaker 2"),
            turn(17, 20, "Speaker 1")
        ]

        self.assertEqual(
            assign_speaker(10, 20, turns),
            "Speaker 1"
        )

    def test_equal_overlap(self):
        turns = [
            turn(10, 13, "Speaker 1"),
            turn(13, 16, "Speaker 2")
        ]

        self.assertEqual(
            assign_speaker(10, 16, turns),
            "Unknown"
        )

    def test_no_overlap(self):
        self.assertEqual(
            assign_speaker(
                10, 15, [turn(20, 25, "Speaker 1")]
            ),
            "Unknown"
        )

    def test_empty_turns(self):
        self.assertEqual(
            assign_speaker(10, 15, []),
            "Unknown"
        )

    def test_touching_boundaries(self):
        self.assertEqual(
            assign_speaker(
                10, 15, [turn(15, 20, "Speaker 1")]
            ),
            "Unknown"
        )

    def test_silence_gap(self):
        turns = [
            turn(10, 12, "Speaker 1"),
            turn(16, 19, "Speaker 2")
        ]

        self.assertEqual(
            assign_speaker(10, 20, turns),
            "Speaker 2"
        )

    def test_original_recording_offsets(self):
        turns = [
            turn(590, 594, "Speaker 1"),
            turn(594, 598, "Speaker 2")
        ]

        self.assertEqual(
            assign_speaker(591.160, 597.920, turns),
            "Speaker 2"
        )

    def test_invalid_turns(self):
        cases = [
            [
                turn(10, 14, "Speaker 1"),
                turn(12, 16, "Speaker 2")
            ],
            [
                turn(15, 17, "Speaker 1"),
                turn(10, 12, "Speaker 2")
            ],
            [turn(10, 15, "")],
            [turn(15, 10, "Speaker 1")]
        ]

        for turns in cases:
            with self.subTest(turns=turns):
                with self.assertRaises(ValueError):
                    assign_speaker(10, 20, turns)


class TestAlignment(unittest.TestCase):

    def setUp(self):
        self.segments = [
            segment(10, 14, "Hello everyone."),
            segment(14, 18, "Start the meeting."),
            segment(20, 23, "Another sentence.", 2)
        ]

        self.turns = [
            turn(10, 14, "Speaker 1"),
            turn(14, 18, "Speaker 2")
        ]

    def test_complete_alignment(self):
        result = align_segments(
            self.segments, self.turns
        )

        self.assertEqual(len(result), 3)

        self.assertEqual(
            [row["speaker_id"] for row in result],
            ["Speaker 1", "Speaker 2", "Unknown"]
        )

    def test_original_fields_preserved(self):
        result = align_segments(
            self.segments, self.turns
        )

        for original, aligned in zip(
            self.segments, result
        ):
            for key, value in original.items():
                self.assertEqual(aligned[key], value)

    def test_no_input_mutation(self):
        original_segments = deepcopy(self.segments)
        original_turns = deepcopy(self.turns)

        result = align_segments(
            self.segments, self.turns
        )

        self.assertEqual(
            self.segments, original_segments
        )
        self.assertEqual(
            self.turns, original_turns
        )
        self.assertIsNot(result[0], self.segments[0])

    def test_chronological_order(self):
        result = align_segments(
            list(reversed(self.segments)),
            self.turns
        )

        self.assertEqual(
            [row["start_sec"] for row in result],
            [10, 14, 20]
        )

    def test_empty_asr(self):
        self.assertEqual(
            align_segments([], self.turns), []
        )

    def test_empty_diarization(self):
        result = align_segments(self.segments, [])

        self.assertTrue(
            all(
                row["speaker_id"] == "Unknown"
                for row in result
            )
        )

    def test_both_inputs_empty(self):
        self.assertEqual(
            align_segments([], []), []
        )

    def test_original_timestamps(self):
        result = align_segments(
            [segment(591.160, 597.920)],
            [turn(591.160, 597.920, "Speaker 1")]
        )

        self.assertEqual(
            result[0]["start_sec"], 591.160
        )
        self.assertEqual(
            result[0]["end_sec"], 597.920
        )

    def test_speaker_change_inside_chunk(self):
        result = align_segments(
            [
                segment(10, 14, "First", 1),
                segment(14, 18, "Second", 1)
            ],
            self.turns
        )

        self.assertEqual(
            [row["speaker_id"] for row in result],
            ["Speaker 1", "Speaker 2"]
        )

    def test_ambiguous_segment_preserved(self):
        result = align_segments(
            [segment(10, 18, "Complete sentence.")],
            self.turns
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["speaker_id"], "Unknown"
        )
        self.assertEqual(
            result[0]["text"], "Complete sentence."
        )

    def test_dominant_speaker_inside_segment(self):
        result = align_segments(
            [segment(10, 16, "Complete sentence.")],
            self.turns
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["speaker_id"], "Speaker 1"
        )
        self.assertEqual(
            result[0]["text"], "Complete sentence."
        )

    def test_missing_fields(self):
        with self.assertRaises(ValueError):
            align_segments(
                [{"text": "Incomplete"}],
                self.turns
            )

    def test_invalid_timestamps(self):
        with self.assertRaises(ValueError):
            align_segments(
                [segment(15, 10)], self.turns
            )

    def test_empty_text(self):
        with self.assertRaises(ValueError):
            align_segments(
                [segment(10, 15, "   ")],
                self.turns
            )

    def test_overlapping_segments(self):
        with self.assertRaises(ValueError):
            align_segments(
                [
                    segment(10, 15),
                    segment(14, 18)
                ],
                self.turns
            )

    def test_invalid_processing_time(self):
        for value in [-1, float("nan"), float("inf")]:
            with self.subTest(value=value):
                row = dict(
                    self.segments[0],
                    processing_time=value
                )

                with self.assertRaises(ValueError):
                    align_segments([row], self.turns)

    def test_invalid_turns_with_empty_asr(self):
        with self.assertRaises(ValueError):
            align_segments(
                [],
                [turn(15, 10, "Speaker 1")]
            )

    def test_invalid_input_types(self):
        cases = [
            (None, []),
            ([], None),
            ([123], [])
        ]

        for rows, turns in cases:
            with self.subTest(rows=rows, turns=turns):
                with self.assertRaises(ValueError):
                    align_segments(rows, turns)


if __name__ == "__main__":
    unittest.main()
