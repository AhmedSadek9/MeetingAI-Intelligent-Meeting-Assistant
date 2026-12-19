import unittest
import tempfile
from pathlib import Path

from src.speaker_evaluation import (
    load_reference_turns,
    load_word_reference_turns,
    optimal_speaker_mapping,
    evaluate_speakers,
)


def turn(start, end, speaker):
    return {
        "start_sec": start,
        "end_sec": end,
        "speaker_id": speaker,
    }


class TestReferenceExtraction(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_xml(self, name, content):
        (self.root / name).write_text(
            content, encoding="utf-8"
        )

    def test_segment_extraction(self):
        self.write_xml(
            "TEST.A.segments.xml",
            '<root><segment transcriber_start="1" '
            'transcriber_end="3"/></root>'
        )
        self.assertEqual(
            load_reference_turns(self.root, "TEST"),
            [turn(1, 3, "A")]
        )

    def test_reference_overlap_preserved(self):
        for speaker in ("A", "B"):
            self.write_xml(
                f"TEST.{speaker}.segments.xml",
                '<root><segment transcriber_start="1" '
                'transcriber_end="3"/></root>'
            )

        self.assertEqual(
            load_reference_turns(self.root, "TEST"),
            [turn(1, 3, "A"), turn(1, 3, "B")]
        )

    def test_word_filtering(self):
        self.write_xml(
            "TEST.A.words.xml",
            """
            <root>
                <w starttime="1" endtime="2">Hello</w>
                <w starttime="2" endtime="2"
                   punc="true">.</w>
                <vocalsound starttime="3" endtime="4"
                            type="laugh"/>
                <w starttime="5" endtime="6"
                   trunc="true">th</w>
                <gap starttime="6" endtime="7"/>
            </root>
            """
        )

        self.assertEqual(
            load_word_reference_turns(self.root, "TEST"),
            [turn(1, 2, "A"), turn(5, 6, "A")]
        )

    def test_missing_annotations(self):
        with self.assertRaises(FileNotFoundError):
            load_reference_turns(self.root, "TEST")

        with self.assertRaises(FileNotFoundError):
            load_word_reference_turns(self.root, "TEST")

    def test_invalid_segment(self):
        self.write_xml(
            "TEST.A.segments.xml",
            '<root><segment transcriber_start="3" '
            'transcriber_end="1"/></root>'
        )

        with self.assertRaises(ValueError):
            load_reference_turns(self.root, "TEST")

    def test_invalid_word_interval(self):
        self.write_xml(
            "TEST.A.words.xml",
            '<root><w starttime="2" '
            'endtime="2">Hello</w></root>'
        )

        with self.assertRaises(ValueError):
            load_word_reference_turns(self.root, "TEST")

    def test_invalid_recording_id(self):
        with self.assertRaises(ValueError):
            load_reference_turns(self.root, "../TEST")

    def test_duplicate_speaker_file(self):
        content = (
            '<root><segment transcriber_start="1" '
            'transcriber_end="3"/></root>'
        )

        self.write_xml("TEST.A.segments.xml", content)

        sub = self.root / "duplicate"
        sub.mkdir()

        (sub / "TEST.A.segments.xml").write_text(
            content, encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            load_reference_turns(self.root, "TEST")


class TestSpeakerMapping(unittest.TestCase):

    def mapping(self, reference, prediction):
        return optimal_speaker_mapping(
            reference,
            prediction,
            start_sec=0,
            end_sec=20,
        )

    def test_swapped_labels(self):
        self.assertEqual(
            self.mapping(
                [turn(0, 5, "A"), turn(5, 10, "B")],
                [turn(0, 5, "S2"), turn(5, 10, "S1")]
            ),
            {"S2": "A", "S1": "B"}
        )

    def test_four_speakers(self):
        reference = [
            turn(i * 5, (i + 1) * 5, speaker)
            for i, speaker in enumerate("ABCD")
        ]

        prediction = [
            turn(i * 5, (i + 1) * 5, speaker)
            for i, speaker in enumerate(
                ["S3", "S1", "S4", "S2"]
            )
        ]

        self.assertEqual(
            self.mapping(reference, prediction),
            {"S3": "A", "S1": "B",
             "S4": "C", "S2": "D"}
        )

    def test_no_overlap(self):
        self.assertEqual(
            self.mapping(
                [turn(0, 5, "A")],
                [turn(10, 15, "S1")]
            ),
            {}
        )

    def test_empty_prediction(self):
        self.assertEqual(
            self.mapping([turn(0, 5, "A")], []),
            {}
        )

    def test_empty_reference(self):
        self.assertEqual(
            self.mapping([], [turn(0, 5, "S1")]),
            {}
        )

    def test_extra_speaker(self):
        self.assertEqual(
            self.mapping(
                [turn(0, 5, "A")],
                [turn(0, 5, "S1"), turn(10, 15, "S2")]
            ),
            {"S1": "A"}
        )

    def test_overlap_exclusion(self):
        self.assertEqual(
            self.mapping(
                [turn(0, 10, "A"), turn(0, 5, "B")],
                [turn(0, 5, "S1"), turn(5, 10, "S2")]
            ),
            {"S2": "A"}
        )

    def test_duplicate_reference_coverage(self):
        self.assertEqual(
            self.mapping(
                [
                    turn(0, 5, "A"),
                    turn(2, 5, "A"),
                    turn(5, 11, "B"),
                ],
                [turn(0, 11, "S1")]
            ),
            {"S1": "B"}
        )

    def test_boundary_clipping(self):
        self.assertEqual(
            self.mapping(
                [turn(18, 30, "A"), turn(0, 5, "B")],
                [turn(18, 30, "S1"), turn(0, 5, "S1")]
            ),
            {"S1": "B"}
        )

    def test_global_assignment(self):
        self.assertEqual(
            self.mapping(
                [
                    turn(0, 6, "A"),
                    turn(6, 11, "B"),
                    turn(11, 16, "A"),
                ],
                [turn(0, 11, "S1"), turn(11, 16, "S2")]
            ),
            {"S1": "B", "S2": "A"}
        )

    def test_overlapping_predictions(self):
        with self.assertRaises(ValueError):
            self.mapping(
                [turn(0, 10, "A")],
                [turn(0, 6, "S1"), turn(4, 10, "S2")]
            )


class TestEvaluationMetrics(unittest.TestCase):

    def evaluate(self, reference, prediction):
        return evaluate_speakers(
            reference,
            prediction,
            start_sec=0,
            end_sec=20,
        )

    def check(self, reference, prediction, expected):
        result = self.evaluate(reference, prediction)

        for key, value in expected.items():
            if value is None:
                self.assertIsNone(result[key])
            else:
                self.assertAlmostEqual(
                    result[key], value, places=7
                )

    def test_perfect(self):
        self.check(
            [turn(0, 10, "A"), turn(10, 20, "B")],
            [turn(0, 10, "S2"), turn(10, 20, "S1")],
            {
                "speaker_agreement": 1,
                "speech_precision": 1,
                "speech_recall": 1,
                "correct_speaker_sec": 20,
            }
        )

    def test_missed_speech(self):
        self.check(
            [turn(0, 10, "A")],
            [turn(0, 6, "S1")],
            {
                "missed_speech_sec": 4,
                "speaker_agreement": 0.6,
                "speech_recall": 0.6,
            }
        )

    def test_false_alarm(self):
        self.check(
            [turn(0, 5, "A")],
            [turn(0, 10, "S1")],
            {
                "false_alarm_sec": 5,
                "speech_precision": 0.5,
                "false_alarm_rate": 5 / 15,
            }
        )

    def test_speaker_confusion(self):
        self.check(
            [turn(0, 10, "A"), turn(10, 20, "B")],
            [
                turn(0, 8, "S1"),
                turn(8, 12, "S2"),
                turn(12, 14, "S1"),
                turn(14, 20, "S2"),
            ],
            {
                "correct_speaker_sec": 16,
                "speaker_confusion_sec": 4,
                "speaker_agreement": 0.8,
            }
        )

    def test_excluded_overlap(self):
        self.check(
            [turn(0, 10, "A"), turn(5, 15, "B")],
            [turn(0, 10, "S1"), turn(10, 15, "S2")],
            {
                "excluded_overlap_sec": 5,
                "reference_speech_sec": 10,
                "speaker_agreement": 1,
            }
        )

    def test_empty_prediction(self):
        self.check(
            [turn(0, 10, "A")],
            [],
            {
                "missed_speech_sec": 10,
                "speaker_agreement": 0,
                "speech_precision": None,
            }
        )

    def test_empty_reference(self):
        self.check(
            [],
            [turn(0, 5, "S1")],
            {
                "false_alarm_sec": 5,
                "speaker_agreement": None,
                "speech_precision": 0,
            }
        )

    def test_both_empty(self):
        self.check(
            [], [],
            {
                "true_silence_sec": 20,
                "speaker_agreement": None,
                "speech_precision": None,
                "speech_recall": None,
            }
        )

    def test_duplicate_reference(self):
        self.check(
            [turn(0, 10, "A"), turn(2, 8, "A")],
            [turn(0, 10, "S1")],
            {
                "reference_speech_sec": 10,
                "correct_speaker_sec": 10,
                "excluded_overlap_sec": 0,
            }
        )

    def test_combined_errors(self):
        self.check(
            [turn(0, 10, "A"), turn(10, 15, "B")],
            [
                turn(0, 7, "S1"),
                turn(10, 12, "S1"),
                turn(12, 15, "S2"),
                turn(16, 19, "S2"),
            ],
            {
                "correct_speaker_sec": 10,
                "speaker_confusion_sec": 2,
                "missed_speech_sec": 3,
                "false_alarm_sec": 3,
                "speaker_agreement": 10 / 15,
                "speech_recall": 12 / 15,
                "speech_precision": 12 / 15,
                "conditional_speaker_accuracy": 10 / 12,
            }
        )

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            self.evaluate([turn(5, 2, "A")], [])

    def test_invalid_speaker(self):
        with self.assertRaises(ValueError):
            self.evaluate([turn(0, 5, "")], [])

    def test_invalid_evaluation_bounds(self):
        with self.assertRaises(ValueError):
            evaluate_speakers(
                [], [], start_sec=10, end_sec=5
            )

    def test_nonfinite_timestamp(self):
        with self.assertRaises(ValueError):
            self.evaluate(
                [turn(0, float("inf"), "A")], []
            )

    def test_original_recording_offsets(self):
        result = evaluate_speakers(
            [turn(590, 598, "A")],
            [turn(592, 598, "S1")],
            start_sec=590,
            end_sec=650,
        )

        self.assertAlmostEqual(
            result["correct_speaker_sec"], 6
        )

        self.assertAlmostEqual(
            result["missed_speech_sec"], 2
        )

        self.assertAlmostEqual(
            result["speaker_agreement"], 0.75
        )


if __name__ == "__main__":
    unittest.main()
