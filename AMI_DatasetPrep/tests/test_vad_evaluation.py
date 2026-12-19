import unittest

from src.vad_evaluation import evaluate_vad
from src.vad_reference import (
    union_intervals,
    load_reference_intervals,
)


class VADEvaluationTests(unittest.TestCase):

    def test_known_example(self):

        result = evaluate_vad(
            [(0, 4), (8, 10)],
            [(2, 6), (8, 9)],
            0, 10,
        )

        self.assertEqual(result["tp_sec"], 3)
        self.assertEqual(result["fp_sec"], 2)
        self.assertEqual(result["fn_sec"], 3)
        self.assertEqual(result["tn_sec"], 2)

        self.assertAlmostEqual(result["precision"], 0.6)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 6 / 11)
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["miss_rate"], 0.5)
        self.assertAlmostEqual(result["false_alarm_rate"], 0.5)

    def test_perfect_prediction(self):

        result = evaluate_vad(
            [(2, 8)], [(2, 8)], 0, 10
        )

        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["f1"], 1)
        self.assertEqual(result["accuracy"], 1)

    def test_no_overlap(self):

        result = evaluate_vad(
            [(0, 3)], [(5, 8)], 0, 10
        )

        self.assertEqual(result["tp_sec"], 0)
        self.assertEqual(result["fp_sec"], 3)
        self.assertEqual(result["fn_sec"], 3)
        self.assertEqual(result["tn_sec"], 4)
        self.assertEqual(result["f1"], 0)

    def test_all_speech_missed(self):

        result = evaluate_vad(
            [(2, 8)], [], 0, 10
        )

        self.assertEqual(result["fn_sec"], 6)
        self.assertEqual(result["recall"], 0)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["f1"], 0)

    def test_false_alarm_only(self):

        result = evaluate_vad(
            [], [(2, 8)], 0, 10
        )

        self.assertEqual(result["fp_sec"], 6)
        self.assertEqual(result["precision"], 0)
        self.assertIsNone(result["recall"])
        self.assertEqual(result["f1"], 0)

    def test_complete_silence(self):

        result = evaluate_vad([], [], 0, 10)

        self.assertEqual(result["tn_sec"], 10)
        self.assertEqual(result["accuracy"], 1)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])

    def test_overlap_not_double_counted(self):

        result = evaluate_vad(
            [(0, 4), (3, 7)],
            [(0, 7)],
            0, 10,
        )

        self.assertEqual(
            result["reference_speech_sec"], 7
        )

        self.assertEqual(result["tp_sec"], 7)
        self.assertEqual(result["f1"], 1)

    def test_overlapping_predictions(self):

        result = evaluate_vad(
            [(1, 8)],
            [(1, 5), (3, 8)],
            0, 10,
        )

        self.assertEqual(
            result["predicted_speech_sec"], 7
        )

        self.assertEqual(result["f1"], 1)

    def test_evaluation_window_clipping(self):

        result = evaluate_vad(
            [(0, 7), (9, 15)],
            [(3, 12)],
            5, 10,
        )

        self.assertEqual(result["tp_sec"], 3)
        self.assertEqual(result["fp_sec"], 2)
        self.assertEqual(result["fn_sec"], 0)
        self.assertEqual(result["tn_sec"], 0)

    def test_adjacent_intervals(self):

        merged = union_intervals(
            [(0, 2), (2, 4), (4, 6)],
            0, 10,
        )

        self.assertEqual(merged, [(0, 6)])

    def test_invalid_bounds(self):

        for start, end in [
            (5, 5),
            (10, 5),
            (-1, 10),
            (0, float("inf")),
        ]:
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    evaluate_vad([], [], start, end)

    def test_invalid_intervals(self):

        for interval in [
            (4, 2),
            (-1, 3),
            (2, 2),
            (0, float("nan")),
        ]:
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    evaluate_vad(
                        [interval], [], 0, 10
                    )

    def test_test_split_isolation(self):

        for meeting in ["ES2004a", "ES2014d"]:

            with self.subTest(meeting=meeting):
                with self.assertRaises(ValueError):
                    load_reference_intervals(
                        "unused",
                        meeting,
                        "word",
                    )


if __name__ == "__main__":
    unittest.main()