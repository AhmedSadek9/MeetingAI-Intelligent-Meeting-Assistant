import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_ami import (  # noqa: E402
    SpeechSegment, chunk_words, overlap_ids, parse_segments, parse_words, split_for,
    Word, TRAIN_SESSIONS, VALIDATION_SESSIONS, TEST_SESSIONS,
)


class PrepareAmiTests(unittest.TestCase):
    def test_fixed_meeting_split_counts(self):
        self.assertEqual((len(TRAIN_SESSIONS), len(VALIDATION_SESSIONS), len(TEST_SESSIONS)), (11, 2, 2))
        self.assertEqual(split_for("ES2002"), "train")
        self.assertEqual(split_for("ES2003"), "validation")
        self.assertEqual(split_for("ES2004"), "test")

    def test_word_and_segment_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            words = Path(tmp) / "words.xml"
            words.write_text('<root><w starttime="1.0" endtime="1.2">Hello</w><w starttime="1.3" endtime="1.5">world.</w></root>')
            segs = Path(tmp) / "segments.xml"
            segs.write_text('<root><segment transcriber_start="0.9" transcriber_end="1.6"/></root>')
            self.assertEqual([w.text for w in parse_words(words)], ["Hello", "world."])
            parsed = parse_segments(segs, "ES2002a", "A")
            self.assertEqual((parsed[0].start, parsed[0].end), (0.9, 1.6))

    def test_cross_speaker_overlap_excludes_both(self):
        segments = [
            SpeechSegment("ES2002a", "A", 0.0, 2.0),
            SpeechSegment("ES2002a", "B", 1.0, 3.0),
            SpeechSegment("ES2002a", "A", 3.0, 4.0),
        ]
        self.assertEqual(overlap_ids(segments), {0, 1})

    def test_word_chunks_respect_max_duration(self):
        words = [Word(0, 2, "a"), Word(2.1, 4, "b"), Word(4.1, 7, "c")]
        groups = chunk_words(words, 5)
        self.assertEqual([" ".join(w.text for w in group) for group in groups], ["a b", "c"])
        self.assertTrue(all(g[-1].end - g[0].start <= 5 for g in groups))


if __name__ == "__main__":
    unittest.main()
