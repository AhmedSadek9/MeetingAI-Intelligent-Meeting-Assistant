import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_ami import (  # noqa: E402
    SpeechSegment, chunk_words, overlap_ids, parse_segments, parse_words, split_for,
    resolve_word_references, Word, WordReference, TRAIN_SESSIONS, VALIDATION_SESSIONS, TEST_SESSIONS,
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

    def test_nite_child_word_references_are_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            words = [
                Word(1.0, 1.2, "Hello", "ES2002a.A.words0"),
                Word(1.2, 1.2, ",", "ES2002a.A.words1"),
                Word(1.3, 1.5, "world", "ES2002a.A.words2"),
                Word(1.6, 1.8, "outside", "ES2002a.A.words3"),
            ]
            refs = (WordReference("ES2002a.A.words.xml", "ES2002a.A.words0", "ES2002a.A.words2"),)
            resolved = resolve_word_references(refs, {"ES2002a.A.words.xml": words})
            self.assertEqual([word.text for _, word in resolved], ["Hello", ",", "world"])

            segs = Path(tmp) / "segments.xml"
            segs.write_text(
                '<root xmlns:nite="http://nite.sourceforge.net/">'
                '<segment transcriber_start="0.9" transcriber_end="1.6">'
                '<nite:child href="ES2002a.A.words.xml#id(ES2002a.A.words0)..id(ES2002a.A.words2)"/>'
                '</segment></root>',
                encoding="utf-8",
            )
            parsed = parse_segments(segs, "ES2002a", "A")
            self.assertEqual(parsed[0].word_refs, refs)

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
