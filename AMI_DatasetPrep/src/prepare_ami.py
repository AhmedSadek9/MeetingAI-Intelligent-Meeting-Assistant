#!/usr/bin/env python3
"""Prepare leakage-safe, word-aligned clips from AMI manual annotations v1.6.2; overlapping words are excluded, not whole turns.

Expected input layout:
  data/raw/audio/ES2002a.Mix-Headset.wav ...
  data/raw/annotations/{words,segments,corpusResources}/...

Audio downloads are intentionally manual: the AMI signals are large. See README.md.
"""
from __future__ import annotations
import argparse
from bisect import bisect_right
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

TRAIN_SESSIONS = {"ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009", "ES2010", "ES2012", "ES2013", "ES2015", "ES2016"}
VALIDATION_SESSIONS = {"ES2003", "ES2011"}
TEST_SESSIONS = {"ES2004", "ES2014"}
ALL_SESSIONS = TRAIN_SESSIONS | VALIDATION_SESSIONS | TEST_SESSIONS
AUDIO_RE = re.compile(r"^(ES\d{4}[a-d])\.Mix-Headset\.wav$", re.I)
MANIFEST_FIELDS = ["clip_id", "meeting_id", "split", "speaker_ref", "start_sec", "end_sec", "duration_sec", "text", "source_wav", "clip_path", "sample_rate"]

@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    nite_id: str | None = None


@dataclass(frozen=True)
class WordReference:
    filename: str
    first_id: str
    last_id: str

@dataclass(frozen=True)
class SpeechSegment:
    meeting: str
    speaker: str
    start: float
    end: float
    word_refs: tuple[WordReference, ...] = ()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_words(path: Path) -> list[Word]:
    """Read NXT word elements, using their own acoustic timestamps."""
    root = ET.parse(path).getroot()
    out = []
    for el in root.iter():
        if _local(el.tag) != "w":
            continue
        try:
            start, end = float(el.attrib["starttime"]), float(el.attrib["endtime"])
        except (KeyError, ValueError):
            continue
        text = " ".join("".join(el.itertext()).split())
        if text and 0 <= start < end:
            nite_id = el.attrib.get("{http://nite.sourceforge.net/}id") or el.attrib.get("nite:id")
            out.append(Word(start, end, text, nite_id))
    return sorted(out, key=lambda w: (w.start, w.end))


def _word_id_number(nite_id: str) -> int:
    match = re.search(r"words(\d+)$", nite_id)
    if not match:
        raise ValueError(f"Invalid AMI word ID: {nite_id}")
    return int(match.group(1))


def resolve_word_references(
    references: tuple[WordReference, ...], words_by_file: dict[str, list[Word]]
) -> list[tuple[int, Word]]:
    """Resolve NITE child href ranges to the referenced words in their XML file."""
    selected: dict[tuple[str, str], tuple[int, Word]] = {}
    for reference in references:
        words = words_by_file.get(reference.filename)
        if words is None:
            raise ValueError(f"Referenced AMI words file is missing: {reference.filename}")
        first = _word_id_number(reference.first_id)
        last = _word_id_number(reference.last_id)
        if last < first:
            raise ValueError(f"Reversed AMI word reference: {reference.first_id}..{reference.last_id}")
        for word_index, word in enumerate(words):
            if not word.nite_id:
                continue
            word_number = _word_id_number(word.nite_id)
            if first <= word_number <= last:
                selected[(reference.filename, word.nite_id)] = (word_index, word)
    return sorted(selected.values(), key=lambda item: (item[1].start, item[1].end))


def parse_segments(path: Path, meeting: str, speaker: str) -> list[SpeechSegment]:
    """Read manual speaker-segment intervals (transcriber_start/end)."""
    root = ET.parse(path).getroot()
    out = []
    for el in root.iter():
        if _local(el.tag) != "segment":
            continue
        try:
            start_value = el.attrib.get("transcriber_start", el.attrib.get("starttime"))
            end_value = el.attrib.get("transcriber_end", el.attrib.get("endtime"))
            if start_value is None or end_value is None:
                continue
            start, end = float(start_value), float(end_value)
        except (KeyError, ValueError):
            continue
        if 0 <= start < end:
            word_refs = []
            for child in el:
                if _local(child.tag) != "child":
                    continue
                href = child.attrib.get("href")
                if not href or "#" not in href:
                    continue
                filename, fragment = href.split("#", 1)
                ids = re.findall(r"id\(([^)]+)\)", fragment)
                if ids:
                    word_refs.append(WordReference(Path(filename).name, ids[0], ids[-1]))
            out.append(SpeechSegment(meeting, speaker, start, end, tuple(word_refs)))
    return sorted(out, key=lambda s: (s.start, s.end))


def split_for(session: str) -> str:
    if session in TRAIN_SESSIONS: return "train"
    if session in VALIDATION_SESSIONS: return "validation"
    if session in TEST_SESSIONS: return "test"
    raise ValueError(f"Session not in the fixed split: {session}")


def overlap_ids(segments: list[SpeechSegment]) -> set[int]:
    """Mark every interval participating in any cross-speaker temporal overlap."""
    ordered = sorted(enumerate(segments), key=lambda p: p[1].start)
    active: list[tuple[int, SpeechSegment]] = []
    bad: set[int] = set()
    for idx, seg in ordered:
        active = [(j, old) for j, old in active if old.end > seg.start]
        for j, old in active:
            if old.speaker != seg.speaker and min(old.end, seg.end) - max(old.start, seg.start) > 1e-4:
                bad.add(idx); bad.add(j)
        active.append((idx, seg))
    return bad


def chunk_words(words: list[Word], max_seconds: float) -> list[list[Word]]:
    """Greedily group chronologically adjacent words into <= max_seconds clips."""
    groups: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if word.end - word.start > max_seconds:
            if current: groups.append(current); current = []
            continue
        if current and word.end - current[0].start > max_seconds:
            groups.append(current); current = []
        current.append(word)
    if current: groups.append(current)
    return groups


def _find_audio(audio_dir: Path, meeting: str) -> Path | None:
    exact = audio_dir / f"{meeting}.Mix-Headset.wav"
    if exact.exists(): return exact
    for p in audio_dir.glob("*.wav"):
        if p.name.lower() == exact.name.lower(): return p
    return None


def discover_meetings(audio_dir: Path) -> dict[str, Path]:
    found = {}
    for p in audio_dir.iterdir() if audio_dir.exists() else []:
        m = AUDIO_RE.match(p.name)
        if m:
            raw_id = m.group(1)
            meeting_id = raw_id[:6].upper() + raw_id[6:].lower()
            found[meeting_id] = p
    return found


def _annotation_files(folder: Path, meeting: str) -> Iterable[Path]:
    # One file per meeting-part and local participant, e.g. ES2002a.A.words.xml.
    return sorted(folder.glob(f"{meeting}.*.xml"))


def _relative_meeting_id(filename_meeting: str) -> tuple[str, str]:
    return filename_meeting[:6].upper(), filename_meeting.upper()


def prepare(raw_dir: Path, output_dir: Path, max_seconds: float = 30.0) -> dict:
    audio_dir = raw_dir / "audio"
    annotations = raw_dir / "annotations"
    words_dir, segments_dir = annotations / "words", annotations / "segments"
    for p in (audio_dir, words_dir, segments_dir):
        if not p.is_dir(): raise FileNotFoundError(f"Required input folder missing: {p}")
    if max_seconds <= 0: raise ValueError("max_seconds must be positive")

    available = discover_meetings(audio_dir)
    expected_meetings = {f"{s}{part}" for s in ALL_SESSIONS for part in "abcd"}
    missing_audio = sorted(expected_meetings - set(available))
    unexpected_audio = sorted(set(available) - expected_meetings)
    output_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = output_dir / "clips"
    counters = Counter()
    manifests = defaultdict(list)
    errors: list[str] = []

    # Defer audio dependency until actual extraction is requested.
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError("Audio extraction requires soundfile. Install with: pip install -r requirements.txt") from e

    for meeting, wav_path in sorted(available.items()):
        session, meeting_id = _relative_meeting_id(meeting)
        if session not in ALL_SESSIONS:
            continue
        split = split_for(session)
        all_segments: list[SpeechSegment] = []
        words_by_speaker: dict[str, list[Word]] = {}
        words_by_file: dict[str, list[Word]] = {}
        for seg_file in _annotation_files(segments_dir, meeting):
            bits = seg_file.name.split(".")
            if len(bits) < 3: continue
            speaker = bits[1]
            try:
                all_segments.extend(parse_segments(seg_file, meeting_id, speaker))
            except (ET.ParseError, OSError) as e:
                errors.append(f"{seg_file}: {e}")
        for word_file in _annotation_files(words_dir, meeting):
            bits = word_file.name.split(".")
            if len(bits) < 3: continue
            speaker = bits[1]
            try:
                parsed_words = parse_words(word_file)
                words_by_speaker[speaker] = parsed_words
                words_by_file[word_file.name] = parsed_words
            except (ET.ParseError, OSError) as e:
                errors.append(f"{word_file}: {e}")
        counters["segments_total"] += len(all_segments)
        word_items = [(speaker, word_index, word)
                      for speaker, words in words_by_speaker.items()
                      for word_index, word in enumerate(words)]
        word_intervals = [SpeechSegment(meeting_id, speaker, word.start, word.end)
                          for speaker, _, word in word_items]
        bad_word_indices = overlap_ids(word_intervals)
        bad_word_keys = {(word_items[i][0], word_items[i][1]) for i in bad_word_indices}
        counters["words_total"] += len(word_items)
        counters["overlapping_words_excluded"] += len(bad_word_keys)
        other_words = defaultdict(list)
        for speaker, _, word in word_items:
            other_words[speaker].append(word.start)
        for starts in other_words.values():
            starts.sort()
        other_starts_by_speaker = {
            speaker: sorted(start for other_speaker, starts in other_words.items()
                            if other_speaker != speaker for start in starts)
            for speaker in other_words
        }
        try:
            audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
        except Exception as e:
            errors.append(f"{wav_path}: audio read failed: {e}")
            continue
        duration = len(audio) / sample_rate
        for idx, seg in enumerate(all_segments):
            counters["segments_seen"] += 1
            if seg.start < 0 or seg.end > duration + 1e-3 or seg.end <= seg.start:
                counters["invalid_segments"] += 1; continue
            if not seg.word_refs:
                errors.append(f"No NITE word references in segment: {seg.meeting}/{seg.speaker} {seg.start:.3f}-{seg.end:.3f}")
                continue
            try:
                indexed_words = resolve_word_references(seg.word_refs, words_by_file)
            except ValueError as e:
                errors.append(f"{seg.meeting}/{seg.speaker}: {e}")
                continue
            indexed_words = [(word_index, word) for word_index, word in indexed_words
                             if word.start >= 0 and word.end <= duration]
            # Avoid duplicate/crossing reference words; preserve order and valid times.
            cleaned: list[tuple[int, Word]] = []
            for word_index, w in indexed_words:
                if (seg.speaker, word_index) in bad_word_keys:
                    continue
                if cleaned and w.start < cleaned[-1][1].end - 1e-4: continue
                cleaned.append((word_index, w))
            safe_runs: list[list[Word]] = []
            current: list[Word] = []
            other_starts = other_starts_by_speaker.get(seg.speaker, [])
            for _, word in cleaned:
                # Do not make a single clip span another speaker's word, even if
                # the two word timestamps do not overlap (e.g. a brief interjection).
                pos = bisect_right(other_starts, current[-1].end + 1e-4) if current else 0
                intervening = bool(current) and pos < len(other_starts) and other_starts[pos] < word.start - 1e-4
                if intervening:
                    safe_runs.append(current); current = []
                current.append(word)
            if current: safe_runs.append(current)
            for run in safe_runs:
                for group in chunk_words(run, max_seconds):
                    start, end = group[0].start, group[-1].end
                    text = " ".join(w.text for w in group).strip()
                    if not text or not (0 <= start < end <= duration) or end - start > max_seconds + 1e-6:
                        counters["invalid_clips"] += 1; continue
                    clip_id = f"{seg.meeting}_{seg.speaker}_{start:.3f}_{end:.3f}".replace(".", "p")
                    relative_clip = Path("clips") / split / f"{clip_id}.wav"
                    destination = output_dir / relative_clip
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    first = max(0, int(start * sample_rate))
                    last = min(len(audio), int(end * sample_rate))
                    if last <= first:
                        counters["invalid_clips"] += 1; continue
                    sf.write(str(destination), audio[first:last], sample_rate, subtype="PCM_16")
                    manifests[split].append({
                        "clip_id": clip_id, "meeting_id": seg.meeting, "split": split,
                        "speaker_ref": seg.speaker, "start_sec": f"{start:.4f}", "end_sec": f"{end:.4f}",
                        "duration_sec": f"{end-start:.4f}", "text": text,
                        "source_wav": str(wav_path.relative_to(raw_dir)), "clip_path": str(relative_clip),
                        "sample_rate": sample_rate,
                    })
                    counters[f"{split}_clips"] += 1

    for split in ("train", "validation", "test"):
        path = output_dir / f"{split}_manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader(); writer.writerows(manifests[split])

    split_ids = {"train": sorted(TRAIN_SESSIONS), "validation": sorted(VALIDATION_SESSIONS), "test": sorted(TEST_SESSIONS)}
    (output_dir / "split_ids.json").write_text(json.dumps(split_ids, indent=2) + "\n", encoding="utf-8")
    report = {
        "dataset": "AMI Meeting Corpus, Edinburgh scenario Mix-Headset",
        "annotation_version": "manual v1.6.2",
        "max_clip_seconds": max_seconds,
        "split_sessions": split_ids,
        "expected_recordings": len(expected_meetings),
        "found_recordings": len(set(available) & expected_meetings),
        "missing_audio_meetings": missing_audio,
        "unexpected_ami_audio_meetings": unexpected_audio,
        "clip_counts": {s: len(manifests[s]) for s in ("train", "validation", "test")},
        "checks": dict(counters),
        "errors": errors,
        "test_isolation": "Test split is emitted for evaluation only; this tool performs no training or tuning.",
        "notes": ["Audio clips retain the source sample rate and meeting-relative timestamps.", "Only words whose time intervals overlap another speaker are excluded; clips are split across intervening other-speaker words.", "This preparation script does not resample audio; downstream runtime preprocessing should convert to mono/16 kHz."]
    }
    (output_dir / "integrity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory containing audio/ and annotations/")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-seconds", type=float, default=30.0)
    args = parser.parse_args()
    try:
        report = prepare(args.raw_dir, args.output_dir, args.max_seconds)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr); return 2
    print(json.dumps({k: report[k] for k in ("found_recordings", "missing_audio_meetings", "clip_counts", "checks", "errors")}, indent=2))
    return 0 if not report["errors"] and not report["missing_audio_meetings"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
