"""Offline AMI speech activity references for VAD development."""

from pathlib import Path
from collections import Counter
import math
import xml.etree.ElementTree as ET


NITE_ID = "{http://nite.sourceforge.net/}id"

TRAIN_SESSIONS = {
    "ES2002", "ES2005", "ES2006", "ES2007",
    "ES2008", "ES2009", "ES2010", "ES2012",
    "ES2013", "ES2015", "ES2016",
}

VALIDATION_SESSIONS = {"ES2003", "ES2011"}

ALLOWED_MEETINGS = {
    session + part
    for session in TRAIN_SESSIONS | VALIDATION_SESSIONS
    for part in "abcd"
}


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def reviewed_annotation_exception(path, node, root):
    """Recognize only the previously reviewed ES2011c defect."""

    if (
        path.name != "ES2011c.C.segments.xml"
        or node.get(NITE_ID) != "ES2011c.sync.496"
        or node.get("transcriber_start") != "78.122"
        or node.get("transcriber_end") != "78.001"
    ):
        return False

    expected_href = (
        "ES2011c.C.words.xml#id(ES2011c.C.words0)"
    )

    links = [
        child.get("href")
        for child in node
        if local_name(child.tag) == "child"
    ]

    if links != [expected_href]:
        return False

    words_file = root / "words" / "ES2011c.C.words.xml"

    for word in ET.parse(words_file).getroot().iter():
        if word.get(NITE_ID) == "ES2011c.C.words0":
            return (
                local_name(word.tag) == "vocalsound"
                and word.get("type") == "other"
                and word.get("starttime") == "78.122"
                and word.get("endtime") == "78.001"
            )

    return False


def load_reference_intervals(
    annotations_dir,
    meeting_id,
    reference_kind,
):
    """Load lexical-word or segment activity for Train/Validation."""

    if meeting_id not in ALLOWED_MEETINGS:
        raise ValueError(
            "Only approved Train/Validation meetings are allowed."
        )

    if reference_kind not in {"word", "segment"}:
        raise ValueError("Unknown reference kind.")

    root = Path(annotations_dir)

    category = (
        "words" if reference_kind == "word"
        else "segments"
    )

    intervals = []
    counts = Counter()
    exclusions = Counter()

    for speaker in "ABCD":

        path = (
            root / category /
            f"{meeting_id}.{speaker}.{category}.xml"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        tree = ET.parse(path).getroot()

        for node in tree.iter():

            tag = local_name(node.tag)

            if reference_kind == "word":

                if tag != "w":
                    continue

                if node.get("punc", "").lower() == "true":
                    continue

                if not (node.text or "").strip():
                    exclusions["blank_word"] += 1
                    continue

                start_key = "starttime"
                end_key = "endtime"

            else:

                if tag != "segment":
                    continue

                start_key = "transcriber_start"
                end_key = "transcriber_end"

                if reviewed_annotation_exception(
                    path, node, root
                ):
                    exclusions[
                        "ES2011c.sync.496"
                    ] += 1
                    continue

            try:
                start = float(node.attrib[start_key])
                end = float(node.attrib[end_key])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(
                    f"Missing or invalid timing in {path.name}: "
                    f"{node.get(NITE_ID)}"
                ) from exc

            if not (
                math.isfinite(start)
                and math.isfinite(end)
                and 0 <= start < end
            ):
                raise ValueError(
                    f"Invalid interval in {path.name}: "
                    f"{node.get(NITE_ID)} "
                    f"{start} -> {end}"
                )

            intervals.append((start, end))
            counts[speaker] += 1

    if not intervals:
        raise ValueError(
            f"No valid reference intervals: {meeting_id}"
        )

    return {
        "intervals": sorted(intervals),
        "speaker_counts": dict(counts),
        "exclusions": dict(exclusions),
    }


def union_intervals(intervals, start_sec, end_sec):
    """Clip valid half-open intervals and merge their union."""

    if not (
        math.isfinite(start_sec)
        and math.isfinite(end_sec)
        and 0 <= start_sec < end_sec
    ):
        raise ValueError("Invalid evaluation bounds.")

    clipped = []

    for start, end in intervals:

        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end
        ):
            raise ValueError("Invalid source interval.")

        start = max(start, start_sec)
        end = min(end, end_sec)

        if start < end:
            clipped.append((start, end))

    merged = []

    for start, end in sorted(clipped):

        if merged and start <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
        else:
            merged.append((start, end))

    return merged


def total_duration(intervals):
    return math.fsum(
        end - start
        for start, end in intervals
    )