from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET


def load_reference_turns(
    annotations_dir,
    recording_id: str,
) -> list[dict]:

    root = Path(annotations_dir)

    if not root.is_dir():
        raise FileNotFoundError(root)

    if not isinstance(recording_id, str):
        raise ValueError("Invalid recording ID.")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", recording_id):
        raise ValueError("Invalid recording ID.")

    files = sorted(
        root.rglob(f"{recording_id}.*.segments.xml")
    )

    if not files:
        raise FileNotFoundError(
            f"No segment annotations for {recording_id}"
        )

    turns = []
    seen_speakers = set()

    for path in files:

        speaker_id = path.name.split(".")[1]

        if speaker_id in seen_speakers:
            raise ValueError(
                f"Duplicate speaker annotation: {speaker_id}"
            )

        seen_speakers.add(speaker_id)

        xml_root = ET.parse(path).getroot()

        for element in xml_root:

            tag = element.tag.split("}")[-1]

            if tag != "segment":
                continue

            start = float(
                element.attrib["transcriber_start"]
            )

            end = float(
                element.attrib["transcriber_end"]
            )

            # Explicitly reviewed AMI annotation exception.
            if (
                path.name == "ES2011c.C.segments.xml"
                and element.get("{http://nite.sourceforge.net/}id")
                    == "ES2011c.sync.496"
                and start == 78.122
                and end == 78.001
            ):
                import warnings
                warnings.warn(
                    "Excluded reviewed invalid AMI annotation: "
                    "ES2011c.sync.496 (78.122 -> 78.001); "
                    "linked non-lexical vocalsound.",
                    RuntimeWarning,
                )
                continue

            if not (
                math.isfinite(start)
                and math.isfinite(end)
                and 0 <= start < end
            ):
                raise ValueError(
                    f"Invalid reference interval in {path.name}"
                )

            turns.append({
                "start_sec": start,
                "end_sec": end,
                "speaker_id": speaker_id,
            })

    if not turns:
        raise ValueError("No valid reference turns.")

    turns.sort(
        key=lambda row: (
            row["start_sec"],
            row["end_sec"],
            row["speaker_id"],
        )
    )

    return turns


def load_word_reference_turns(
    annotations_dir,
    recording_id: str,
) -> list[dict]:

    root = Path(annotations_dir)

    if not root.is_dir():
        raise FileNotFoundError(root)

    if not isinstance(recording_id, str):
        raise ValueError("Invalid recording ID.")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", recording_id):
        raise ValueError("Invalid recording ID.")

    files = sorted(
        root.rglob(f"{recording_id}.*.words.xml")
    )

    if not files:
        raise FileNotFoundError(
            f"No word annotations for {recording_id}"
        )

    turns = []
    seen_speakers = set()

    for path in files:

        speaker_id = path.name.split(".")[1]

        if speaker_id in seen_speakers:
            raise ValueError(
                f"Duplicate speaker annotation: {speaker_id}"
            )

        seen_speakers.add(speaker_id)

        xml_root = ET.parse(path).getroot()

        for element in xml_root:

            tag = element.tag.split("}")[-1]

            if tag != "w":
                continue

            if element.get("punc", "").lower() == "true":
                continue

            if not (element.text or "").strip():
                continue

            start = float(element.attrib["starttime"])
            end = float(element.attrib["endtime"])

            if not (
                math.isfinite(start)
                and math.isfinite(end)
                and 0 <= start < end
            ):
                raise ValueError(
                    f"Invalid word interval in {path.name}: "
                    f"{start}, {end}"
                )

            turns.append({
                "start_sec": start,
                "end_sec": end,
                "speaker_id": speaker_id,
            })

    turns.sort(
        key=lambda row: (
            row["start_sec"],
            row["end_sec"],
            row["speaker_id"],
        )
    )

    return turns


def _validate_turns(turns):

    validated = []

    for row in turns:

        start = float(row["start_sec"])
        end = float(row["end_sec"])
        speaker = row["speaker_id"]

        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end
        ):
            raise ValueError("Invalid speaker interval.")

        if not isinstance(speaker, str) or not speaker.strip():
            raise ValueError("Invalid speaker ID.")

        validated.append((start, end, speaker))

    return validated


def _atomic_intervals(
    reference_turns,
    predicted_turns,
    start_sec,
    end_sec,
):

    from collections import Counter, defaultdict

    start_sec = float(start_sec)
    end_sec = float(end_sec)

    if not (
        math.isfinite(start_sec)
        and math.isfinite(end_sec)
        and 0 <= start_sec < end_sec
    ):
        raise ValueError("Invalid evaluation interval.")

    events = defaultdict(list)

    events[start_sec]
    events[end_sec]

    for source, turns in (
        ("reference", reference_turns),
        ("prediction", predicted_turns),
    ):

        for start, end, speaker in _validate_turns(turns):

            start = max(start, start_sec)
            end = min(end, end_sec)

            if end <= start:
                continue

            events[start].append((source, speaker, 1))
            events[end].append((source, speaker, -1))

    active = {
        "reference": Counter(),
        "prediction": Counter(),
    }

    times = sorted(events)

    for index, left in enumerate(times[:-1]):

        for source, speaker, delta in events[left]:

            active[source][speaker] += delta

            if active[source][speaker] == 0:
                del active[source][speaker]

        right = times[index + 1]

        reference = set(active["reference"])
        prediction = set(active["prediction"])

        if len(prediction) > 1:
            raise ValueError(
                "Overlapping predicted speakers."
            )

        yield right - left, reference, prediction


def optimal_speaker_mapping(
    reference_turns,
    predicted_turns,
    *,
    start_sec,
    end_sec,
) -> dict:

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    intervals = list(_atomic_intervals(
        reference_turns,
        predicted_turns,
        start_sec,
        end_sec,
    ))

    reference_ids = sorted({
        speaker
        for _, refs, _ in intervals
        for speaker in refs
    })

    predicted_ids = sorted({
        speaker
        for _, _, preds in intervals
        for speaker in preds
    })

    if not reference_ids or not predicted_ids:
        return {}

    matrix = np.zeros(
        (len(predicted_ids), len(reference_ids)),
        dtype=np.float64,
    )

    ref_index = {
        speaker: i
        for i, speaker in enumerate(reference_ids)
    }

    pred_index = {
        speaker: i
        for i, speaker in enumerate(predicted_ids)
    }

    for duration, refs, preds in intervals:

        if len(refs) != 1 or len(preds) != 1:
            continue

        ref = next(iter(refs))
        pred = next(iter(preds))

        matrix[
            pred_index[pred],
            ref_index[ref],
        ] += duration

    rows, cols = linear_sum_assignment(-matrix)

    return {
        predicted_ids[i]: reference_ids[j]
        for i, j in zip(rows, cols)
        if matrix[i, j] > 0
    }


def evaluate_speakers(
    reference_turns,
    predicted_turns,
    *,
    start_sec,
    end_sec,
) -> dict:

    reference_turns = list(reference_turns)
    predicted_turns = list(predicted_turns)

    mapping = optimal_speaker_mapping(
        reference_turns,
        predicted_turns,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    totals = {
        "reference_speech_sec": 0.0,
        "predicted_speech_sec": 0.0,
        "correct_speaker_sec": 0.0,
        "speaker_confusion_sec": 0.0,
        "missed_speech_sec": 0.0,
        "false_alarm_sec": 0.0,
        "excluded_overlap_sec": 0.0,
        "reference_silence_sec": 0.0,
        "true_silence_sec": 0.0,
    }

    for duration, refs, preds in _atomic_intervals(
        reference_turns,
        predicted_turns,
        start_sec,
        end_sec,
    ):

        if len(refs) > 1:
            totals["excluded_overlap_sec"] += duration
            continue

        if preds:
            totals["predicted_speech_sec"] += duration

        if not refs:

            totals["reference_silence_sec"] += duration

            if preds:
                totals["false_alarm_sec"] += duration
            else:
                totals["true_silence_sec"] += duration

            continue

        totals["reference_speech_sec"] += duration

        if not preds:
            totals["missed_speech_sec"] += duration
            continue

        ref = next(iter(refs))
        pred = next(iter(preds))

        if mapping.get(pred) == ref:
            totals["correct_speaker_sec"] += duration
        else:
            totals["speaker_confusion_sec"] += duration

    ref_sec = totals["reference_speech_sec"]
    pred_sec = totals["predicted_speech_sec"]
    correct = totals["correct_speaker_sec"]
    confusion = totals["speaker_confusion_sec"]
    missed = totals["missed_speech_sec"]
    false_alarm = totals["false_alarm_sec"]
    silence = totals["reference_silence_sec"]

    detected = correct + confusion

    def ratio(numerator, denominator):
        if denominator <= 0:
            return None
        return numerator / denominator

    assert math.isclose(
        ref_sec,
        correct + confusion + missed,
        abs_tol=1e-7,
    )

    assert math.isclose(
        pred_sec,
        detected + false_alarm,
        abs_tol=1e-7,
    )

    assert math.isclose(
        float(end_sec) - float(start_sec),
        ref_sec + silence + totals["excluded_overlap_sec"],
        abs_tol=1e-7,
    )

    return {
        "speaker_mapping": mapping,
        "evaluation_duration_sec": (
            float(end_sec) - float(start_sec)
        ),
        **totals,
        "speaker_agreement": ratio(correct, ref_sec),
        "conditional_speaker_accuracy": ratio(
            correct, detected
        ),
        "speech_recall": ratio(detected, ref_sec),
        "speech_precision": ratio(detected, pred_sec),
        "missed_speech_rate": ratio(missed, ref_sec),
        "speaker_confusion_rate": ratio(
            confusion, ref_sec
        ),
        "false_alarm_rate": ratio(
            false_alarm, silence
        ),
    }
