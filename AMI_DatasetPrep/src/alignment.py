"""MeetingAI speaker-transcript temporal alignment."""

import math


def overlap_duration(start_a, end_a, start_b, end_b):
    """Return the intersection duration of two time intervals."""

    start_a = float(start_a)
    end_a = float(end_a)
    start_b = float(start_b)
    end_b = float(end_b)

    values = (start_a, end_a, start_b, end_b)

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite timestamps")

    if start_a < 0 or start_b < 0:
        raise ValueError("Negative timestamps")

    if end_a <= start_a or end_b <= start_b:
        raise ValueError("Invalid interval duration")

    return max(
        0.0,
        min(end_a, end_b) - max(start_a, start_b)
    )


def assign_speaker(start_sec, end_sec, turns):
    """Assign the speaker with the greatest total temporal overlap."""

    start_sec = float(start_sec)
    end_sec = float(end_sec)

    overlap_duration(
        start_sec, end_sec,
        start_sec, end_sec
    )

    totals = {}
    previous_end = None

    for turn in turns:
        turn_start = float(turn["start_sec"])
        turn_end = float(turn["end_sec"])
        speaker_id = turn["speaker_id"]

        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError("Invalid speaker ID")

        overlap = overlap_duration(
            start_sec,
            end_sec,
            turn_start,
            turn_end
        )

        if previous_end is not None:
            if turn_start < previous_end - 1e-9:
                raise ValueError(
                    "Speaker turns must be ordered and non-overlapping"
                )

        previous_end = turn_end

        if overlap > 0:
            totals[speaker_id] = (
                totals.get(speaker_id, 0.0) + overlap
            )

    if not totals:
        return "Unknown"

    maximum = max(totals.values())

    winners = [
        speaker
        for speaker, duration in totals.items()
        if math.isclose(
            duration,
            maximum,
            rel_tol=0.0,
            abs_tol=1e-9
        )
    ]

    if len(winners) != 1:
        return "Unknown"

    return winners[0]


def align_segments(
    asr_segments: list[dict],
    turns: list[dict]
) -> list[dict]:
    """Attach speaker labels without modifying original ASR rows."""

    if not isinstance(asr_segments, list):
        raise ValueError("ASR segments must be a list")

    if not isinstance(turns, list):
        raise ValueError("Speaker turns must be a list")

    # Validate speaker turns even when ASR output is empty.
    assign_speaker(0.0, 1.0, turns)

    aligned = []

    required_fields = (
        "chunk_id",
        "start_sec",
        "end_sec",
        "text",
        "language",
        "model_id",
        "processing_time"
    )

    for segment in asr_segments:

        if not isinstance(segment, dict):
            raise ValueError("ASR segment must be a dictionary")

        missing = [
            field for field in required_fields
            if field not in segment
        ]

        if missing:
            raise ValueError(
                f"Missing ASR fields: {missing}"
            )

        start = float(segment["start_sec"])
        end = float(segment["end_sec"])

        overlap_duration(start, end, start, end)

        if not isinstance(segment["text"], str):
            raise ValueError("ASR text must be a string")

        if not segment["text"].strip():
            raise ValueError("Empty ASR text")

        elapsed = float(segment["processing_time"])

        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid processing time")

        row = dict(segment)

        row["speaker_id"] = assign_speaker(
            start,
            end,
            turns
        )

        aligned.append(row)

    aligned.sort(
        key=lambda row: (
            float(row["start_sec"]),
            float(row["end_sec"])
        )
    )

    for previous, current in zip(aligned, aligned[1:]):
        if float(current["start_sec"]) < float(previous["end_sec"]) - 1e-6:
            raise ValueError("Overlapping ASR segments")

    return aligned
