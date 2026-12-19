"""Duration-based offline voice activity evaluation."""

import math

from src.vad_reference import (
    union_intervals,
    total_duration,
)


def safe_ratio(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def intersection_duration(first, second):
    """Intersection duration of two sorted interval unions."""

    i = 0
    j = 0
    overlaps = []

    while i < len(first) and j < len(second):

        a, b = first[i]
        c, d = second[j]

        overlap = min(b, d) - max(a, c)

        if overlap > 0:
            overlaps.append(overlap)

        if b <= d:
            i += 1
        else:
            j += 1

    return math.fsum(overlaps)


def evaluate_vad(
    reference_intervals,
    predicted_intervals,
    start_sec,
    end_sec,
):
    """Evaluate binary speech activity over a bounded timeline."""

    reference = union_intervals(
        reference_intervals,
        start_sec,
        end_sec,
    )

    prediction = union_intervals(
        predicted_intervals,
        start_sec,
        end_sec,
    )

    duration = end_sec - start_sec

    reference_speech = total_duration(reference)
    predicted_speech = total_duration(prediction)

    tp = intersection_duration(reference, prediction)

    fp = predicted_speech - tp
    fn = reference_speech - tp
    tn = duration - tp - fp - fn

    values = [tp, fp, fn, tn]

    if any(value < -1e-8 for value in values):
        raise ValueError("Inconsistent duration accounting.")

    tp, fp, fn, tn = [
        max(0.0, value)
        for value in values
    ]

    if not math.isclose(
        tp + fp + fn + tn,
        duration,
        rel_tol=0,
        abs_tol=1e-8,
    ):
        raise ValueError("Evaluation duration mismatch.")

    return {
        "duration_sec": duration,
        "reference_speech_sec": reference_speech,
        "predicted_speech_sec": predicted_speech,
        "tp_sec": tp,
        "fp_sec": fp,
        "fn_sec": fn,
        "tn_sec": tn,

        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),

        "f1": safe_ratio(
            2 * tp,
            2 * tp + fp + fn,
        ),

        "accuracy": safe_ratio(
            tp + tn,
            duration,
        ),

        "miss_rate": safe_ratio(fn, tp + fn),
        "false_alarm_rate": safe_ratio(fp, fp + tn),
    }