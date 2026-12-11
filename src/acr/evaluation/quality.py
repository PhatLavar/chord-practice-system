"""Per-quality recall and precision of frame-aligned component decisions (seconds-weighted)."""

import numpy as np

from acr.evaluation.metrics import ratio
from acr.vocabulary import QUALITIES


def quality_rows(arm, family, sliced, support):
    """Exact component-label precision and quality-type precision are distinct.

    `sliced` comes from `acr.evaluation.agreement.scoring_slices`; `support` maps each quality
    (plus N, X and OOV) to its reference recording count.
    """
    prediction = sliced[family]
    truth, seconds = sliced["truth"], sliced["seconds"]
    valid = truth[:, 4] >= 0
    exact = valid & (prediction[:, 4] == truth[:, 4])
    predicted_quality = np.asarray(
        ["X" if c < 0 else ("N" if c == 0 else QUALITIES[(c - 1) % 14]) for c in prediction[:, 4]]
    )
    rows = []
    for quality in [*QUALITIES, "N", "X", "OOV"]:
        reference_mask = sliced["quality"] == quality
        predicted_mask = predicted_quality == quality
        scored_prediction = predicted_mask & valid
        reference_seconds = float(seconds[reference_mask & valid].sum())
        correct_seconds = float(seconds[reference_mask & exact].sum())
        predicted_seconds = float(seconds[predicted_mask].sum())
        scored_seconds = float(seconds[scored_prediction].sum())
        type_correct = float(seconds[scored_prediction & reference_mask].sum())
        rows.append(
            dict(
                arm=arm,
                teacher=family,
                quality=quality,
                reference_seconds=float(seconds[reference_mask].sum()),
                eligible_complete_seconds=reference_seconds,
                correct_complete_seconds=correct_seconds,
                complete_recall=ratio(correct_seconds, reference_seconds),
                predicted_seconds=predicted_seconds,
                scored_prediction_seconds=scored_seconds,
                unscorable_prediction_seconds=predicted_seconds - scored_seconds,
                complete_precision=ratio(correct_seconds, scored_seconds),
                quality_type_precision=ratio(type_correct, scored_seconds),
                reference_recordings=support[quality],
            )
        )
    return rows
