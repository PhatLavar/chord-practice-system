"""B21 observed-grid supervision; mapped N/X are distinct from unobserved padding."""

import numpy as np

from acr.data.guitarset.cqt import frame_labels
from acr.models.segmental import label_spans


def observed_count(row):
    observed = row.get("observed_duration", row["duration"])
    if not np.isfinite(observed) or not 0 <= observed <= row["duration"] or row["duration"] > 25.6:
        raise ValueError("Invalid observed crop domain")
    return int((np.arange(257) / 10 < observed - 1e-9).sum())


def targets(features, row):
    corpus, number = row["feature"]
    original = features.rows[corpus][number]
    if original["recording"] != row["recording"] or original["start"] != row["start"]:
        raise ValueError("Target address differs from feature crop")
    length = observed_count(row)
    if not length:
        raise ValueError("Supervision requires observed feature frames")
    reference = features.references[corpus][row["recording"]]
    values = frame_labels(row["start"] + np.arange(length) / 10, reference["events"])
    values[values < 0] = 169
    spans = label_spans(values)
    boundary = np.zeros(length, dtype=np.float32)
    boundary[0] = -1  # Crop-start and padding are never negative boundary examples.
    for a, _ in spans[1:]:
        boundary[a] = 1
    return dict(labels=values, boundary=boundary, spans=spans)


def positive_weight(train, labels, proportions):
    positive = negative = 0.0
    for corpus, rows in train.items():
        if any(row["partition"] != "train" for row in rows):
            raise ValueError("Boundary weighting must use training records only")
        weight = proportions[corpus] / sum(proportions.values()) / len(rows)
        for row in rows:
            boundary = labels[row["feature"]]["boundary"]
            positive += weight * int((boundary == 1).sum())
            negative += weight * int((boundary == 0).sum())
    if positive <= 0 or negative <= 0:
        raise ValueError("Need positive and negative train boundary examples")
    return dict(
        positive_weight=negative / positive,
        expected_positive_per_crop=positive,
        expected_negative_per_crop=negative,
    )
