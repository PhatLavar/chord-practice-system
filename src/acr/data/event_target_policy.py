"""Target policy for the planned matched event-teacher comparison."""

import mir_eval

from acr.data.guitarset.event_crops import canonical_intervals
from acr.data.guitarset.labels import map_symbol
from acr.data.teacher_recipes import tokens_for_crop
from acr.vocabulary import QUALITIES


def exact_then_base(symbol):
    """Keep exact supported labels; back off from unknown to supported base quality."""
    strict = map_symbol(symbol)["complete"]
    if strict >= 0 or symbol == "X":
        return strict
    root, _, _ = mir_eval.chord.encode(symbol)
    _, quality, _, _ = mir_eval.chord.split(symbol, reduce_extended_chords=True)
    if quality not in QUALITIES:
        return -100
    if not 0 <= root < 12:
        raise ValueError("Invalid chord root")
    return 1 + int(root) * len(QUALITIES) + QUALITIES.index(quality)


def paired_intervals(events, duration):
    """Return strict and candidate timelines with identical annotation geometry."""
    strict, corrections = canonical_intervals(events, duration)
    candidate = [dict(interval) for interval in strict]
    annotations = iter(events)
    for interval in candidate:
        if interval["quality"] != "gap":
            interval["label"] = exact_then_base(next(annotations)["value"])
    if next(annotations, None) is not None:
        raise ValueError("Annotation and timeline do not match")
    return strict, candidate, corrections


def paired_rows(rows, references):
    """Apply both policies to original crops and retain the common train/CE roster.

    All validation rows remain available for recognition; ineligible CE targets
    are masked identically in both policies.
    """
    intervals = {
        rid: paired_intervals(ref["events"], ref["duration"])[:2] for rid, ref in references.items()
    }
    result = {"strict": {"train": [], "validation": []}, "backoff": {"train": [], "validation": []}}
    for row in rows:
        if row["view"] != "control":
            continue
        strict, candidate = intervals[row["recording"]]
        a = tokens_for_crop(strict, row["start"], row["duration"])
        b = tokens_for_crop(candidate, row["start"], row["duration"])
        if a != row["tokens"]:
            raise ValueError("Stored strict target does not match original reference")
        common = a is not None and b is not None
        part = row["partition"]
        if part == "train" and not common:
            continue
        if part not in ("train", "validation"):
            raise ValueError("Unexpected data partition")
        for policy, tokens in (("strict", a), ("backoff", b)):
            result[policy][part].append(dict(row, tokens=tokens if common else None))
    return result
