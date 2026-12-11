"""T1 per-song rows, pooled corpus results and the paired cluster bootstrap.

Composes the one evaluator in `acr.evaluation.metrics` exactly as the Step 0 `SongScorer` does,
adding `sevenths`, reference changes and a `mir_eval.util.match_events` cross-check of the
boundary hit counts. Reference labels enter only through `Scorer`.
"""

from collections import Counter

import numpy as np

from acr.evaluation.agreement import decisions, quality_support, scoring_slices
from acr.evaluation.metrics import (
    boundary_rates,
    continuous,
    match_boundaries,
    mir_eval_matches,
    reference_timeline,
    score,
    seg,
    segmentation_seconds,
)
from acr.evaluation.quality import quality_rows
from acr.verification.gates import (
    bootstrap_weights,
    paired_intervals,
    percentile_interval,
    unit_totals,
)

METRICS = ("root", "majmin", "triads", "sevenths", "tetrads")
BOUNDARY_KEYS = ("reference", "predicted", "matched", "absolute_error_seconds")


def support(references, train_ids, scored_ids, fraction):
    """Rarity from train seconds and the scored partition's per-quality recording counts."""
    roles = {rid: "train" for rid in train_ids}
    roles.update({rid: "validation" for rid in scored_ids})
    rarity, rows = quality_support({rid: references[rid] for rid in roles}, roles, fraction)
    counts = {row["quality"]: row["recordings"] for row in rows if row["partition"] == "validation"}
    return rarity, counts


def matched_events(reference, prediction, tolerance):
    if not len(reference) or not len(prediction):
        return 0
    return mir_eval_matches(reference, prediction, tolerance)


class Scorer:
    """One evaluator for every arm of one corpus split."""

    def __init__(self, references, support_counts, tolerances):
        self.references = references
        self.support = support_counts
        self.tolerances = tolerances
        self.cache = {}

    def __call__(self, rid, intervals, labels):
        reference = self.references[rid]
        duration = reference["duration"]
        pi, pl = continuous(intervals, labels, duration)
        if rid not in self.cache:
            self.cache[rid] = reference_timeline(reference)
        ri, rl = self.cache[rid]
        measured = score(ri, rl, pi, pl, METRICS)["metrics"]
        row = dict(
            recording=rid,
            duration=duration,
            internal_boundaries=len(pi) - 1,
            reference_internal_boundaries=len(ri) - 1,
        )
        for name in METRICS:
            row[name + "_correct"] = measured[name]["correct_seconds"]
            row[name + "_eligible"] = measured[name]["eligible_seconds"]
        for tolerance in self.tolerances:
            counts = match_boundaries(ri[1:, 0], pi[1:, 0], tolerance)
            for key in BOUNDARY_KEYS:
                row[f"boundary_{tolerance}_{key}"] = counts[key]
            row[f"boundary_{tolerance}_matched_mir_eval"] = matched_events(
                ri[1:, 0], pi[1:, 0], tolerance
            )
        for name, value in segmentation_seconds(ri, pi, duration).items():
            row[name + "_weighted"] = value
        sliced = scoring_slices(decisions(pi, pl, pi, pl, duration), reference)
        return row, {k: sliced[k] for k in ("seconds", "truth", "quality", "F")}


def evaluate(scorer, timelines):
    """Per-song rows and pooled result of one arm; `timelines` maps rid -> (intervals, labels)."""
    rows, slices = [], []
    for rid in sorted(timelines):
        row, sliced = scorer(rid, *timelines[rid])
        rows.append(row)
        slices.append(sliced)
    return rows, pool(rows, slices, scorer)


def pool(rows, slices, scorer):
    total = Counter()
    for row in rows:
        total.update({k: v for k, v in row.items() if k != "recording"})
    seconds = total["duration"]
    result = dict(
        recordings=len(rows),
        seconds=seconds,
        changes_per_song=total["internal_boundaries"] / len(rows),
        reference_changes_per_song=total["reference_internal_boundaries"] / len(rows),
        internal_boundaries=total["internal_boundaries"],
        reference_internal_boundaries=total["reference_internal_boundaries"],
    )
    for name in METRICS:
        eligible = total[name + "_eligible"]
        result[name] = 100 * total[name + "_correct"] / eligible if eligible else None
    for tolerance in scorer.tolerances:
        counts = Counter({k: total[f"boundary_{tolerance}_{k}"] for k in BOUNDARY_KEYS})
        counts["missed"] = counts["reference"] - counts["matched"]
        counts["extra"] = counts["predicted"] - counts["matched"]
        result[f"boundary_{tolerance}"] = boundary_rates(counts)
        result[f"boundary_{tolerance}"]["songs_with_mir_eval_count_mismatch"] = sum(
            row[f"boundary_{tolerance}_matched"] != row[f"boundary_{tolerance}_matched_mir_eval"]
            for row in rows
        )
    result["over"] = 100 * total["over_weighted"] / seconds
    result["under"] = 100 * total["under_weighted"] / seconds
    result["seg"] = seg(result["over"], result["under"])
    combined = {k: np.concatenate([s[k] for s in slices]) for k in slices[0]}
    result["quality_recall"] = {
        row["quality"]: row["complete_recall"]
        for row in quality_rows("", "F", combined, scorer.support)
    }
    return result


def gate_view(pooled, tolerance):
    """Gate quantities in percentage points."""
    return dict(
        tetrads=pooled["tetrads"],
        boundary_f1=100 * pooled[f"boundary_{tolerance}"]["f1"],
        over=pooled["over"],
        under=pooled["under"],
        seg=pooled["seg"],
    )


def bootstrap_keys(tolerance):
    return (
        "tetrads_correct",
        "tetrads_eligible",
        f"boundary_{tolerance}_matched",
        f"boundary_{tolerance}_reference",
        f"boundary_{tolerance}_predicted",
        "over_weighted",
        "under_weighted",
        "duration",
    )


def resampled_view(totals):
    """Pooled gate quantities of resampled unit totals (one row per resample)."""
    over = 100 * totals[:, 5] / totals[:, 7]
    under = 100 * totals[:, 6] / totals[:, 7]
    return dict(
        tetrads=100 * totals[:, 0] / totals[:, 1],
        boundary_f1=100 * 2 * totals[:, 2] / (totals[:, 3] + totals[:, 4]),
        over=over,
        under=under,
        seg=np.minimum(over, under),
    )


def cluster_bootstrap(per_song, units, pairs, spec, tolerance):
    """Paired cluster bootstrap: units are resampled, pooled ratios recomputed per resample.

    per_song: arm -> rows (same recording order for every arm). units: rid -> unit name.
    """
    arms = sorted(per_song)
    order = [row["recording"] for row in per_song[arms[0]]]
    keys = bootstrap_keys(tolerance)
    totals = {}
    names = None
    for arm in arms:
        if [row["recording"] for row in per_song[arm]] != order:
            raise ValueError("Bootstrap requires paired recordings")
        values = [[row[k] for k in keys] for row in per_song[arm]]
        names, totals[arm] = unit_totals(values, [units[rid] for rid in order])
    weights = bootstrap_weights(len(names), spec["resamples"], spec["seed"])
    views = {arm: resampled_view(weights @ totals[arm]) for arm in arms}
    return dict(
        units=len(names),
        recordings=len(order),
        per_arm={
            arm: {k: percentile_interval(v, spec["interval"]) for k, v in views[arm].items()}
            for arm in arms
        },
        paired=paired_intervals(views, pairs, spec["interval"]),
    )


def per_song_tetrads(rows):
    """rid -> per-song Tetrads (points), None when a song has no eligible seconds."""
    return {
        row["recording"]: (
            100 * row["tetrads_correct"] / row["tetrads_eligible"]
            if row["tetrads_eligible"]
            else None
        )
        for row in rows
    }
