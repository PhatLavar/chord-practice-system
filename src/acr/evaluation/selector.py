"""Prediction-only agreement/quota masks and duration-based selector qualification."""

from collections import defaultdict
import hashlib
import math

import numpy as np

from acr.evaluation.agreement import FIELDS, HEADS, components, continuous, rates, scoring_slices
from acr.evaluation.guitarset import timeline
from acr.vocabulary import QUALITIES

COMPONENTS = ("root", "triad")


def merge_selected(intervals):
    """Union selected half-open intervals; empty acceptance remains empty."""
    result = []
    for a, b in sorted(intervals, key=lambda row: (row[0], row[1])):
        if not np.isfinite([a, b]).all() or a < 0 or b <= a:
            raise ValueError("Expected finite positive selected intervals")
        if result and a < result[-1][1] - 1e-9:
            raise ValueError("Selected intervals overlap")
        if result and abs(a - result[-1][1]) <= 1e-10:
            result[-1][1] = b
        else:
            result.append([float(a), float(b)])
    return np.asarray(result, dtype=float).reshape(-1, 2)


def agreement_mask(decision, component):
    j = HEADS.index(component)
    return merge_selected(decision["intervals"][decision["masks"]["component_agreement"][:, j]])


def duration_by_label(intervals, labels, selected):
    """Operational quotas never consult reference symbols or eligibility."""
    quota = defaultdict(float)
    cursor = 0
    for a, b in selected:
        while cursor < len(intervals) and intervals[cursor, 1] <= a:
            cursor += 1
        i = cursor
        while i < len(intervals) and intervals[i, 0] < b:
            lo, hi = max(a, intervals[i, 0]), min(b, intervals[i, 1])
            if hi > lo:
                quota[labels[i]] += float(hi - lo)
            i += 1
    return dict(quota)


def matched_mask(f_intervals, f_labels, component, quota, seed, recording, block_seconds=1.0):
    """Randomize time using only F and real E's per-symbol aggregate quotas."""
    if component not in COMPONENTS or block_seconds != 1.0:
        raise ValueError("Expected fixed Root/Triad one-second-block protocol")
    j = HEADS.index(component)
    values, _ = components(f_labels, prediction=True)
    blocks = defaultdict(list)
    for (a, b), label, value in zip(f_intervals, f_labels, values[:, j], strict=True):
        if value < 0:
            continue
        inside = np.arange(math.floor(a) + 1, math.ceil(b), dtype=float)
        edges = np.r_[a, inside[(inside > a) & (inside < b)], b]
        blocks[label].extend(zip(edges[:-1], edges[1:]))
    selected = []
    for label, wanted in sorted(quota.items()):
        available = blocks.get(label, [])
        total = sum(b - a for a, b in available)
        if not math.isfinite(wanted) or wanted < 0 or wanted > total + 1e-8:
            raise ValueError("Unattainable prediction-only stratum quota")
        digest = hashlib.sha256(f"{seed}:{recording}:{component}:{label}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8], "little")))
        remaining = min(wanted, total)
        for index in rng.permutation(len(available)):
            # Sub-ulp residuals cannot form a positive interval at a late timestamp.
            # This is well below the fixed 1e-8-second quota verification tolerance.
            if remaining <= 1e-10:
                break
            a, b = available[index]
            length = min(b - a, remaining)
            if length > 0:
                selected.append([a, a + length])
                remaining -= length
        if remaining > 1e-8:
            raise ValueError("Mask failed to meet its operational quota")
    selected = merge_selected(selected)
    actual = duration_by_label(f_intervals, f_labels, selected)
    if any(abs(actual.get(label, 0) - wanted) > 1e-8 for label, wanted in quota.items()):
        raise ValueError("Per-symbol duration matching failed")
    if any(label not in quota for label in actual):
        raise ValueError("Unexpected accepted stratum")
    return selected


class DurationScorer:
    """Integrate masks against truth only after their construction, in all quality scopes."""

    def __init__(self, decision, reference, component, rarity):
        sliced = scoring_slices(decision, reference)
        j = HEADS.index(component)
        truth, prediction = sliced["truth"][:, j], sliced["F"][:, j]
        eligible, absent = truth >= 0, sliced["quality"] == "N"
        seconds = sliced["seconds"]
        # Keep the scoring partition's original edges rather than cumulative float sums.
        raw, names = timeline(
            reference["events"],
            reference["duration"],
            [e["value"] for e in reference["events"]],
            "X",
        )
        raw, _ = continuous(raw, names, reference["duration"])
        self.edges = np.unique(np.r_[decision["intervals"].ravel(), raw.ravel()])
        np.testing.assert_allclose(np.diff(self.edges), seconds, atol=1e-10, rtol=0)
        known = eligible | absent
        signals = np.column_stack(
            (
                np.ones(len(seconds)),
                eligible,
                absent,
                ~eligible & ~absent,
                known,
                eligible & (prediction == truth),
            )
        )
        quality = sliced["quality"]
        scopes = dict(
            ALL=np.ones(len(seconds), dtype=bool),
            NON_MAJOR=np.isin(quality, [q for q in QUALITIES if q != "maj"]),
            RARE=np.isin(quality, [q for q in QUALITIES if rarity[q] == "rare"]),
            UNSEEN=np.isin(quality, [q for q in QUALITIES if rarity[q] == "unseen"]),
        )
        scopes.update({q: quality == q for q in [*QUALITIES, "N", "X", "OOV"]})
        self.fixed, self.prefix = {}, {}
        for scope, mask in scopes.items():
            self.fixed[scope] = dict(
                audio_seconds=float(seconds[mask].sum()),
                eligible_seconds=float(seconds[mask & eligible].sum()),
            )
            increments = signals * (seconds * mask)[:, None]
            self.prefix[scope] = np.vstack([np.zeros((1, 6)), np.cumsum(increments, axis=0)])

    def integral(self, endpoints, prefix):
        if np.any(endpoints < self.edges[0] - 1e-9) or np.any(endpoints > self.edges[-1] + 1e-9):
            raise ValueError("Mask extends beyond scoring timeline")
        points = np.clip(endpoints, self.edges[0], self.edges[-1])
        index = np.minimum(
            np.searchsorted(self.edges, points, side="right") - 1, len(self.edges) - 2
        )
        width = self.edges[index + 1] - self.edges[index]
        fraction = (points - self.edges[index]) / width
        return prefix[index] + fraction[:, None] * (prefix[index + 1] - prefix[index])

    def score(self, selected):
        selected = merge_selected(selected)
        rows = {}
        for scope, prefix in self.prefix.items():
            accepted = (
                self.integral(selected[:, 1], prefix) - self.integral(selected[:, 0], prefix)
            ).sum(0)
            # Tiny cancellation is numerical zero, not negative selected duration.
            accepted[np.abs(accepted) < 1e-10] = 0
            if np.any(accepted < -1e-8):
                raise ValueError("Negative duration tally")
            row = dict(**self.fixed[scope], **dict(zip(FIELDS[2:], map(float, accepted))))
            rows[scope] = dict(**row, **rates(row))
        return rows


def paired_bootstrap(group_rows, draws=1000, seed=20261209):
    """Resample work groups, preserving components and recomputing pooled ratios."""
    values = np.asarray(
        group_rows, dtype=float
    )  # group x component x (real correct, mean-null correct, eligible)
    if values.ndim != 3 or values.shape[1:] != (2, 3) or len(values) < 2:
        raise ValueError("Need at least two groups with paired Root/Triad counts")
    rng = np.random.Generator(np.random.PCG64(seed))
    sums = values[rng.integers(0, len(values), size=(draws, len(values)))].sum(1)
    if np.any(sums[:, :, 2] <= 0):
        raise ValueError("Insufficient eligible support in bootstrap samples")
    delta = ((sums[:, :, 0] - sums[:, :, 1]) / sums[:, :, 2]).mean(1) * 100
    return dict(
        lower=float(np.quantile(delta, 0.025)),
        upper=float(np.quantile(delta, 0.975)),
        draws=draws,
        seed=seed,
    )


def qualify(real, nulls, interval, screen):
    differences, precision, null_summary = {}, {}, {}
    supported = True
    for component in COMPONENTS:
        real_row = real[component]
        rows = nulls[component]
        useful = [r["correct_coverage"] for r in rows]
        accurate = [r["precision"] for r in rows]
        if any(
            v is None
            for v in [real_row["correct_coverage"], real_row["precision"], *useful, *accurate]
        ):
            supported = False
            continue
        differences[component] = 100 * (real_row["correct_coverage"] - float(np.mean(useful)))
        precision[component] = 100 * (real_row["precision"] - float(np.mean(accurate)))
        null_summary[component] = dict(
            mean_useful_mass=float(np.mean(useful)),
            sample_std_useful_mass=float(np.std(useful, ddof=1)),
            min_useful_mass=float(min(useful)),
            max_useful_mass=float(max(useful)),
            mean_precision=float(np.mean(accurate)),
        )
    if not supported:
        return dict(
            status="inconclusive",
            screen_pass=False,
            reason="Insufficient scored support; no positive usefulness inference",
        )
    mean_delta = float(np.mean(list(differences.values())))
    gates = dict(
        mean_gain=mean_delta >= screen["mean_useful_mass_gain_points"],
        lower_bound=interval["lower"] > screen["lower_95_bound_greater_than"],
        component_safeguard=min(differences.values())
        >= -screen["maximum_component_useful_mass_drop_points"],
        precision_safeguard=min(precision.values())
        >= -screen["maximum_component_precision_drop_points"],
    )
    return dict(
        status="passed" if all(gates.values()) else "failed",
        screen_pass=all(gates.values()),
        mean_useful_mass_gain_points=mean_delta,
        component_useful_mass_gain_points=differences,
        component_precision_gain_points=precision,
        matched_null=null_summary,
        bootstrap_95_points=interval,
        gates=gates,
    )
