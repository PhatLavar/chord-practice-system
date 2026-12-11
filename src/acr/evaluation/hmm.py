"""Fixed-penalty Viterbi decoding of frozen frame posteriors (Step 0 F + HMM control).

The decoded path maximizes sum_t log p_t(y_t) - lambda * #[y_t != y_{t-1}] with a uniform
start and a uniform off-diagonal transition. No class-prior division, no training.
"""

import math

import numpy as np


def viterbi_penalty(log_probs, penalties):
    """Decode one sequence for several penalties at once.

    log_probs: float array T x K (log posteriors). penalties: L nonnegative values.
    Returns int64 paths L x T. Ties prefer staying, then the lowest state index.
    """
    scores = np.asarray(log_probs, dtype=np.float64)
    penalties = np.asarray(penalties, dtype=np.float64).reshape(-1)
    if scores.ndim != 2 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty finite T x K log-probability array")
    if not len(penalties) or not np.isfinite(penalties).all() or (penalties < 0).any():
        raise ValueError("Expected finite nonnegative penalties")
    frames, states = scores.shape
    rows = np.arange(len(penalties))
    delta = np.repeat(scores[:1], len(penalties), axis=0)
    stay = np.zeros((frames, len(penalties), states), dtype=bool)
    best = np.zeros((frames, len(penalties)), dtype=np.int64)
    for t in range(1, frames):
        best[t] = delta.argmax(1)
        switch = delta[rows, best[t]] - penalties
        stay[t] = delta >= switch[:, None]
        delta = np.where(stay[t], delta, switch[:, None]) + scores[t]
    paths = np.zeros((len(penalties), frames), dtype=np.int64)
    paths[:, -1] = delta.argmax(1)
    for t in range(frames - 1, 0, -1):
        current = paths[:, t]
        kept = stay[t, rows, current]
        paths[:, t - 1] = np.where(kept, current, best[t])
    return paths


def path_score(log_probs, path, penalty):
    """Objective value of one path; used by brute-force known-answer tests."""
    path = np.asarray(path)
    emission = float(np.asarray(log_probs)[np.arange(len(path)), path].sum())
    return emission - penalty * count_changes(path)


def count_changes(labels):
    labels = np.asarray(labels)
    return int((labels[1:] != labels[:-1]).sum()) if len(labels) > 1 else 0


def self_transition_rate(sequences):
    """Pooled fraction of adjacent frame pairs that keep the same label."""
    pairs = sum(max(len(s) - 1, 0) for s in sequences)
    if not pairs:
        raise ValueError("No adjacent frame pairs")
    return 1.0 - sum(count_changes(s) for s in sequences) / pairs


def stat_penalty(p, states=170):
    """lambda_stat = log(p / ((1 - p) / (K - 1))), the log-odds of staying vs one switch."""
    if not 0 < p < 1:
        raise ValueError("Self-transition rate must be strictly between 0 and 1")
    return math.log(p / ((1 - p) / (states - 1)))


def within(count, target, tolerance):
    return abs(count - target) <= tolerance * target


def calibrate(count, target, grid, steps, tolerance):
    """Smallest penalty whose pooled change count is within +-tolerance of the target.

    count(penalties) -> list of pooled counts. The grid is evaluated in one batch; the
    bracket between the last grid value above target*(1+tol) and the first at or below it
    is bisected exactly `steps` times on the predicate count <= target*(1+tol).
    """
    grid = sorted(float(v) for v in grid)
    if target <= 0 or steps < 0:
        raise ValueError("Expected a positive target and nonnegative bisection steps")
    upper = target * (1 + tolerance)
    trace = [dict(stage="grid", penalty=v, changes=int(c)) for v, c in zip(grid, count(grid))]
    passing = [row for row in trace if row["changes"] <= upper]
    if not passing:
        return dict(status="unreached", penalty=None, changes=None, target=target, trace=trace)
    high = passing[0]
    if high["penalty"] != grid[0]:
        low = trace[grid.index(high["penalty"]) - 1]
        for _ in range(steps):
            middle = (low["penalty"] + high["penalty"]) / 2
            row = dict(stage="bisection", penalty=middle, changes=int(count([middle])[0]))
            trace.append(row)
            if row["changes"] <= upper:
                high = row
            else:
                low = row
    status = "matched" if within(high["changes"], target, tolerance) else "skipped_band"
    return dict(
        status=status,
        penalty=high["penalty"] if status == "matched" else None,
        changes=high["changes"],
        nearest_penalty=high["penalty"],
        target=target,
        trace=trace,
    )


def frame_timeline(times, coverage, symbols, duration):
    """Same construction as acr.evaluation.btc.evaluate: frames, then an X tail."""
    times = np.asarray(times, dtype=float)
    if len(symbols) != len(times) or not times[-1] < coverage <= duration:
        raise ValueError("Invalid frame timeline")
    intervals = np.stack([times, np.r_[times[1:], coverage]], axis=1)
    labels = list(symbols)
    if coverage < duration:
        intervals = np.vstack((intervals, [coverage, duration]))
        labels.append("X")
    return intervals, labels


def frame_agreement(a, b, times, coverage):
    """Duration fraction of identical frame labels over the covered domain."""
    seconds = np.diff(np.r_[np.asarray(times, dtype=float), coverage])
    same = np.asarray(a) == np.asarray(b)
    return float(seconds[same].sum()), float(seconds.sum())


def seg(over, under):
    return min(over, under)


def gate(h1, a0, comparator, margins):
    """Locked Step 0 decision for H1 against one E comparator; inputs in percentage points."""
    delta_t = h1["tetrads"] - a0["tetrads"]
    delta_b = h1["boundary_f1"] - comparator["boundary_f1"]
    delta_s = seg(h1["over"], h1["under"]) - seg(comparator["over"], comparator["under"])
    coherence = (
        comparator["over"] - h1["over"] > margins["coherence_over"]
        and comparator["under"] >= h1["under"] - margins["coherence_under"]
    )
    if delta_t < margins["tetrads"]:
        verdict = "INVALID"
    elif delta_b >= margins["boundary_f1"] and delta_s >= margins["seg"] and not coherence:
        verdict = "REFUTED"
    else:
        verdict = "NOT_REFUTED"
    return dict(
        delta_tetrads=delta_t,
        delta_boundary_f1=delta_b,
        delta_seg=delta_s,
        coherence_advantage=coherence,
        verdict=verdict,
    )
