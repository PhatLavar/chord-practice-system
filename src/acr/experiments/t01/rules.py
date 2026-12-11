"""T1 locked rules as pure functions: train calibration, validity, gate outcome, timeline songs.

Nothing here reads files; the run passes in-memory arrays and pooled numbers.
"""

import csv
from pathlib import Path

import numpy as np

from acr.decoding import hmm
from acr.decoding.smoothing import smooth_argmax

OUTCOMES = ("FAIL-REC", "FAIL-SEG", "KEEP-HMM", "KEEP-SMOOTH", "SMOOTH-BETTER")


# Train-only calibration ----------------------------------------------------------------------


def reference_changes(train):
    """Pooled train reference frame-label changes; `train` is a list of (log_probs, y)."""
    return sum(hmm.count_changes(y) for _, y in train)


def viterbi_changes(train):
    def count(penalties):
        counts = np.zeros(len(penalties), dtype=np.int64)
        for log_probs, _ in train:
            paths = hmm.viterbi_penalty(log_probs, penalties)
            counts += [hmm.count_changes(path) for path in paths]
        return counts.tolist()

    return count


def smoothing_changes(train):
    def count(sigmas):
        counts = np.zeros(len(sigmas), dtype=np.int64)
        for log_probs, _ in train:
            for i, sigma in enumerate(sigmas):
                counts[i] += hmm.count_changes(smooth_argmax(log_probs, sigma))
        return counts.tolist()

    return count


def calibrate(train, decoder, grid, selection):
    """Smallest lambda (decoder 'viterbi') or sigma ('smooth') matching train reference changes."""
    if decoder not in ("viterbi", "smooth"):
        raise ValueError("Unknown decoder")
    counter = viterbi_changes(train) if decoder == "viterbi" else smoothing_changes(train)
    return hmm.calibrate(
        counter,
        reference_changes(train),
        grid,
        selection["bisection_steps"],
        selection["count_tolerance"],
    )


# Validity (dev, before test) -----------------------------------------------------------------


def validity(frame_agreement, a0_tetrads, h1_tetrads, lambda_count, spec):
    checks = dict(
        a0_frame_agreement=frame_agreement >= spec["a0_min_frame_agreement"],
        a0_tetrads=abs(a0_tetrads - spec["a0_tetrads_step0"]) <= spec["max_abs_tetrads_points"],
        h1_tetrads=abs(h1_tetrads - spec["h1_tetrads_step0"]) <= spec["max_abs_tetrads_points"],
        lambda_count=lambda_count is not None
        and abs(lambda_count - spec["lambda_step0"]) <= spec["lambda_max_abs_difference"],
    )
    return dict(
        frame_agreement=frame_agreement,
        a0_tetrads=a0_tetrads,
        h1_tetrads=h1_tetrads,
        lambda_count=lambda_count,
        checks=checks,
        passed=all(checks.values()),
    )


# Gate (Billboard test) ------------------------------------------------------------------------


def deltas(views, h1_minus_a0_bf1_interval):
    """Gate inputs from gate views (percentage points) and the paired H1 - A0 BF1 interval."""
    h1, a0, s1 = views["H1"], views["A0"], views["S1"]
    return dict(
        g1_tetrads=h1["tetrads"] - a0["tetrads"],
        g2_boundary_f1=h1["boundary_f1"] - a0["boundary_f1"],
        g2_boundary_f1_ci_lower=h1_minus_a0_bf1_interval[0],
        g2_seg=h1["seg"] - a0["seg"],
        g3_boundary_f1=h1["boundary_f1"] - s1["boundary_f1"],
        g3_tetrads=h1["tetrads"] - s1["tetrads"],
    )


def outcome(valid, delta, gate):
    """Locked outcome table; rows are checked in order and every matching row is recorded."""
    if not valid:
        return dict(verdict="INVALID", matching=["INVALID"], G1=None, G2=None)
    g1 = delta["g1_tetrads"] >= gate["g1_tetrads_min"]
    g2 = (
        delta["g2_boundary_f1"] >= gate["g2_boundary_f1_min"]
        and delta["g2_boundary_f1_ci_lower"] > gate["g2_boundary_f1_ci_lower_gt"]
        and delta["g2_seg"] >= gate["g2_seg_min"]
    )
    db, dt = delta["g3_boundary_f1"], delta["g3_tetrads"]
    margin_b, margin_t = gate["g3_boundary_f1"], gate["g3_tetrads_min"]
    rows = {
        "FAIL-REC": not g1,
        "FAIL-SEG": g1 and not g2,
        "KEEP-HMM": g1 and g2 and db >= margin_b and dt >= margin_t,
        "KEEP-SMOOTH": g1 and g2 and abs(db) < margin_b and dt >= margin_t,
        "SMOOTH-BETTER": g1 and g2 and (db <= -margin_b or dt <= margin_t),
    }
    matching = [name for name in OUTCOMES if rows[name]]
    if not matching:
        raise AssertionError("The locked outcome table must cover every valid result")
    return dict(verdict=matching[0], matching=matching, G1=g1, G2=g2)


# Report helpers -------------------------------------------------------------------------------


def timeline_songs(ids, per_song_delta):
    """(a) the lexicographically first id; (b) the median per-song delta, ties to the lower id.

    per_song_delta: rid -> delta (None when a song has no eligible seconds; excluded from (b)).
    """
    ranked = sorted((value, rid) for rid, value in per_song_delta.items() if value is not None)
    if not ids or not ranked:
        raise ValueError("No songs for timeline selection")
    return dict(
        first=min(ids),
        median=ranked[(len(ranked) - 1) // 2][1],
        median_delta=ranked[(len(ranked) - 1) // 2][0],
        excluded_without_eligible_seconds=sorted(
            rid for rid, value in per_song_delta.items() if value is None
        ),
    )


def units(corpus, ids, swd_split=None):
    """Bootstrap unit of every recording (see the config `bootstrap.units`)."""
    if corpus == "billboard":
        return {rid: rid for rid in ids}
    if corpus == "guitarset":
        result = {}
        for rid in ids:
            unit, mode = rid.rsplit("_", 1)
            if mode not in ("comp", "solo"):
                raise ValueError("Unexpected GuitarSet mode: " + rid)
            result[rid] = unit
        return result
    if corpus == "swd":
        with Path(swd_split).open(encoding="utf-8-sig", newline="") as stream:
            composition = {
                row["id"]: row["composition"]
                for row in csv.DictReader(stream)
                if row["fold"] == "0"
            }
        return {rid: composition[rid] for rid in ids}
    raise ValueError("Unknown corpus: " + corpus)
