"""One timeline scorer: mir_eval chord metrics, boundary matching and segmentation.

Every corpus score pools correct/eligible seconds (never unweighted song means). Timelines are
explicit and complete: missing reference regions are annotated as X, never dropped.
"""

import mir_eval
import numpy as np

METRICS = ("root", "majmin", "triads", "tetrads")
BOUNDARY_KEYS = ("reference", "predicted", "matched", "absolute_error_seconds")


def ratio(a, b):
    return a / b if b else None


# Timeline construction ------------------------------------------------------------------------


def validate(intervals, labels):
    intervals = np.asarray(intervals, dtype=float)
    if intervals.shape != (len(labels), 2) or not len(labels):
        raise ValueError("Expected nonempty intervals and labels")
    if (
        not np.isfinite(intervals).all()
        or (intervals[:, 1] <= intervals[:, 0]).any()
        or intervals[0, 0] < 0
    ):
        raise ValueError("Invalid interval bounds")
    if not np.allclose(intervals[1:, 0], intervals[:-1, 1], atol=1e-8, rtol=0):
        raise ValueError(
            "Timeline gaps/overlaps: explicitly annotate missing reference regions as X"
        )
    return intervals


def timeline(events, duration, labels, fill):
    """Event list -> complete timeline; uncovered regions get `fill`."""
    intervals = []
    result = []
    previous = 0.0
    for e, label in zip(events, labels):
        start, end = float(e["time"]), float(e["time"] + e["duration"])
        # GuitarSet decimal endpoints can exceed WAV duration by <1 original sample.
        if start < previous - 1e-8 or end > duration + 1 / 44100:
            raise ValueError("Invalid reference coverage")
        end = min(end, duration)
        if end <= start:
            raise ValueError("Empty reference interval after clipping")
        if start > previous + 1e-8:
            intervals.append([previous, start])
            result.append(fill)
        intervals.append([start, end])
        result.append(label)
        previous = end
    if previous < duration:
        intervals.append([previous, duration])
        result.append(fill)
    return intervals, result


def merge_timeline(intervals, labels):
    """Merge adjacent equal labels of a contiguous timeline."""
    merged, symbols = [], []
    for (start, end), label in zip(intervals, labels):
        if merged and abs(merged[-1][1] - start) > 1e-8:
            raise ValueError("Predicted crop timeline has a gap/overlap")
        if merged:
            start = merged[-1][1]
        if symbols and label == symbols[-1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
            symbols.append(label)
    return np.asarray(merged), symbols


def continuous(intervals, symbols, duration):
    """Validated, merged timeline pinned exactly to [0, duration]."""
    intervals = validate(intervals, symbols)
    if abs(intervals[0, 0]) > 1e-8 or abs(intervals[-1, 1] - duration) > 1e-8:
        raise ValueError("Timeline does not cover the complete recording")
    intervals, symbols = merge_timeline(intervals, symbols)
    intervals[0, 0], intervals[-1, 1] = 0.0, duration
    return intervals, symbols


def reference_timeline(reference):
    """Complete raw-reference timeline of one recording (`events`, `duration`), X filled."""
    return continuous(
        *timeline(
            reference["events"],
            reference["duration"],
            [event["value"] for event in reference["events"]],
            "X",
        ),
        reference["duration"],
    )


def frame_timeline(times, coverage, symbols, duration):
    """Frame labels on their start times up to `coverage`, then an X tail to `duration`."""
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
    """Duration of identical frame labels and covered duration."""
    seconds = np.diff(np.r_[np.asarray(times, dtype=float), coverage])
    same = np.asarray(a) == np.asarray(b)
    return float(seconds[same].sum()), float(seconds.sum())


def read_lab(raw):
    """LAB bytes -> (N x 2 float array, labels)."""
    rows = [line.split(maxsplit=2) for line in raw.decode().splitlines() if line.strip()]
    return np.asarray([[float(a), float(b)] for a, b, _ in rows]), [row[2] for row in rows]


# Chord recognition ----------------------------------------------------------------------------


def score(reference, ref_labels, estimated, est_labels, names=METRICS):
    """Duration-weighted mir_eval metrics on two complete timelines of one recording.

    `names` are `mir_eval.chord` comparison functions; the default is the historical four.
    """
    reference = validate(reference, ref_labels)
    estimated = validate(estimated, est_labels)
    if not np.allclose(reference[[0, -1], [0, 1]], estimated[[0, -1], [0, 1]], atol=1e-8, rtol=0):
        raise ValueError("Reference/estimate time domains differ")
    intervals, ref, est = mir_eval.util.merge_labeled_intervals(
        reference, ref_labels, estimated, est_labels
    )
    duration = np.diff(intervals, axis=1).ravel()
    results = {}
    for name in names:
        values = getattr(mir_eval.chord, name)(ref, est)
        eligible = values >= 0
        seconds = float(duration[eligible].sum())
        correct = float((values[eligible] * duration[eligible]).sum())
        results[name] = dict(
            score=correct / seconds if seconds else None,
            correct_seconds=correct,
            eligible_seconds=seconds,
            excluded_seconds=float(duration[~eligible].sum()),
        )
    return dict(
        mir_eval_version=mir_eval.__version__,
        duration_seconds=float(duration.sum()),
        metrics=results,
    )


def add_quality_tetrads(totals, quality_of, ri, rl, pi, pl):
    """Accumulate per-reference-quality Tetrads seconds into `totals` (dict of dicts)."""
    intervals, truth, prediction = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
    for length, symbol, correct in zip(
        np.diff(intervals).ravel(), truth, mir_eval.chord.tetrads(truth, prediction)
    ):
        bucket = totals.setdefault(
            quality_of(symbol),
            dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
        )
        bucket["reference_seconds"] += float(length)
        if correct >= 0:
            bucket["eligible_seconds"] += float(length)
            bucket["correct_seconds"] += float(length * correct)
    return totals


# Boundaries and segmentation ------------------------------------------------------------------


def match_boundaries(reference, prediction, tolerance):
    """Chronological one-to-one maximum-cardinality matching within tolerance, with errors.

    Used by the Step 0 control and the B13/B17 audits.
    """
    i = j = matched = 0
    errors = []
    while i < len(reference) and j < len(prediction):
        if prediction[j] < reference[i] - tolerance:
            j += 1
        elif reference[i] < prediction[j] - tolerance:
            i += 1
        else:
            errors.append(abs(prediction[j] - reference[i]))
            matched += 1
            i += 1
            j += 1
    return dict(
        reference=len(reference),
        predicted=len(prediction),
        matched=matched,
        missed=len(reference) - matched,
        extra=len(prediction) - matched,
        absolute_error_seconds=sum(errors),
    )


def mir_eval_matches(reference, prediction, tolerance):
    """Matched boundary count by mir_eval's bipartite matcher (student evaluator)."""
    return len(mir_eval.util.match_events(reference, prediction, tolerance))


def boundary_rates(counts):
    precision = ratio(counts["matched"], counts["predicted"])
    recall = ratio(counts["matched"], counts["reference"])
    return dict(
        **dict(counts),
        precision=precision,
        recall=recall,
        f1=ratio(2 * counts["matched"], counts["reference"] + counts["predicted"]),
        mean_absolute_error_seconds=ratio(counts["absolute_error_seconds"], counts["matched"]),
    )


def boundary_f1(counts):
    total = counts["reference"] + counts["predicted"]
    return 2 * counts["matched"] / total if total else None


def segmentation_seconds(reference, estimate, duration):
    """mir_eval over-/under-segmentation scores of one recording, weighted by its duration."""
    return {
        name: float(getattr(mir_eval.chord, name + "seg")(reference, estimate)) * duration
        for name in ("over", "under")
    }


def seg(over, under):
    return min(over, under)
