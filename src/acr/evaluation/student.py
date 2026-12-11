"""Operational student recognition, raw-reference quality duration and chord timing."""

import mir_eval
import numpy as np

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.agreement import continuous, read_lab
from acr.evaluation.btc import evaluate as frame_evaluate
from acr.evaluation.guitarset import timeline


def evaluate(model, songs, references, output, decode=None):
    output.mkdir(parents=True, exist_ok=False)
    result = frame_evaluate(model, songs, references, output, save_logits=False, decode=decode)
    counts = dict(reference=0, predicted=0, matched=0)
    tolerances = {t: dict(reference=0, predicted=0, matched=0) for t in (0.1, 0.2, 0.5)}
    segmentation, quality = dict(over=0.0, under=0.0), {}
    seconds = 0.0
    for rid, ref in sorted(references.items()):
        ri, rl = continuous(
            *timeline(ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"),
            ref["duration"],
        )
        pi, pl = continuous(*read_lab((output / (rid + ".lab")).read_bytes()), ref["duration"])
        counts["reference"] += len(ri) - 1
        counts["predicted"] += len(pi) - 1
        counts["matched"] += len(mir_eval.util.match_events(ri[1:, 0], pi[1:, 0], 0.2))
        for tolerance, bucket in tolerances.items():
            bucket["reference"] += len(ri) - 1
            bucket["predicted"] += len(pi) - 1
            bucket["matched"] += len(mir_eval.util.match_events(ri[1:, 0], pi[1:, 0], tolerance))
        for key in segmentation:
            segmentation[key] += (
                float(getattr(mir_eval.chord, key + "seg")(ri, pi)) * ref["duration"]
            )
        intervals, truth, prediction = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
        for length, symbol, correct in zip(
            np.diff(intervals).ravel(), truth, mir_eval.chord.tetrads(truth, prediction)
        ):
            bucket = quality.setdefault(
                map_symbol(symbol)["quality"],
                dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
            )
            bucket["reference_seconds"] += float(length)
            if correct >= 0:
                bucket["eligible_seconds"] += float(length)
                bucket["correct_seconds"] += float(length * correct)
        seconds += ref["duration"]
    r, p, m = (counts[k] for k in ("reference", "predicted", "matched"))
    result.update(
        boundary_tolerances={
            str(t): dict(
                **c,
                f1=(
                    2 * c["matched"] / (c["reference"] + c["predicted"])
                    if c["reference"] + c["predicted"]
                    else None
                ),
            )
            for t, c in tolerances.items()
        },
        predicted_changes_per_song=p / len(references) if references else None,
        quality_tetrads_duration=quality,
        segmentation_duration_weighted={k: v / seconds for k, v in segmentation.items()},
        boundary=dict(
            **counts,
            tolerance_seconds=0.2,
            precision=m / p if p else None,
            recall=m / r if r else None,
            f1=2 * m / (r + p) if r + p else None,
        ),
        protocol="Student alone, native frame grid, complete raw-reference timelines; no teachers or gold boundaries at inference",
    )
    return result
