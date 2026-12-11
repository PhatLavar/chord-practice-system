"""Operational student recognition, raw-reference quality duration and chord timing."""

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.btc import evaluate as frame_evaluate
from acr.evaluation.metrics import (
    add_quality_tetrads,
    boundary_f1,
    continuous,
    mir_eval_matches,
    read_lab,
    reference_timeline,
    segmentation_seconds,
)


def quality_of(symbol):
    return map_symbol(symbol)["quality"]


def evaluate(model, songs, references, output, decode=None):
    output.mkdir(parents=True, exist_ok=False)
    result = frame_evaluate(model, songs, references, output, save_logits=False, decode=decode)
    counts = dict(reference=0, predicted=0, matched=0)
    tolerances = {t: dict(reference=0, predicted=0, matched=0) for t in (0.1, 0.2, 0.5)}
    segmentation, quality = dict(over=0.0, under=0.0), {}
    seconds = 0.0
    for rid, ref in sorted(references.items()):
        ri, rl = reference_timeline(ref)
        pi, pl = continuous(*read_lab((output / (rid + ".lab")).read_bytes()), ref["duration"])
        counts["reference"] += len(ri) - 1
        counts["predicted"] += len(pi) - 1
        counts["matched"] += mir_eval_matches(ri[1:, 0], pi[1:, 0], 0.2)
        for tolerance, bucket in tolerances.items():
            bucket["reference"] += len(ri) - 1
            bucket["predicted"] += len(pi) - 1
            bucket["matched"] += mir_eval_matches(ri[1:, 0], pi[1:, 0], tolerance)
        for key, value in segmentation_seconds(ri, pi, ref["duration"]).items():
            segmentation[key] += value
        add_quality_tetrads(quality, quality_of, ri, rl, pi, pl)
        seconds += ref["duration"]
    r, p, m = (counts[k] for k in ("reference", "predicted", "matched"))
    result.update(
        boundary_tolerances={
            str(t): dict(**c, f1=boundary_f1(c)) for t, c in tolerances.items()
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
