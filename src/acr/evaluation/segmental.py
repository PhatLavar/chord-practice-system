"""B21 own-boundary recognition and separately named mapped-reference-span diagnostic."""

import json

import mir_eval
import numpy as np
import torch

from acr.data.guitarset.labels import map_symbol
from acr.data.segmental import observed_count, targets
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import score
from acr.evaluation.ted import merge_timeline
from acr.models.segmental import label_spans, predicted_spans
from acr.vocabulary import chord_label


@torch.no_grad()
def predict_crop(model, x, row, threshold, oracle_spans=None):
    """Operational inputs contain feature geometry only, never reference labels/tokens."""
    length = observed_count(row)
    if not length:
        return dict(intervals=[[0.0, row["duration"]]], labels=["X"], head_boundaries=[])
    memory, logits = model(x.unsqueeze(0))
    guessed = predicted_spans(logits[0], length, threshold)
    spans = guessed if oracle_spans is None else oracle_spans
    prediction = model.chord_logits(memory[0], spans).argmax(-1).cpu().numpy()
    if len(prediction) != length:
        raise ValueError("Readout changed the observed time domain")
    pieces = label_spans(prediction)
    observed = row.get("observed_duration", row["duration"])
    intervals = [[a / 10, min(b / 10, observed)] for a, b in pieces]
    labels = ["X" if prediction[a] == 169 else chord_label(int(prediction[a])) for a, _ in pieces]
    if intervals[-1][1] != observed:
        raise ValueError("Prediction does not cover observed crop")
    if observed < row["duration"]:
        intervals.append([observed, row["duration"]])
        labels.append("X")
    return dict(
        intervals=intervals, labels=labels, head_boundaries=[a / 10 for a, _ in guessed[1:]]
    )


def boundary_counts(reference, predicted, tolerance=0.2):
    matched = len(
        mir_eval.util.match_events(np.asarray(reference), np.asarray(predicted), tolerance)
    )
    return dict(reference=len(reference), predicted=len(predicted), matched=matched)


def boundary_rates(counts):
    r, p, m = (counts[k] for k in ("reference", "predicted", "matched"))
    return dict(
        **counts,
        precision=m / p if p else None,
        recall=m / r if r else None,
        f1=2 * m / (r + p) if r + p else None,
    )


@torch.no_grad()
def evaluate(model, features, index, references, device, threshold, output=None, oracle=False):
    if oracle and model.condition == "frame_flat":
        raise ValueError("Frame control has no oracle-span diagnostic")
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    model.eval()
    totals, quality, per_song, crops = {}, {}, {}, []
    final_counts = dict(reference=0, predicted=0, matched=0)
    head_counts = dict(reference=0, predicted=0, matched=0)
    for rid, ref in sorted(references.items()):
        intervals, labels, head_times = [], [], []
        rows = sorted((r for r in index if r["recording"] == rid), key=lambda r: r["start"])
        if not rows or any(r["partition"] != "validation" for r in rows):
            raise ValueError("Recognition needs the complete validation input roster")
        for row in rows:
            geometry = {k: row[k] for k in ("start", "duration", "observed_duration") if k in row}
            x = torch.from_numpy(np.array(features[row["feature"]], copy=True)).to(device)
            diagnostic = targets(features, row)["spans"] if oracle and observed_count(row) else None
            predicted = predict_crop(model, x, geometry, threshold, diagnostic)
            intervals.extend(
                [[row["start"] + a, row["start"] + b] for a, b in predicted["intervals"]]
            )
            labels.extend(predicted["labels"])
            head_times.extend(row["start"] + t for t in predicted["head_boundaries"])
            crops.append(dict(recording=rid, crop=row["crop"], **geometry, **predicted))
        estimated, names = merge_timeline(intervals, labels)
        if abs(estimated[0, 0]) > 1e-8 or abs(estimated[-1, 1] - ref["duration"]) > 1e-8:
            raise ValueError("Timeline does not cover the complete recording")
        estimated[0, 0], estimated[-1, 1] = 0, ref["duration"]
        raw, truth = timeline(
            ref["events"], ref["duration"], [r["value"] for r in ref["events"]], "X"
        )
        measured = score(raw, truth, estimated, names)["metrics"]
        merged_ref, _ = merge_timeline(raw, truth)
        segmentation = {
            key: float(getattr(mir_eval.chord, key + "seg")(merged_ref, estimated))
            for key in ("over", "under")
        }
        boundaries = boundary_counts(merged_ref[1:, 0], estimated[1:, 0])
        head = boundary_counts(merged_ref[1:, 0], sorted(head_times))
        for key in final_counts:
            final_counts[key] += boundaries[key]
            head_counts[key] += head[key]
        aligned, ref_names, pred_names = mir_eval.util.merge_labeled_intervals(
            np.asarray(raw), truth, estimated, names
        )
        correctness = mir_eval.chord.tetrads(ref_names, pred_names)
        for seconds, symbol, correct in zip(np.diff(aligned).ravel(), ref_names, correctness):
            value = quality.setdefault(
                map_symbol(symbol)["quality"],
                dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
            )
            value["reference_seconds"] += float(seconds)
            if correct >= 0:
                value["eligible_seconds"] += float(seconds)
                value["correct_seconds"] += float(seconds * correct)
        for metric, values in measured.items():
            value = totals.setdefault(
                metric, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in value:
                value[key] += values[key]
        per_song[rid] = dict(
            metrics=measured,
            seconds=ref["duration"],
            segmentation=segmentation,
            boundary=boundary_rates(boundaries),
            head_boundary=boundary_rates(head),
        )
        if output is not None:
            (output / (rid + ".lab")).write_text(
                "".join(f"{a:.17g} {b:.17g} {s}\n" for (a, b), s in zip(estimated, names)),
                encoding="utf-8",
            )
    for values in totals.values():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
    seconds = sum(r["seconds"] for r in per_song.values())
    result = dict(
        metrics=totals,
        quality_tetrads=quality,
        boundary=boundary_rates(final_counts),
        head_boundary=boundary_rates(head_counts),
        validation_recordings=len(per_song),
        validation_crops=len(crops),
        boundary_tolerance_seconds=0.2,
        segmentation_duration_weighted={
            k: sum(r["seconds"] * r["segmentation"][k] for r in per_song.values()) / seconds
            for k in ("over", "under")
        },
        protocol=(
            "mapped-reference-grid oracle spans; diagnostic only"
            if oracle
            else "own predicted boundaries / frame argmax; no gold spans or tokens at inference"
        ),
    )
    if output is not None:
        for name, value in (("crops", crops), ("per_song", per_song), ("metrics", result)):
            (output / (name + ".json")).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    return result
