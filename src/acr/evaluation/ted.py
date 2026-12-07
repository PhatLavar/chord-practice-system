"""Free-running event timelines; raw chord references and merged-boundary segmentation."""

import json

import mir_eval
import numpy as np
import torch

from acr.data.event_tokens import decode_events
from acr.data.guitarset.labels import map_symbol
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import score
from acr.models.ted import greedy_tokens
from acr.vocabulary import chord_label


def merge_timeline(intervals, labels):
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


@torch.no_grad()
def evaluate(
    model, features, index, references, device, output, max_tokens=512, *, eos_penalty=0.0
):
    output.mkdir(parents=True, exist_ok=False)
    per_song, totals, predictions, quality = {}, {}, [], {}
    for rid in sorted({row["recording"] for row in index if row["partition"] == "validation"}):
        intervals, labels = [], []
        for row in sorted((r for r in index if r["recording"] == rid), key=lambda r: r["start"]):
            # Inference deliberately reads audio geometry, not target tokens or gold boundaries.
            observed = row.get("observed_duration", row["duration"])
            if not 0 <= observed <= row["duration"]:
                raise ValueError("Invalid observed crop duration")
            x = (
                (
                    torch.from_numpy(np.array(features[row["feature"]], copy=True))
                    .unsqueeze(0)
                    .to(device)
                )
                if observed > 0
                else None
            )
            generated = (
                greedy_tokens(
                    model,
                    x,
                    observed,
                    max_tokens=max_tokens,
                    vocabulary_size=289,
                    **({"eos_penalty": eos_penalty} if eos_penalty else {}),
                )
                if observed > 0
                else dict(tokens=[], forced_stop=False)
            )
            decoded = (
                decode_events(generated["tokens"], observed, vocabulary_size=289)
                if observed > 0
                else []
            )
            for start, end, label in decoded:
                intervals.append([row["start"] + start, row["start"] + end])
                labels.append("X" if label < 0 else chord_label(label))
            if observed < row["duration"]:
                intervals.append([row["start"] + observed, row["start"] + row["duration"]])
                labels.append("X")
            predictions.append(
                dict(
                    recording=rid,
                    crop=row["crop"],
                    start=row["start"],
                    duration=row["duration"],
                    **generated,
                    **(
                        {"observed_duration": observed, "coverage_only": observed == 0}
                        if "observed_duration" in row
                        else {}
                    ),
                )
            )
        estimated, est_labels = merge_timeline(intervals, labels)
        ref = references[rid]
        if abs(estimated[0, 0]) > 1e-8 or abs(estimated[-1, 1] - ref["duration"]) > 1e-8:
            raise ValueError("Prediction does not cover the complete audio")
        # mir_eval requires exactly equal domains; offset + sample duration can differ by an ulp.
        estimated[0, 0] = 0.0
        estimated[-1, 1] = ref["duration"]
        original, symbols = timeline(
            ref["events"], ref["duration"], [event["value"] for event in ref["events"]], "X"
        )
        metrics = score(original, symbols, estimated, est_labels)["metrics"]
        aligned, ref_labels, predicted_labels = mir_eval.util.merge_labeled_intervals(
            np.asarray(original), symbols, estimated, est_labels
        )
        correctness = mir_eval.chord.tetrads(ref_labels, predicted_labels)
        for seconds, ref_label, correct in zip(np.diff(aligned).ravel(), ref_labels, correctness):
            name = map_symbol(ref_label)["quality"]
            item = quality.setdefault(
                name, dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0)
            )
            item["reference_seconds"] += float(seconds)
            if correct >= 0:
                item["eligible_seconds"] += float(seconds)
                item["correct_seconds"] += float(seconds) * float(correct)
        # Repeated identical annotation labels are holds, not new segmentation boundaries.
        merged_ref, _ = merge_timeline(original, symbols)
        segmentation = dict(
            over=float(mir_eval.chord.overseg(merged_ref, estimated)),
            under=float(mir_eval.chord.underseg(merged_ref, estimated)),
        )
        per_song[rid] = dict(metrics=metrics, segmentation=segmentation, seconds=ref["duration"])
        for metric, values in metrics.items():
            aggregate = totals.setdefault(
                metric, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in aggregate:
                aggregate[key] += values[key]
        (output / (rid + ".lab")).write_text(
            "".join(f"{a:.17g} {b:.17g} {label}\n" for (a, b), label in zip(estimated, est_labels)),
            encoding="utf-8",
        )
    for values in totals.values():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
    seconds = sum(row["seconds"] for row in per_song.values())
    segmentation = {
        key: sum(r["segmentation"][key] * r["seconds"] for r in per_song.values()) / seconds
        for key in ("over", "under")
    }
    for name, value in (("crops", predictions), ("per_song", per_song)):
        (output / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return dict(
        metrics=totals,
        quality_tetrads=quality,
        segmentation_duration_weighted=segmentation,
        validation_recordings=len(per_song),
        validation_crops=len(predictions),
        forced_stops=sum(r["forced_stop"] for r in predictions),
        protocol="SOS-only strict greedy; no gold events; stitched full raw-reference timelines. Predicted X remains an error on eligible references. Segmentation is duration-weighted per-song mir_eval over/under after merging identical holds.",
    )
