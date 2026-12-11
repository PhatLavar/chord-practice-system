"""BTC full frame timelines and separately labeled reference-boundary diagnostics."""

from collections import defaultdict
import csv
import json

import numpy as np
import torch

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.metrics import score, timeline
from acr.models.btc import btc_symbols, btc_to_project, predict_frames
from acr.vocabulary import QUALITIES, chord_label


@torch.no_grad()
def evaluate(model, songs, references, output=None, *, save_logits=True, decode=None):
    """decode(recording, logits) -> BTC ids replaces the frame argmax (e.g. a Viterbi path)."""
    model.eval()
    totals, per_song, rows = {}, {}, []
    quality = defaultdict(lambda: dict(events=0, correct=0, predicted=0))
    correct = scored = supported = empty = unknown = 0

    for recording, song in sorted(songs.items()):
        raw = references[recording]
        events, duration = raw["events"], raw["duration"]
        reference_intervals, reference_labels = timeline(
            events, duration, [event["value"] for event in events], "X"
        )
        times = song["times"]
        logits = predict_frames(model, song["x"])
        if logits.shape != (170, len(times)) or not torch.isfinite(logits).all():
            raise ValueError("BTC did not return a finite logit for every real frame")

        ids = logits.argmax(0) if decode is None else decode(recording, logits)
        if ids.shape != (len(times),) or ids.dtype != torch.long:
            raise ValueError("Decoder must return one BTC id per real frame")
        labels = btc_symbols(ids)
        coverage = song.get("coverage_end", duration)
        if not times[-1] < coverage <= duration:
            raise ValueError("Invalid feature coverage endpoint")
        # Kept inline (not metrics.frame_timeline): np.r_ keeps float32 frame times in float32.
        estimated = np.stack([times, np.r_[times[1:], coverage]], axis=1)
        if coverage < duration:
            estimated = np.vstack((estimated, [coverage, duration]))
            labels = [*labels, "X"]
        result = score(reference_intervals, reference_labels, estimated, labels)
        per_song[recording] = result
        for name, values in result["metrics"].items():
            bucket = totals.setdefault(
                name, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in bucket:
                bucket[key] += values[key]

        probabilities = logits.softmax(0)
        for event in events:
            target = map_symbol(event["value"])["complete"]
            if target < 0:
                continue
            supported += 1
            start, end = event["time"], event["time"] + event["duration"]
            lo, hi = np.searchsorted(times, [start, end], side="left")
            if hi == lo:
                empty += 1
                continue

            mean = probabilities[:, lo:hi].mean(1)
            predicted_id = mean.argmax().reshape(1)
            prediction = int(btc_to_project(predicted_id).item())
            reference_quality = "N" if target == 0 else QUALITIES[(target - 1) % 14]
            predicted_quality = (
                "X"
                if prediction < 0
                else ("N" if prediction == 0 else QUALITIES[(prediction - 1) % 14])
            )
            quality[reference_quality]["events"] += 1
            quality[reference_quality]["correct"] += int(prediction == target)
            quality[predicted_quality]["predicted"] += 1
            scored += 1
            correct += int(prediction == target)
            unknown += int(prediction < 0)
            if output:
                rows.append(
                    dict(
                        recording=recording,
                        start=start,
                        end=end,
                        raw_reference=event["value"],
                        reference=chord_label(target),
                        prediction=btc_symbols(predicted_id)[0],
                        btc_id=int(predicted_id.item()),
                        mean_probability=float(mean.max()),
                    )
                )

        if output:
            np.savez_compressed(
                output / (recording + ".npz"),
                **({"btc_logits": logits.numpy()} if save_logits else {}),
                btc_prediction=ids.numpy(),
                prediction=btc_to_project(ids).numpy(),
                times=times,
                reference=song["y"],
                **({"coverage_end": np.float64(coverage)} if "coverage_end" in song else {}),
            )
            (output / (recording + ".lab")).write_text(
                "".join(f"{a:.17g} {b:.17g} {label}\n" for (a, b), label in zip(estimated, labels)),
                encoding="utf-8",
            )

    for values in totals.values():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
    per_quality = {}
    for name in ["N", *QUALITIES, "X"]:
        counts = quality[name]
        per_quality[name] = dict(
            **counts,
            recall=counts["correct"] / counts["events"] if counts["events"] else None,
            precision=counts["correct"] / counts["predicted"] if counts["predicted"] else None,
        )

    if output:
        (output / "per_song.json").write_text(
            json.dumps(per_song, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        with (output / "reference_events.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "recording",
                    "start",
                    "end",
                    "raw_reference",
                    "reference",
                    "prediction",
                    "btc_id",
                    "mean_probability",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    return dict(
        metrics=totals,
        supported_reference_events=supported,
        scored_supported_events=scored,
        supported_events_without_frames=empty,
        supported_oracle_event_accuracy=correct / scored if scored else None,
        unknown_supported_event_predictions=unknown,
        quality_supported_scope=per_quality,
        protocol="Raw BTC frame timeline, metric-specific raw reference exclusions, pooled correct/eligible seconds. Event diagnostic: mean 170-way probabilities on supported gold intervals; no-frame events counted separately. Predicted X remains an error on eligible references; it never defines a reference mask.",
    )
