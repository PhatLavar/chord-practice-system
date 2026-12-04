"""Rescore a sealed B2 transfer run from saved timelines without model inference."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.labels import map_symbol
from acr.evaluation.btc import btc_symbols
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import METRICS, read_lab, validate
from acr.evaluation.ted import merge_timeline
from acr.experiments.baselines.transfer import read, roles
from acr.training.btc import write_json
from acr.vocabulary import chord_label


def verify(output):
    manifest = read(output / "run.json")
    assert manifest["status"] == "complete"
    files = manifest["artifact_sha256"]
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == set(
        files
    ) | {"run.json"}
    assert all(digest(output / name) == checksum for name, checksum in files.items())
    plan, matrix = read(output / "plan.json"), read(output / "matrix.json")
    assert len(matrix["cells"]) == 8
    assert all(r["unchanged_after_both_evaluations"] for r in matrix["checkpoint_states"].values())
    assert all(digest(Path(s["archive"])) == s["archive_sha256"] for s in plan["models"].values())
    assert (
        hashlib.sha256(
            Path("src/acr/experiments/baselines/transfer.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == matrix["source_sha256_lf"]
    )
    audit = dict(
        protocol=matrix["protocol"],
        run_manifest_sha256=digest(output / "run.json"),
        matrix_sha256=digest(output / "matrix.json"),
        audit_source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        sealed_artifacts=len(files),
        archives_unchanged=True,
        all_four_model_states_unchanged=True,
        cells={},
    )
    for name, cell in matrix["cells"].items():
        corpus = cell["evaluation_corpus"]
        refs = read(Path(plan["frames"][corpus]) / "references.json")
        expected = {rid for rid, part in roles(corpus).items() if part == "validation"}
        folder = output / name
        event_model = name.startswith("E_")
        prediction = folder / "predictions" if event_model else folder
        assert {p.stem for p in prediction.glob("*.lab")} == expected
        totals = {
            key: dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            for key in METRICS
        }
        quality, segments, segmentation = (
            {},
            dict(reference=0, prediction=0),
            dict(over=0.0, under=0.0),
        )
        full_seconds = 0.0
        crops = read(prediction / "crops.json") if event_model else []
        assert not any(row["forced_stop"] for row in crops)
        for rid in sorted(expected):
            ref = refs[rid]
            raw, symbols = timeline(
                ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
            )
            intervals, labels = read_lab(prediction / (rid + ".lab"))
            estimated = validate(intervals, labels)
            assert estimated[0, 0] == 0 and estimated[-1, 1] == ref["duration"]
            if event_model:
                decoded, names = [], []
                for row in sorted(
                    (r for r in crops if r["recording"] == rid), key=lambda r: r["start"]
                ):
                    for a, b, label in decode_events(
                        row["tokens"], row["duration"], vocabulary_size=289
                    ):
                        decoded.append([row["start"] + a, row["start"] + b])
                        names.append("X" if label < 0 else chord_label(label))
                decoded, names = merge_timeline(decoded, names)
                decoded[0, 0], decoded[-1, 1] = 0.0, ref["duration"]
                np.testing.assert_array_equal(decoded, estimated)
                assert names == labels
            else:
                with np.load(prediction / (rid + ".npz"), allow_pickle=False) as data:
                    ids = data["btc_logits"].argmax(0)
                    np.testing.assert_array_equal(ids, data["btc_prediction"])
                    assert btc_symbols(torch.from_numpy(ids)) == labels
                    np.testing.assert_array_equal(data["times"], estimated[:, 0])
            merged, reference, predicted = mir_eval.util.merge_labeled_intervals(
                np.asarray(raw), symbols, estimated, labels
            )
            durations = np.diff(merged).ravel()
            for key in METRICS:
                values = getattr(mir_eval.chord, key)(reference, predicted)
                eligible = values >= 0
                for field, value in (
                    ("correct_seconds", (durations[eligible] * values[eligible]).sum()),
                    ("eligible_seconds", durations[eligible].sum()),
                    ("excluded_seconds", durations[~eligible].sum()),
                ):
                    totals[key][field] += float(value)
                if key == "tetrads":
                    for symbol, seconds, correct in zip(reference, durations, values):
                        q = quality.setdefault(
                            map_symbol(symbol)["quality"],
                            dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
                        )
                        q["reference_seconds"] += float(seconds)
                        if correct >= 0:
                            q["eligible_seconds"] += float(seconds)
                            q["correct_seconds"] += float(seconds * correct)
            r, _ = merge_timeline(raw, symbols)
            p, _ = merge_timeline(estimated, labels)
            segments["reference"] += len(r)
            segments["prediction"] += len(p)
            for key in segmentation:
                segmentation[key] += ref["duration"] * getattr(mir_eval.chord, key + "seg")(r, p)
            full_seconds += ref["duration"]
        for key, values in totals.items():
            values["score"] = values["correct_seconds"] / values["eligible_seconds"]
            for field, value in values.items():
                assert abs(value - cell["metrics"]["metrics"][key][field]) < 1e-8
        for key in segmentation:
            segmentation[key] /= full_seconds
            if event_model:
                assert (
                    abs(segmentation[key] - cell["metrics"]["segmentation_duration_weighted"][key])
                    < 1e-12
                )
        if event_model:
            for key, values in quality.items():
                for field, value in values.items():
                    assert abs(value - cell["metrics"]["quality_tetrads"][key][field]) < 1e-8
        audit["cells"][name] = dict(
            recordings=len(expected),
            audio_crops=len(crops) if event_model else None,
            full_audio_seconds=full_seconds,
            metrics=totals,
            quality_tetrads=quality,
            merged_segments=segments,
            segmentation_duration_weighted=segmentation,
            prediction_roundtrip=True,
        )
    audit["diagonal_replay"] = {}
    for key, spec in plan["models"].items():
        cell = key + "_to_" + spec["training_corpus"]
        folder = output / cell
        with zipfile.ZipFile(spec["archive"]) as archive:
            prefix = spec["root"] + "/" + spec["stage"] + "/"
            if spec["family"] == "btc":
                changed, frames, songs = [], 0, 0
                for path in sorted(folder.glob("*.npz")):
                    with np.load(
                        io.BytesIO(archive.read(prefix + "predictions/" + path.name)),
                        allow_pickle=False,
                    ) as original, np.load(path, allow_pickle=False) as current:
                        np.testing.assert_array_equal(original["times"], current["times"])
                        a, b = original["btc_prediction"], current["btc_prediction"]
                        for i in np.flatnonzero(a != b):
                            changed.append(
                                dict(
                                    recording=path.stem,
                                    time=float(current["times"][i]),
                                    original=int(a[i]),
                                    current=int(b[i]),
                                )
                            )
                        frames += len(a)
                        songs += 1
                details = dict(recordings=songs, frames=frames, changed_frames=changed)
            else:
                original = json.loads(archive.read(prefix + "validation/crops.json"))
                current = read(folder / "predictions/crops.json")
                a = {(r["recording"], r["crop"]): r["tokens"] for r in original}
                b = {(r["recording"], r["crop"]): r["tokens"] for r in current}
                assert a == b
                details = dict(crops=len(b), all_token_sequences_exact=True)
        details["score_delta_percentage_points"] = matrix["cells"][cell][
            "cpu_minus_original_gpu_score_points"
        ]
        audit["diagonal_replay"][key] = details
    for corpus in plan["frames"]:
        target = [v for k, v in audit["cells"].items() if k.endswith("_to_" + corpus)]
        for key in METRICS:
            for field in ("eligible_seconds", "excluded_seconds"):
                assert (
                    max(v["metrics"][key][field] for v in target)
                    - min(v["metrics"][key][field] for v in target)
                    < 1e-8
                )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Preserve previous audits; use a new report path")
    result = verify(args.run)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, result)
    print(
        "Verified all eight cells, artifact hashes, timeline/decision roundtrips and metric masks."
    )
