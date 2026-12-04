"""Stream and independently rescore the sealed b09 export; never train or reselect."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.labels import map_symbol
from acr.data.multicorpus import recording_roles
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import METRICS, validate
from acr.evaluation.ted import merge_timeline
from acr.experiments.baselines.mixture import ARMS, effective, learning_rate
from acr.models.btc import btc_symbols, btc_to_project
from acr.training.btc import write_json
from acr.vocabulary import QUALITIES, chord_label


def close(actual, expected, tolerance=1e-8):
    if expected is None:
        assert actual is None
    else:
        assert actual is not None and abs(actual - expected) <= tolerance, (actual, expected)


def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode())
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rescore(z, prefix, family, refs, expected):
    """Decode saved decisions and compute common raw-reference duration diagnostics."""
    per_song, totals, quality = {}, {}, {}
    segments = dict(reference=0, prediction=0)
    weighted = dict(over=0.0, under=0.0)
    seconds = 0.0
    crops = json.loads(z.read(prefix + "crops.json")) if family == "ted" else []
    csv_rows, event_quality = [], defaultdict(lambda: dict(events=0, correct=0, predicted=0))
    event_correct = supported = empty = unknown = 0
    song_predictions = {
        n[len(prefix) : -4] for n in z.namelist() if n.startswith(prefix) and n.endswith(".lab")
    }
    assert song_predictions == set(refs)
    assert not crops or {r["recording"] for r in crops} == set(refs)

    for rid in sorted(refs):
        ref = refs[rid]
        raw, symbols = timeline(
            ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
        )
        rows = [r.split(maxsplit=2) for r in z.read(prefix + rid + ".lab").decode().splitlines()]
        estimated = np.asarray([[float(a), float(b)] for a, b, _ in rows])
        labels = [r[2] for r in rows]
        validate(estimated, labels)
        assert estimated[0, 0] == 0 and estimated[-1, 1] == ref["duration"]

        if family == "ted":
            decoded, names = [], []
            ordered = sorted((r for r in crops if r["recording"] == rid), key=lambda r: r["start"])
            for row in ordered:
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
            with np.load(io.BytesIO(z.read(prefix + rid + ".npz")), allow_pickle=False) as arrays:
                logits = torch.from_numpy(arrays["btc_logits"])
                times, y = arrays["times"], arrays["reference"]
                assert logits.shape == (170, len(times)) and torch.isfinite(logits).all()
                ids = logits.argmax(0)
                np.testing.assert_array_equal(ids.numpy(), arrays["btc_prediction"])
                np.testing.assert_array_equal(btc_to_project(ids).numpy(), arrays["prediction"])
                np.testing.assert_array_equal(times, estimated[:, 0])
                assert btc_symbols(ids) == labels
                reference_ids = np.full(len(times), -100, dtype=np.int64)
                for e in ref["events"]:
                    lo, hi = np.searchsorted(
                        times, [e["time"], e["time"] + e["duration"]], side="left"
                    )
                    reference_ids[lo:hi] = map_symbol(e["value"])["complete"]
                np.testing.assert_array_equal(y, reference_ids)
                probabilities = logits.softmax(0)
                for e in ref["events"]:
                    target = map_symbol(e["value"])["complete"]
                    if target < 0:
                        continue
                    supported += 1
                    lo, hi = np.searchsorted(
                        times, [e["time"], e["time"] + e["duration"]], side="left"
                    )
                    if lo == hi:
                        empty += 1
                        continue
                    mean = probabilities[:, lo:hi].mean(1)
                    winner = mean.argmax().reshape(1)
                    prediction = int(btc_to_project(winner).item())
                    correct = int(prediction == target)
                    event_correct += correct
                    unknown += int(prediction < 0)
                    qref = "N" if target == 0 else QUALITIES[(target - 1) % 14]
                    qpred = (
                        "X"
                        if prediction < 0
                        else ("N" if prediction == 0 else QUALITIES[(prediction - 1) % 14])
                    )
                    event_quality[qref]["events"] += 1
                    event_quality[qref]["correct"] += correct
                    event_quality[qpred]["predicted"] += 1
                    csv_rows.append(
                        dict(
                            recording=rid,
                            start=e["time"],
                            end=e["time"] + e["duration"],
                            raw_reference=e["value"],
                            reference=chord_label(target),
                            prediction=btc_symbols(winner)[0],
                            btc_id=int(winner.item()),
                            mean_probability=float(mean.max()),
                        )
                    )

        merged, rlabels, plabels = mir_eval.util.merge_labeled_intervals(
            np.asarray(raw), symbols, estimated, labels
        )
        duration = np.diff(merged).ravel()
        metrics = {}
        for metric in METRICS:
            values = getattr(mir_eval.chord, metric)(rlabels, plabels)
            valid = values >= 0
            bucket = dict(
                correct_seconds=float((values[valid] * duration[valid]).sum()),
                eligible_seconds=float(duration[valid].sum()),
                excluded_seconds=float(duration[~valid].sum()),
            )
            bucket["score"] = (
                bucket["correct_seconds"] / bucket["eligible_seconds"]
                if bucket["eligible_seconds"]
                else None
            )
            metrics[metric] = bucket
            aggregate = totals.setdefault(
                metric, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in aggregate:
                aggregate[key] += bucket[key]
            if metric == "tetrads":
                for symbol, length, correct in zip(rlabels, duration, values):
                    q = quality.setdefault(
                        map_symbol(symbol)["quality"],
                        dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
                    )
                    q["reference_seconds"] += float(length)
                    if correct >= 0:
                        q["eligible_seconds"] += float(length)
                        q["correct_seconds"] += float(length * correct)
        r, _ = merge_timeline(raw, symbols)
        p, _ = merge_timeline(estimated, labels)
        segments["reference"] += len(r)
        segments["prediction"] += len(p)
        seg = {k: float(getattr(mir_eval.chord, k + "seg")(r, p)) for k in weighted}
        for key in weighted:
            weighted[key] += seg[key] * ref["duration"]
        seconds += ref["duration"]
        per_song[rid] = dict(metrics=metrics, seconds=ref["duration"], segmentation=seg)

    for metric, values in totals.items():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
        for key in values:
            close(values[key], expected["metrics"][metric][key])
    for key in weighted:
        weighted[key] /= seconds
    saved_songs = json.loads(z.read(prefix + "per_song.json"))
    assert set(saved_songs) == set(per_song)
    for rid, row in per_song.items():
        for metric in METRICS:
            for field, value in row["metrics"][metric].items():
                close(value, saved_songs[rid]["metrics"][metric][field])

    if family == "ted":
        assert len(crops) == expected["validation_crops"]
        assert sum(r["forced_stop"] for r in crops) == expected["forced_stops"]
        for key, value in weighted.items():
            close(value, expected["segmentation_duration_weighted"][key])
        for name, row in quality.items():
            for key, value in row.items():
                close(value, expected["quality_tetrads"][name][key])
    else:
        import csv

        saved_csv = list(
            csv.DictReader(io.StringIO(z.read(prefix + "reference_events.csv").decode()))
        )
        assert len(saved_csv) == len(csv_rows)
        for actual, saved in zip(csv_rows, saved_csv):
            for key, value in actual.items():
                if isinstance(value, (float, int)):
                    close(value, float(saved[key]), 1e-5 if key == "mean_probability" else 1e-8)
                else:
                    assert value == saved[key]
        assert (
            supported == expected["supported_reference_events"]
            and empty == expected["supported_events_without_frames"]
        )
        assert unknown == expected["unknown_supported_event_predictions"]
        close(
            event_correct / len(csv_rows) if csv_rows else None,
            expected["supported_oracle_event_accuracy"],
        )
        for name, saved in expected["quality_supported_scope"].items():
            counts = event_quality[name]
            for key in ("events", "correct", "predicted"):
                assert counts[key] == saved[key]
            close(
                counts["correct"] / counts["events"] if counts["events"] else None, saved["recall"]
            )
            close(
                counts["correct"] / counts["predicted"] if counts["predicted"] else None,
                saved["precision"],
            )

    return dict(
        metrics=totals,
        quality_tetrads=quality,
        merged_segments=segments,
        segmentation_duration_weighted=weighted,
        seconds=seconds,
        recordings=len(refs),
        crops=len(crops) if crops else None,
        forced_stops=sum(r["forced_stop"] for r in crops),
        per_song=per_song,
    )


def verify(archive):
    torch.set_num_threads(4)
    result = dict(
        archive_sha256=digest(archive),
        archive_bytes=archive.stat().st_size,
        audit_source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        stages={},
        predictions={},
        checkpoint_states={},
        prefix={},
        runtime={},
    )
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(
            not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts for n in names
        )
        roots = {n.split("/")[0] for n in names}
        assert len(roots) == 1
        root = next(iter(roots)) + "/"
        get = lambda name: json.loads(z.read(root + name))
        export = get("export_manifest.json")
        assert set(names) == {root + n for n in export} | {root + "export_manifest.json"}
        assert all(
            PurePosixPath(n).suffix in {".json", ".csv", ".pt", ".lab", ".npz"} for n in names
        )
        for name, sha in export.items():
            assert hashlib.sha256(z.read(root + name)).hexdigest() == sha, name
        print("ZIP CRC and export hashes verified", len(export), flush=True)
        result["export_files"] = len(export)
        result["uncompressed_bytes"] = sum(i.file_size for i in z.infolist())

        plan = get("inputs/configs/baselines/mixture.json")
        assert plan == json.loads(
            subprocess.check_output(["git", "show", "2465eee:configs/baselines/mixture.json"])
        )
        revision = get("full/btc/mixture/train/run.json")["identity"]["revision"]
        packed = subprocess.check_output(["git", "archive", revision, "src/acr"])
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            sources = {
                r.name: hashlib.sha256(
                    tar.extractfile(r).read().replace(b"\r\n", b"\n")
                ).hexdigest()
                for r in tar
                if r.isfile() and r.name.endswith(".py")
            }
        result["revision"] = revision
        result["source_files"] = len(sources)
        cache_hashes = {
            c: {f: export[f"inputs/sources/{c}/{f}/metadata.json"] for f in ("btc", "ted")}
            for c in ("guitarset", "swd")
        }

        for mode, smoke in (("smoke", True), ("full", False)):
            summary = get(mode + "-summary.json")
            for family in ("btc", "ted"):
                initial = set()
                for arm in ARMS:
                    stem = mode + "/" + family + "/" + arm + "/"
                    cfg, settings = effective(plan, family, arm, smoke)
                    pair = [get(stem + stage + "/run.json") for stage in ("profile", "train")]
                    assert pair[0]["identity"] == pair[1]["identity"]
                    identity = pair[0]["identity"]
                    assert (
                        identity["plan"] == plan
                        and identity["family"] == family
                        and identity["arm"] == arm
                    )
                    assert identity["effective"] == settings and identity["smoke"] == smoke
                    assert (
                        identity["revision"] == revision and identity["source_sha256_lf"] == sources
                    )
                    assert identity["cache_metadata_sha256"] == cache_hashes
                    for path, checksum in identity["input_sha256"].items():
                        raw = subprocess.check_output(["git", "show", revision + ":" + path])
                        assert (
                            hashlib.sha256(raw).hexdigest() == checksum == export["inputs/" + path]
                        )
                    assert identity["device"]["type"] == ("cpu" if smoke else "cuda")
                    result["runtime"][mode] = {
                        key: identity[key]
                        for key in ("torch", "numpy", "python", "mir_eval", "device")
                    }
                    assert pair[0]["initial_state_sha256"] == pair[1]["initial_state_sha256"]
                    initial.add(pair[1]["initial_state_sha256"])
                    for stage, record in zip(("profile", "train"), pair):
                        prefix = stem + stage + "/"
                        assert record["status"] == "complete" and record["kind"] == stage
                        stage_files = {n[len(prefix) :] for n in export if n.startswith(prefix)}
                        assert stage_files == set(record["artifact_sha256"]) | {"run.json"}
                        for path, checksum in record["artifact_sha256"].items():
                            assert export[prefix + path] == checksum
                        result["stages"][prefix[:-1]] = dict(
                            artifacts=len(stage_files),
                            elapsed_seconds=record["elapsed_seconds"],
                            peak_cuda_bytes=record["peak_cuda_bytes"],
                        )
                    assert pair[1]["profile_manifest_sha256"] == export[stem + "profile/run.json"]
                    assert pair[0]["profile"]["examples"] == settings["global_batch"]

                    prefix = stem + "train/"
                    inputs, measured, history = [
                        get(prefix + n + ".json") for n in ("inputs", "metrics", "history")
                    ]
                    assert measured == summary["families"][family]["arms"][arm]
                    assert [r["update"] for r in history] == list(
                        range(
                            settings["check_every"],
                            settings["updates"] + 1,
                            settings["check_every"],
                        )
                    )
                    best, best_step = None, 0
                    allowed = plan["arms"][arm]["sources"]
                    for row in history:
                        step = row["update"]
                        close(
                            row["learning_rate"],
                            learning_rate(
                                cfg["training"]["learning_rate"], step, settings["base_updates"]
                            ),
                            1e-15,
                        )
                        value = sum(row["per_corpus_selection"].values()) / 2
                        close(value, row["selection"], 1e-14)
                        improved = best is None or (
                            value > best if family == "btc" else value < best
                        )
                        if improved:
                            best, best_step = value, step
                        assert row["selected"] == improved and row["best_update"] == best_step
                        for corpus, exposure in row["exposure"].items():
                            count = (
                                step * settings["global_batch"] // len(allowed)
                                if corpus in allowed
                                else 0
                            )
                            assert exposure["examples"] == count
                            assert 0 <= exposure["unique_examples"] <= count
                            assert (
                                0
                                <= exposure["supervised_units"]
                                <= count * (108 if family == "btc" else 511)
                            )
                    assert (
                        best_step == measured["selected_update"]
                        and settings["updates"] == measured["total_updates"]
                    )
                    assert history[-1]["exposure"] == measured["exposure"]
                    close(best, measured["selected_value"], 1e-14)
                    assert (
                        history[-1]["state_sha256"]
                        == measured["terminal_state_sha256"]
                        == pair[1]["terminal_state_sha256"]
                    )

                    for name, key, step in (
                        ("best.pt", "selected_state_sha256", best_step),
                        ("last.pt", "terminal_state_sha256", settings["updates"]),
                    ):
                        saved = torch.load(
                            io.BytesIO(z.read(root + prefix + name)),
                            map_location="cpu",
                            weights_only=True,
                        )
                        assert (
                            saved["update"] == step
                            and state_digest(saved["state_dict"]) == measured[key]
                        )
                        result["checkpoint_states"][prefix + name] = measured[key]
                    norm = inputs["normalization"]
                    if family == "btc":
                        ids = sorted(
                            c + "/" + rid
                            for c in allowed
                            for rid, part in recording_roles(c).items()
                            if part == "train"
                            and (
                                not smoke
                                or rid
                                in sorted(k for k, v in recording_roles(c).items() if v == "train")[
                                    :2
                                ]
                            )
                        )
                        assert norm["fit_partition"] == "train" and norm["train_ids"] == ids
                        if not smoke:
                            stats = [inputs["metadata"][c]["normalization"] for c in allowed]
                            n = sum(s["values"] for s in stats)
                            mean = sum(s["mean"] * s["values"] for s in stats) / n
                            variance = (
                                sum((s["std"] ** 2 + s["mean"] ** 2) * s["values"] for s in stats)
                                / n
                                - mean**2
                            )
                            assert norm["values"] == n
                            close(norm["mean"], mean, 1e-10)
                            close(norm["std"], variance**0.5, 1e-10)
                    else:
                        assert norm is None
                    for endpoint in ("selected", "terminal"):
                        for corpus, refs in inputs["validation_references"].items():
                            expected_ids = sorted(
                                k for k, v in recording_roles(corpus).items() if v == "validation"
                            )
                            if smoke:
                                expected_ids = expected_ids[:2]
                            assert set(refs) == set(expected_ids)
                            metrics = measured[endpoint][corpus]
                            scored = rescore(
                                z,
                                root + prefix + endpoint + "/" + corpus + "/",
                                family,
                                refs,
                                metrics,
                            )
                            result["predictions"][stem + endpoint + "/" + corpus] = scored
                    print("Verified", stem, flush=True)
                assert len(initial) == 1
                base = mode + "/" + family + "/mixture/train/"
                long = mode + "/" + family + "/mixture_double/train/"
                a, b = get(base + "history.json"), get(long + "history.json")
                b = b[: len(a)]
                assert all(
                    x["sampled_sha256"] == y["sampled_sha256"]
                    and x["exposure"] == y["exposure"]
                    and x["learning_rate"] == y["learning_rate"]
                    for x, y in zip(a, b)
                )
                assert (
                    get(base + "inputs.json")["normalization"]
                    == get(long + "inputs.json")["normalization"]
                )
                equal = a == b and get(base + "base-budget.json") == get(long + "base-budget.json")
                assert equal == summary["families"][family]["mixed_first_budget_exact"]
                differences = [
                    dict(
                        update=x["update"],
                        fields=[key for key in x if x[key] != y[key]],
                        selection_delta=y["selection"] - x["selection"],
                        training_loss_delta=y["training_loss"] - x["training_loss"],
                    )
                    for x, y in zip(a, b)
                    if x != y
                ]
                result["prefix"][mode + "/" + family] = dict(
                    exact=equal,
                    sampling_exposure_normalization_schedule_initialization_equal=True,
                    differences=differences,
                )
        result["summary"] = get("full-summary.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Preserve audits; use a fresh report path")
    report = verify(args.archive)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(
        "All seals, source/config identities, budgets, checkpoint states and saved timelines verified."
    )
