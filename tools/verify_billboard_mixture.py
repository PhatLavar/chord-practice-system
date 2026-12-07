"""Audit b13 ZIPs and independently rescore compact frame/event decisions; never train."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data import chroma
from acr.data.event_tokens import decode_events
from acr.data.guitarset.labels import map_symbol
from acr.data.multicorpus import read
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import METRICS, score, validate
from acr.evaluation.ted import merge_timeline
from acr.experiments.baselines.billboard import PLAN, Study
from acr.experiments.baselines.mixture import effective, learning_rate
from acr.models.btc import btc_symbols, btc_to_project
from acr.training.btc import write_json
from acr.vocabulary import chord_label
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest


def rescore(z, prefix, family, references, expected, index):
    crops = json.loads(z.read(prefix + "crops.json")) if family == "ted" else []
    saved_songs = json.loads(z.read(prefix + "per_song.json"))
    assert set(saved_songs) == set(references)
    assert {
        n[len(prefix) : -4] for n in z.namelist() if n.startswith(prefix) and n.endswith(".lab")
    } == set(references)
    totals, quality = {}, {}
    segmentation = dict(over=0.0, under=0.0)
    segments = dict(reference=0, prediction=0)
    x_seconds = seconds = 0.0
    for rid, ref in sorted(references.items()):
        rows = [r.split(maxsplit=2) for r in z.read(prefix + rid + ".lab").decode().splitlines()]
        estimated = np.array([[float(a), float(b)] for a, b, _ in rows])
        labels = [r[2] for r in rows]
        validate(estimated, labels)
        assert estimated[0, 0] == 0 and estimated[-1, 1] == ref["duration"]
        if family == "btc":
            with np.load(io.BytesIO(z.read(prefix + rid + ".npz")), allow_pickle=False) as a:
                assert set(a.files) == {
                    "btc_prediction",
                    "prediction",
                    "times",
                    "reference",
                    "coverage_end",
                }
                ids = torch.from_numpy(a["btc_prediction"])
                times, targets, end = a["times"], a["reference"], float(a["coverage_end"])
                assert ids.shape == targets.shape == times.shape
                assert len(times) and times[0] == 0 and np.all(np.diff(times) > 0)
                assert bool(((ids >= 0) & (ids < 170)).all())
                np.testing.assert_allclose(np.diff(times), 2048 / 22050, atol=1e-8, rtol=0)
                np.testing.assert_array_equal(btc_to_project(ids).numpy(), a["prediction"])
                decoded = np.stack([times, np.r_[times[1:], end]], axis=1)
                names = btc_symbols(ids)
                assert times[-1] < end <= ref["duration"]
                if end < ref["duration"]:
                    decoded = np.vstack([decoded, [end, ref["duration"]]])
                    names.append("X")
                y = np.full(len(times), -100, dtype=np.int64)
                for event in ref["events"]:
                    lo, hi = np.searchsorted(
                        times, [event["time"], event["time"] + event["duration"]]
                    )
                    y[lo:hi] = map_symbol(event["value"])["complete"]
                np.testing.assert_array_equal(y, targets)
        else:
            decoded, names = [], []
            ordered = sorted((r for r in crops if r["recording"] == rid), key=lambda r: r["start"])
            source = sorted(
                (r for r in index if r["recording"] == rid and r["partition"] == "validation"),
                key=lambda r: r["start"],
            )
            assert len(ordered) == len(source)
            for row, original in zip(ordered, source, strict=True):
                for key in ("crop", "start", "duration", "observed_duration"):
                    close(row[key], original[key])
                observed = row["observed_duration"]
                assert 0 <= observed <= row["duration"]
                assert row["coverage_only"] == (observed == 0)
                if observed:
                    for a, b, label in decode_events(row["tokens"], observed, vocabulary_size=289):
                        decoded.append([row["start"] + a, row["start"] + b])
                        names.append("X" if label < 0 else chord_label(label))
                else:
                    assert row["tokens"] == [] and not row["forced_stop"]
                if observed < row["duration"]:
                    decoded.append([row["start"] + observed, row["start"] + row["duration"]])
                    names.append("X")
            decoded, names = merge_timeline(decoded, names)
            decoded[0, 0], decoded[-1, 1] = 0.0, ref["duration"]
        np.testing.assert_allclose(decoded, estimated, atol=1e-8, rtol=0)
        assert names == labels
        raw, symbols = timeline(
            ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
        )
        measured = score(raw, symbols, estimated, labels)["metrics"]
        for metric, values in measured.items():
            bucket = totals.setdefault(
                metric, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in bucket:
                bucket[key] += values[key]
            for key, value in values.items():
                close(value, saved_songs[rid]["metrics"][metric][key])
        aligned, ref_names, pred_names = mir_eval.util.merge_labeled_intervals(
            np.asarray(raw), symbols, estimated, labels
        )
        lengths = np.diff(aligned).ravel()
        correct = mir_eval.chord.tetrads(ref_names, pred_names)
        for length, symbol, value in zip(lengths, ref_names, correct):
            q = quality.setdefault(
                map_symbol(symbol)["quality"],
                dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
            )
            q["reference_seconds"] += float(length)
            if value >= 0:
                q["eligible_seconds"] += float(length)
                q["correct_seconds"] += float(length * value)
        r, _ = merge_timeline(raw, symbols)
        p, _ = merge_timeline(estimated, labels)
        segments["reference"] += len(r)
        segments["prediction"] += len(p)
        for key in segmentation:
            value = float(getattr(mir_eval.chord, key + "seg")(r, p))
            segmentation[key] += value * ref["duration"]
            if family == "ted":
                close(value, saved_songs[rid]["segmentation"][key])
        seconds += ref["duration"]
        x_seconds += sum(float(b - a) for (a, b), label in zip(estimated, labels) if label == "X")
    for metric, values in totals.items():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
        for key, value in values.items():
            close(value, expected["metrics"][metric][key])
    for key in segmentation:
        segmentation[key] /= seconds
    if family == "ted":
        assert len(crops) == expected["validation_crops"]
        assert sum(r["forced_stop"] for r in crops) == expected["forced_stops"]
        for key, value in segmentation.items():
            close(value, expected["segmentation_duration_weighted"][key])
        for name, values in quality.items():
            for key, value in values.items():
                close(value, expected["quality_tetrads"][name][key])
    return dict(
        metrics=totals,
        quality_tetrads=quality,
        recordings=len(references),
        seconds=seconds,
        predicted_X_seconds=x_seconds,
        merged_segments=segments,
        segmentation_duration_weighted=segmentation,
    )


def verify(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve existing verification; choose a fresh output")
    torch.set_num_threads(4)
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        endpoints={},
        weights={},
        pairs={},
        auditor_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Artifact/protocol audit and independent full-duration rescore. No training, reselection or forward replay. Frame probability diagnostics are not verified by compact argmax exports.",
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda name: json.loads(z.read(root + name))
        manifest = get("export_manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "export_manifest.json"}
        for name, sha in manifest.items():
            assert hashlib.sha256(z.read(root + name)).hexdigest() == sha, name
        expected_weights = {
            root + f"full/{a}/{f}/train/best.pt"
            for a in ("control", "billboard")
            for f in ("btc", "ted")
        }
        assert set(weights.namelist()) == expected_weights
        revision = get("full/control/btc/train/run.json")["identity"]["revision"]
        with tarfile.open(
            fileobj=io.BytesIO(subprocess.check_output(["git", "archive", revision, "src/acr"]))
        ) as archive:
            sources = {
                m.name: hashlib.sha256(
                    archive.extractfile(m).read().replace(b"\r\n", b"\n")
                ).hexdigest()
                for m in archive
                if m.isfile() and m.name.endswith(".py")
            }
        for name, sha in sources.items():
            assert (
                hashlib.sha256(z.read(root + "inputs/" + name).replace(b"\r\n", b"\n")).hexdigest()
                == sha
            )
        report.update(
            revision=revision,
            result_members=len(z.namelist()),
            checkpoint_members=len(weights.namelist()),
            source_files=len(sources),
        )
        assert get("inputs/" + PLAN.as_posix()) == read(PLAN)
        for mode, smoke in (("smoke", True), ("full", False)):
            study = Study(PLAN, smoke)
            base = study.base_plan()
            for spec in base["sources"].values():
                for family in ("btc", "ted"):
                    spec[family + "_cache"] = Path(spec[family + "_cache"]).as_posix()
            summary = get(mode + "-summary.json")
            assert summary["plan"] == study.plan and summary["smoke"] == smoke
            for family in ("btc", "ted"):
                paired = {}
                for arm in ("control", "billboard"):
                    stem = f"{mode}/{arm}/{family}/"
                    profile, train = [
                        get(stem + stage + "/run.json") for stage in ("profile", "train")
                    ]
                    identity = profile["identity"]
                    assert identity == train["identity"]
                    assert (
                        identity["plan"] == base
                        and identity["family"] == family
                        and identity["arm"] == arm
                    )
                    cfg, settings = effective(base, family, arm, smoke)
                    assert identity["effective"] == settings and identity["smoke"] == smoke
                    assert identity["device"]["type"] == ("cpu" if smoke else "cuda")
                    assert (
                        identity["revision"] == revision and identity["source_sha256_lf"] == sources
                    )
                    declared = identity["frontend"]
                    cfg["model"]["feature_size" if family == "btc" else "d_src_enc"] = 24
                    assert (
                        declared["model_config"] == cfg["model"] and declared["plan"] == study.plan
                    )
                    assert declared["plan_sha256"] == manifest["inputs/" + PLAN.as_posix()]
                    assert (
                        declared["admission_config_sha256"]
                        == manifest["inputs/" + study.plan["admission_config"]]
                    )
                    assert (
                        declared["selection_sources"]
                        == declared["normalization_sources"]
                        == ["guitarset", "swd"]
                    )
                    for path, sha in identity["input_sha256"].items():
                        assert manifest["inputs/" + path] == sha
                    assert profile["initial_state_sha256"] == train["initial_state_sha256"]
                    assert train["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                    for stage, record in (("profile", profile), ("train", train)):
                        assert record["status"] == "complete" and record["kind"] == stage
                        prefix = stem + stage + "/"
                        assert {
                            p.removeprefix(prefix) for p in manifest if p.startswith(prefix)
                        } == {p for p in record["artifact_sha256"] if not p.endswith(".pt")} | {
                            "run.json"
                        }
                        for name, sha in record["artifact_sha256"].items():
                            path = root + prefix + name
                            if path in expected_weights:
                                assert hashlib.sha256(weights.read(path)).hexdigest() == sha
                            elif not name.endswith(".pt"):
                                assert manifest[prefix + name] == sha
                        report["stages"][prefix.rstrip("/")] = {
                            k: record[k]
                            for k in ("elapsed_seconds", "peak_cuda_bytes", "parameter_count")
                        }
                    inputs = get(stem + "train/inputs.json")
                    assert inputs == get(stem + "profile/inputs.json")
                    indices = {}
                    for corpus in chroma.CORPORA:
                        cache = base["sources"][corpus][family + "_cache"]
                        metadata = get("inputs/" + cache + "/metadata.json")
                        assert (
                            inputs["metadata"][corpus] == metadata
                            and metadata["status"] == "complete"
                        )
                        assert identity["cache_metadata_sha256"][corpus] == {
                            f: manifest["inputs/" + cache + "/metadata.json"]
                            for f in ("btc", "ted")
                        }
                        assert metadata["identity"]["roles"] == chroma.roster(corpus, smoke)
                        assert metadata["identity"]["sources"] == chroma.source_hashes(corpus)
                        for path, sha in metadata["identity"]["source_sha256_lf"].items():
                            assert (
                                hashlib.sha256(
                                    z.read(root + "inputs/" + path).replace(b"\r\n", b"\n")
                                ).hexdigest()
                                == sha
                            )
                        refs = get("inputs/" + cache + "/references.json")
                        for name in ("references.json", "index.json", "audio.json"):
                            assert (
                                manifest["inputs/" + cache + "/" + name]
                                == metadata["artifact_sha256"][name]
                            )
                        if not smoke:
                            assert inputs["validation_references"][corpus] == {
                                rid: ref
                                for rid, ref in refs.items()
                                if metadata["identity"]["roles"][rid] == "validation"
                            }
                        indices[corpus] = get("inputs/" + cache + "/index.json")
                        if smoke:
                            indices[corpus] = [row for row in indices[corpus] if row["crop"] == 0]
                    if family == "btc":
                        norm = inputs["normalization"]
                        expected_ids = {
                            c + "/" + rid
                            for c in ("guitarset", "swd")
                            for rid, role in chroma.roster(c, smoke).items()
                            if role == "train"
                        }
                        assert (
                            norm["fit_partition"] == "train"
                            and set(norm["train_ids"]) == expected_ids
                        )
                        assert np.isfinite(norm["mean"] + norm["std"]) and norm["std"] > 0
                    else:
                        assert inputs["normalization"] is None
                    metrics, history = get(stem + "train/metrics.json"), get(
                        stem + "train/history.json"
                    )
                    assert metrics == summary["families"][family]["arms"][arm]
                    assert [r["update"] for r in history] == list(
                        range(
                            settings["check_every"],
                            settings["updates"] + 1,
                            settings["check_every"],
                        )
                    )
                    best, selected = None, 0
                    quotas = study.plan["arms"][arm]["proportions"]
                    for row in history:
                        close(
                            row["learning_rate"],
                            learning_rate(
                                cfg["training"]["learning_rate"],
                                row["update"],
                                settings["base_updates"],
                            ),
                        )
                        assert set(row["per_corpus_selection"]) == {"guitarset", "swd"}
                        close(row["selection"], np.mean(list(row["per_corpus_selection"].values())))
                        improves = best is None or (
                            row["selection"] > best if family == "btc" else row["selection"] < best
                        )
                        if improves:
                            best, selected = row["selection"], row["update"]
                        assert row["selected"] == improves and row["best_update"] == selected
                        for corpus in chroma.CORPORA:
                            assert row["exposure"][corpus]["examples"] == row["update"] * settings[
                                "global_batch"
                            ] * quotas.get(corpus, 0) // sum(quotas.values())
                    assert (
                        metrics["total_updates"] == settings["updates"]
                        and metrics["selected_update"] == selected
                    )
                    close(metrics["selected_value"], best)
                    assert metrics["selected_state_sha256"] == next(
                        r["state_sha256"] for r in history if r["update"] == selected
                    )
                    assert (
                        metrics["terminal_state_sha256"]
                        == train["terminal_state_sha256"]
                        == history[-1]["state_sha256"]
                    )
                    if not smoke:
                        saved = torch.load(
                            io.BytesIO(weights.read(root + stem + "train/best.pt")),
                            map_location="cpu",
                            weights_only=True,
                        )
                        assert (
                            saved["update"] == selected
                            and state_digest(saved["state_dict"])
                            == metrics["selected_state_sha256"]
                        )
                        close(saved["selection"], best)
                        key = (
                            "model.self_attn_layers.embedding_proj.weight"
                            if family == "btc"
                            else "enc_emb.weight"
                        )
                        assert saved["state_dict"][key].shape[1] == 24
                        report["weights"][arm + "/" + family] = dict(
                            update=selected,
                            state_sha256=metrics["selected_state_sha256"],
                            input_width=24,
                        )
                    for endpoint in ("selected", "terminal"):
                        for corpus in chroma.CORPORA:
                            key = f"{mode}/{arm}/{family}/{endpoint}/{corpus}"
                            report["endpoints"][key] = rescore(
                                z,
                                root + stem + "train/" + endpoint + "/" + corpus + "/",
                                family,
                                inputs["validation_references"][corpus],
                                metrics[endpoint][corpus],
                                indices[corpus],
                            )
                    paired[arm] = (inputs, train, metrics)
                    print("Verified", mode, arm, family, "selected", selected, flush=True)
                assert paired["control"][0] == paired["billboard"][0]
                assert (
                    paired["control"][1]["initial_state_sha256"]
                    == paired["billboard"][1]["initial_state_sha256"]
                )
                report["pairs"][mode + "/" + family] = dict(
                    shared_initial_state=True, shared_inputs=True
                )
                for endpoint in ("selected", "terminal"):
                    for corpus in chroma.CORPORA:
                        for metric in METRICS:
                            delta = 100 * (
                                paired["billboard"][2][endpoint][corpus]["metrics"][metric]["score"]
                                - paired["control"][2][endpoint][corpus]["metrics"][metric]["score"]
                            )
                            close(
                                delta,
                                summary["families"][family]["billboard_minus_control_points"][
                                    endpoint
                                ][corpus][metric],
                            )
        report["full_summary"] = get("full-summary.json")
        report["status"] = "passed"
        report["independent_endpoints"] = len(report["endpoints"])
        report["limitations"] = [
            "One seed on reused development splits.",
            "Terminal/smoke weights intentionally omitted.",
            "Compact exports do not prove probability-based event CSV diagnostics; selected CPU replay is separate evidence.",
            "Historical Billboard audio/extractor equivalence and complete cross-corpus acoustic/work deduplication are not certified.",
        ]
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b5-billboard-fe-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b5-billboard-fe-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/billboard-mixture/result-verification.json"),
    )
    args = parser.parse_args()
    verify(args.results, args.checkpoints, args.output)
