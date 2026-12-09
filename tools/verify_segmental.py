"""Audit B21 archives and rescore saved span/frame decisions without training."""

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
from acr.data.guitarset.labels import map_symbol
from acr.data.swd_cache import reference_prefix
from acr.evaluation.agreement import read_lab
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import score, validate
from acr.evaluation.ted import merge_timeline
from acr.experiments.baselines import billboard, mixture, segmental
from acr.models.segmental import CONDITIONS
from acr.training.btc import write_json
from acr.vocabulary import chord_label
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest


def same(actual, expected):
    """Compare complete JSON structures, allowing only tiny numeric roundoff."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            same(a, b)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        close(actual, expected)
    else:
        assert actual == expected, (actual, expected)


def grid_labels(row, reference):
    times = row["start"] + np.arange(257) / 10
    times = times[: int((np.arange(257) / 10 < row["observed_duration"] - 1e-9).sum())]
    labels = np.full(len(times), 169, dtype=np.int64)
    for event in reference["events"]:
        covered = (times >= event["time"]) & (times < event["time"] + event["duration"])
        value = map_symbol(event["value"])["complete"]
        labels[covered] = value if value >= 0 else 169
    return labels


def crop_timeline(crops, source, reference, condition, oracle=False):
    """Rebuild the full timeline and check geometry, legal symbols and allowed cuts."""
    assert len(crops) == len(source)
    intervals, labels, head_times = [], [], []
    legal = {chord_label(i) for i in range(169)} | {"X"}
    cursor = 0.0
    for row, original in zip(crops, source, strict=True):
        for key in ("recording", "crop", "start", "duration", "observed_duration"):
            same(row[key], original[key])
        close(row["start"], cursor)
        cursor += row["duration"]
        local, names = np.asarray(row["intervals"]), row["labels"]
        validate(local, names)
        assert set(names) <= legal
        assert local[0, 0] == 0 and local[-1, 1] == row["duration"]
        np.testing.assert_allclose(local[:-1, 1], local[1:, 0], atol=1e-10, rtol=0)
        observed = row["observed_duration"]
        assert 0 <= observed <= row["duration"]
        if observed < row["duration"]:
            assert names[-1] == "X" and local[-1, 0] <= observed
        cuts = np.asarray(row["head_boundaries"])
        assert np.isfinite(cuts).all() and np.all(np.diff(cuts) > 0)
        assert np.all((cuts > 0) & (cuts < observed))
        np.testing.assert_allclose(cuts * 10, np.round(cuts * 10), atol=1e-8, rtol=0)
        internal = local[1:, 0]
        internal = internal[internal < observed - 1e-9]
        if oracle:
            y = grid_labels(row, reference)
            allowed = (np.flatnonzero(y[1:] != y[:-1]) + 1) / 10
        elif condition != "frame_flat":
            allowed = cuts
        else:
            allowed = np.arange(1, 257) / 10
        assert all(np.any(np.isclose(t, allowed, atol=1e-8, rtol=0)) for t in internal)
        intervals.extend((local + row["start"]).tolist())
        labels.extend(names)
        head_times.extend((cuts + row["start"]).tolist())
    close(cursor, reference["duration"])
    reconstructed, names = merge_timeline(intervals, labels)
    reconstructed[0, 0], reconstructed[-1, 1] = 0, reference["duration"]
    return reconstructed, names, sorted(head_times)


def rates(reference, predicted, matched):
    return dict(
        reference=reference,
        predicted=predicted,
        matched=matched,
        precision=matched / predicted if predicted else None,
        recall=matched / reference if reference else None,
        f1=2 * matched / (reference + predicted) if reference + predicted else None,
    )


def rescore(archive, prefix, bank, condition, oracle=False):
    get = lambda name: json.loads(archive.read(prefix + name + ".json"))
    crops, saved_songs = get("crops"), get("per_song")
    expected = get("metrics")
    references = bank["references"]
    assert set(saved_songs) == set(references)
    assert {
        n[len(prefix) : -4]
        for n in archive.namelist()
        if n.startswith(prefix) and n.endswith(".lab")
    } == set(references)
    assert len(crops) == len(bank["validation"])
    by_recording, rows_by_recording = defaultdict(list), defaultdict(list)
    for row in crops:
        by_recording[row["recording"]].append(row)
    for row in bank["validation"]:
        rows_by_recording[row["recording"]].append(row)
    assert set(by_recording) == set(references)
    totals, quality = {}, {}
    final, head = np.zeros(3, dtype=int), np.zeros(3, dtype=int)
    segmentation = dict(over=0.0, under=0.0)
    seconds = 0.0
    durations = dict(N=0.0, X=0.0)
    for rid, ref in sorted(references.items()):
        ordered = sorted(by_recording[rid], key=lambda r: r["start"])
        source = sorted(rows_by_recording[rid], key=lambda r: r["start"])
        pi, pl, cuts = crop_timeline(ordered, source, ref, condition, oracle)
        saved_i, saved_l = read_lab(archive.read(prefix + rid + ".lab"))
        np.testing.assert_allclose(pi, saved_i, atol=1e-8, rtol=0)
        assert pl == saved_l
        ri, rl = timeline(ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X")
        measured = score(ri, rl, pi, pl)["metrics"]
        same(measured, saved_songs[rid]["metrics"])
        for metric, values in measured.items():
            bucket = totals.setdefault(
                metric, dict(correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0)
            )
            for key in bucket:
                bucket[key] += values[key]
        aligned, truth, guesses = mir_eval.util.merge_labeled_intervals(np.asarray(ri), rl, pi, pl)
        for duration, symbol, correct in zip(
            np.diff(aligned).ravel(), truth, mir_eval.chord.tetrads(truth, guesses)
        ):
            bucket = quality.setdefault(
                map_symbol(symbol)["quality"],
                dict(reference_seconds=0.0, eligible_seconds=0.0, correct_seconds=0.0),
            )
            bucket["reference_seconds"] += float(duration)
            if correct >= 0:
                bucket["eligible_seconds"] += float(duration)
                bucket["correct_seconds"] += float(duration * correct)
        merged, _ = merge_timeline(ri, rl)
        for key in segmentation:
            value = float(getattr(mir_eval.chord, key + "seg")(merged, pi))
            close(value, saved_songs[rid]["segmentation"][key])
            segmentation[key] += value * ref["duration"]
        for estimates, total, name in (
            (pi[1:, 0], final, "boundary"),
            (cuts, head, "head_boundary"),
        ):
            counts = (
                len(merged) - 1,
                len(estimates),
                len(mir_eval.util.match_events(merged[1:, 0], np.asarray(estimates), 0.2)),
            )
            total += counts
            same(rates(*counts), saved_songs[rid][name])
        close(saved_songs[rid]["seconds"], ref["duration"])
        seconds += ref["duration"]
        for (a, b), label in zip(pi, pl):
            if label in durations:
                durations[label] += float(b - a)
    for values in totals.values():
        values["score"] = (
            values["correct_seconds"] / values["eligible_seconds"]
            if values["eligible_seconds"]
            else None
        )
    measured = dict(
        metrics=totals,
        quality_tetrads=quality,
        boundary=rates(*map(int, final)),
        head_boundary=rates(*map(int, head)),
        validation_recordings=len(references),
        validation_crops=len(crops),
        boundary_tolerance_seconds=0.2,
        segmentation_duration_weighted={k: v / seconds for k, v in segmentation.items()},
        protocol=(
            "mapped-reference-grid oracle spans; diagnostic only"
            if oracle
            else "own predicted boundaries / frame argmax; no gold spans or tokens at inference"
        ),
    )
    same(measured, expected)
    return dict(**measured, prediction_seconds=durations, reference_seconds=seconds)


def history_check(rows, train, settings, plan):
    sampler = mixture.SourceSampler(
        {c: len(r) for c, r in train.items()},
        list(chroma.CORPORA),
        plan["seed"],
        plan["source_proportions"],
    )
    counts = {c: dict(examples=0, frames=0, unique_examples=0) for c in train}
    seen, stream = {c: set() for c in train}, hashlib.sha256()
    expected_steps = list(
        range(settings["check_every"], settings["updates"] + 1, settings["check_every"])
    )
    assert [r["update"] for r in rows] == expected_steps
    by_step, best, best_step = {r["update"]: r for r in rows}, None, 0
    for step in range(1, settings["updates"] + 1):
        draws = sampler.draw(settings["global_batch"])
        stream.update(json.dumps(draws, separators=(",", ":")).encode())
        for c, i in draws:
            row = train[c][i]
            counts[c]["examples"] += 1
            counts[c]["frames"] += int(
                (np.arange(257) / 10 < row["observed_duration"] - 1e-9).sum()
            )
            seen[c].add(i)
            counts[c]["unique_examples"] = len(seen[c])
        if step not in by_step:
            continue
        row = by_step[step]
        assert row["sampled_sha256"] == stream.hexdigest() and row["exposure"] == counts
        close(
            row["learning_rate"],
            mixture.learning_rate(plan["learning_rate"], step, settings["updates"]),
        )
        assert all(
            np.isfinite(row[k]) and row[k] >= 0
            for k in ("training_chord_ce", "training_boundary_bce")
        )
        assert np.isfinite(row["selection"]) and 0 <= row["selection"] <= 1
        improved = best is None or row["selection"] > best
        if improved:
            best, best_step = row["selection"], step
        assert row["selected"] == improved and row["best_update"] == best_step
        assert row["selection_scope"] == "operational Billboard Tetrads; no oracle"
    return dict(
        exposure=counts,
        sampled_sha256=stream.hexdigest(),
        selected_update=best_step,
        selected_value=best,
    )


def decision(results, screen):
    comparisons = {}
    for name, a, b in (
        ("pooling", "span_flat", "frame_flat"),
        ("factorization", "span_factor", "span_flat"),
        ("combined", "span_factor", "frame_flat"),
    ):
        delta = {
            c: 100
            * (
                results[a][c]["metrics"]["tetrads"]["score"]
                - results[b][c]["metrics"]["tetrads"]["score"]
            )
            for c in chroma.CORPORA
        }
        timing = 100 * (
            results[a]["billboard"]["boundary"]["f1"] - results[b]["billboard"]["boundary"]["f1"]
        )
        gates = dict(
            billboard_gain=delta["billboard"] >= screen["tetrads_gain_points"],
            guitarset_transfer=delta["guitarset"] >= -screen["maximum_transfer_drop_points"],
            swd_transfer=delta["swd"] >= -screen["maximum_transfer_drop_points"],
            billboard_timing=timing >= -screen["maximum_boundary_f1_drop_points"],
        )
        comparisons[name] = dict(
            tetrads_delta_points=delta,
            billboard_boundary_f1_delta_points=timing,
            screen_pass=all(gates.values()),
            gates=gates,
        )
    candidate = "span_flat" if comparisons["pooling"]["screen_pass"] else None
    if comparisons["combined"]["screen_pass"] and (
        candidate is None or comparisons["factorization"]["screen_pass"]
    ):
        candidate = "span_factor"
    return comparisons, candidate


def verify(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve completed verification; use a fresh output")
    torch.set_num_threads(4)
    plan = segmental.load_plan(segmental.PLAN)
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        endpoints={},
        weights={},
        comparisons={},
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="ZIP CRC/manifests, pinned source/config/cache/split metadata, initialization linkage, draw/frame exposure, train-only boundary balance, earliest operational selection, selected checkpoint hashes and full raw-reference timeline rescoring. No training or numerical model-forward replay. Features/audio and terminal/smoke weights are not exported; their recorded hashes do not independently prove the numerical forward computation.",
    )
    with zipfile.ZipFile(results) as archive, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(archive)
        assert safe_members(weights) == root
        get = lambda p: json.loads(archive.read(root + p))
        manifest = get("export_manifest.json")
        assert set(archive.namelist()) == {root + p for p in manifest} | {
            root + "export_manifest.json"
        }
        for p, sha in manifest.items():
            assert hashlib.sha256(archive.read(root + p)).hexdigest() == sha, p
        assert set(weights.namelist()) == {root + f"full/{c}/train/best.pt" for c in CONDITIONS}
        revision = get("full/frame_flat/train/run.json")["identity"]["revision"]
        with tarfile.open(
            fileobj=io.BytesIO(subprocess.check_output(["git", "archive", revision]))
        ) as source:
            pinned = {
                m.name: source.extractfile(m).read().replace(b"\r\n", b"\n")
                for m in source
                if m.isfile()
            }
        code = {
            p: hashlib.sha256(b).hexdigest()
            for p, b in pinned.items()
            if p.startswith("src/acr/") and p.endswith(".py")
        }
        for p in manifest:
            if p.startswith("inputs/") and p[7:] in pinned:
                assert archive.read(root + p).replace(b"\r\n", b"\n") == pinned[p[7:]], p
        assert get("inputs/" + segmental.PLAN.as_posix()) == plan
        report.update(
            revision=revision,
            result_members=len(manifest) + 1,
            checkpoint_members=3,
            source_files=len(code),
        )
        for mode, smoke in (("smoke", True), ("full", False)):
            base = billboard.Study(Path(plan["billboard_plan"]), smoke).base_plan()
            for spec in base["sources"].values():
                for family in ("btc", "ted"):
                    spec[family + "_cache"] = Path(spec[family + "_cache"]).as_posix()
            base.update(
                protocol=plan["protocol"],
                scope=plan["scope"],
                segmental=plan,
                selection_sources=["billboard"],
                frame_normalization="raw NNLS24; native per-frame encoder LayerNorm; no fitted scalar",
            )
            cfg, _ = mixture.effective(base, "ted", "billboard", smoke)
            model_config = dict(cfg["model"], d_src_enc=24)
            settings = dict(
                updates=2 if smoke else 1800,
                check_every=1 if smoke else 100,
                global_batch=4 if smoke else 32,
                microbatch=2 if smoke else 4,
            )
            summary = get(mode + "/comparison.json")
            assert summary["plan"] == plan and summary["smoke"] == smoke
            banks, positive, negative = {}, 0.0, 0.0
            for corpus in chroma.CORPORA:
                cache = base["sources"][corpus]["ted_cache"]
                metadata = get("inputs/" + cache + "/metadata.json")
                assert metadata["status"] == "complete"
                assert metadata["identity"]["roles"] == chroma.roster(corpus, smoke)
                assert metadata["identity"]["sources"] == chroma.source_hashes(corpus)
                for p, sha in metadata["identity"]["source_sha256_lf"].items():
                    assert (
                        hashlib.sha256(
                            archive.read(root + "inputs/" + p).replace(b"\r\n", b"\n")
                        ).hexdigest()
                        == sha
                    )
                for name in ("references", "index", "audio"):
                    assert (
                        manifest[f"inputs/{cache}/{name}.json"]
                        == metadata["artifact_sha256"][name + ".json"]
                    )
                refs, index = get(f"inputs/{cache}/references.json"), get(
                    f"inputs/{cache}/index.json"
                )
                train = [r for r in index if r["partition"] == "train" and r["tokens"] is not None]
                assert all(r["target_eligible"] and r["feature_coverage"] for r in train)
                for row in train:
                    y = grid_labels(row, refs[row["recording"]])
                    pos = int((y[1:] != y[:-1]).sum())
                    probability = (
                        plan["source_proportions"][corpus]
                        / sum(plan["source_proportions"].values())
                        / len(train)
                    )
                    positive += probability * pos
                    negative += probability * (len(y) - 1 - pos)
                dev = {
                    rid: ref
                    for rid, ref in refs.items()
                    if metadata["identity"]["roles"][rid] == "validation"
                }
                if smoke:
                    dev = {
                        rid: reference_prefix(ref, min(ref["duration"], 25.6))
                        for rid, ref in dev.items()
                    }
                banks[corpus] = dict(
                    metadata=metadata,
                    references=dev,
                    train=train,
                    validation=[
                        r
                        for r in index
                        if r["partition"] == "validation" and (not smoke or r["crop"] == 0)
                    ],
                )
            balance = dict(
                positive_weight=negative / positive,
                expected_positive_per_crop=positive,
                expected_negative_per_crop=negative,
            )
            report.setdefault("data", {})[mode] = dict(
                boundary_balance=balance,
                eligible_crops={c: len(b["train"]) for c, b in banks.items()},
                validation_crops={c: len(b["validation"]) for c, b in banks.items()},
            )
            paired, operational = [], {}
            for condition in CONDITIONS:
                stem = f"{mode}/{condition}/"
                profile, trained = [get(stem + s + "/run.json") for s in ("profile", "train")]
                identity = trained["identity"]
                assert identity == profile["identity"] and identity["condition"] == condition
                assert identity["revision"] == revision and identity["source_sha256_lf"] == code
                assert (
                    identity["plan"] == base
                    and identity["family"] == "ted"
                    and identity["arm"] == "billboard"
                )
                assert identity["smoke"] == smoke and identity["device"]["type"] == (
                    "cpu" if smoke else "cuda"
                )
                assert (
                    identity["effective"] == settings and identity["model_config"] == model_config
                )
                same(identity["boundary_balance"], balance)
                assert (
                    identity["segmental_plan_sha256"]
                    == manifest["inputs/" + segmental.PLAN.as_posix()]
                )
                inputs = get(stem + "train/inputs.json")
                assert (
                    inputs == get(stem + "profile/inputs.json") and inputs["normalization"] is None
                )
                for c, bank in banks.items():
                    assert identity["training_roster"][c] == [
                        [r["recording"], r["crop"]] for r in bank["train"]
                    ]
                    assert (
                        inputs["metadata"][c] == bank["metadata"]
                        and inputs["validation_references"][c] == bank["references"]
                    )
                    cache = base["sources"][c]["ted_cache"]
                    assert identity["cache_metadata_sha256"][c] == {
                        f: manifest[f"inputs/{cache}/metadata.json"] for f in ("btc", "ted")
                    }
                for p, sha in identity["input_sha256"].items():
                    assert manifest["inputs/" + p] == sha
                assert trained["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                for stage, record in (("profile", profile), ("train", trained)):
                    assert record["status"] == "complete" and record["kind"] == stage
                    where = stem + stage + "/"
                    assert {p[len(where) :] for p in manifest if p.startswith(where)} == {
                        p for p in record["artifact_sha256"] if not p.endswith(".pt")
                    } | {"run.json"}
                    for p, sha in record["artifact_sha256"].items():
                        if not p.endswith(".pt"):
                            assert manifest[where + p] == sha
                    for key in (
                        "initial_state_sha256",
                        "initial_encoder_sha256",
                        "initial_boundary_sha256",
                        "parameter_count",
                    ):
                        assert record[key] == trained[key]
                    assert record["parameter_count"] == (
                        8432206 if condition == "span_factor" else 8504539
                    )
                    assert record["elapsed_seconds"] > 0
                    report["stages"][where] = {
                        k: record[k]
                        for k in ("elapsed_seconds", "peak_cuda_bytes", "parameter_count")
                    }
                profile_frames = sum(
                    settings["global_batch"]
                    * plan["source_proportions"][c]
                    // 4
                    * max(
                        int((np.arange(257) / 10 < r["observed_duration"] - 1e-9).sum())
                        for r in bank["train"]
                    )
                    for c, bank in banks.items()
                )
                assert profile["profile"]["frames"] == profile_frames
                assert (
                    profile["profile"]["boundary_frames"]
                    == profile_frames - settings["global_batch"]
                )
                history = get(stem + "train/history.json")
                draws = history_check(
                    history, {c: b["train"] for c, b in banks.items()}, settings, plan
                )
                metrics = get(stem + "train/metrics.json")
                assert (
                    metrics == summary["conditions"][condition]
                    and metrics["total_updates"] == settings["updates"]
                )
                for key in ("selected_update", "selected_value", "exposure"):
                    same(metrics[key], draws[key])
                assert metrics["terminal_state_sha256"] == history[-1]["state_sha256"]
                assert metrics["selected_state_sha256"] == next(
                    r["state_sha256"] for r in history if r["update"] == metrics["selected_update"]
                )
                if not smoke:
                    payload = weights.read(root + stem + "train/best.pt")
                    assert (
                        hashlib.sha256(payload).hexdigest() == trained["artifact_sha256"]["best.pt"]
                    )
                    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    state = saved["state_dict"]
                    assert state_digest(state) == metrics["selected_state_sha256"]
                    assert saved["update"] == metrics["selected_update"]
                    close(saved["selection"], metrics["selected_value"])
                    assert all(torch.isfinite(t).all() for t in state.values())
                    assert not any("decoder" in k or "dec_emb" in k for k in state)
                    assert (
                        sum(t.numel() for k, t in state.items() if k.endswith(("weight", "bias")))
                        == trained["parameter_count"]
                    )
                    report["weights"][condition] = dict(
                        checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                        state_sha256=metrics["selected_state_sha256"],
                        selected_update=saved["update"],
                    )
                phases = [("selected", "selected"), ("terminal", "terminal")]
                if condition != "frame_flat":
                    phases.append(("oracle", "oracle_selected"))
                else:
                    assert metrics["oracle_selected"] is None
                for folder, key in phases:
                    for corpus, bank in banks.items():
                        where = stem + f"train/{folder}/{corpus}/"
                        measured = rescore(
                            archive, root + where, bank, condition, folder == "oracle"
                        )
                        same({k: measured[k] for k in metrics[key][corpus]}, metrics[key][corpus])
                        report["endpoints"][f"{mode}/{condition}/{folder}/{corpus}"] = measured
                        if folder == "oracle":
                            original = get(stem + f"train/selected/{corpus}/crops.json")
                            diagnostic = get(where + "crops.json")
                            assert [r["head_boundaries"] for r in original] == [
                                r["head_boundaries"] for r in diagnostic
                            ]
                close(
                    metrics["selected"]["billboard"]["metrics"]["tetrads"]["score"],
                    metrics["selected_value"],
                )
                operational[condition] = metrics["selected"]
                paired.append((trained, inputs, history))
                print("Verified", mode, condition, "selected", draws["selected_update"], flush=True)
            for key in ("initial_encoder_sha256", "initial_boundary_sha256"):
                assert len({r[0][key] for r in paired}) == 1
            assert paired[0][0]["initial_state_sha256"] == paired[1][0]["initial_state_sha256"]
            assert all(p[1] == paired[0][1] for p in paired)
            for rows in zip(*(p[2] for p in paired), strict=True):
                assert all(
                    all(
                        r[k] == rows[0][k]
                        for k in ("update", "learning_rate", "sampled_sha256", "exposure")
                    )
                    for r in rows
                )
            contrasts, candidate = decision(operational, plan["screen"])
            for name, measured in contrasts.items():
                same(
                    {k: measured[k] for k in summary["comparisons"][name]},
                    summary["comparisons"][name],
                )
            assert summary["candidate_for_confirmation"] == candidate and summary[
                "screen_pass"
            ] == (candidate is not None)
            report["comparisons"][mode] = dict(
                contrasts=contrasts,
                candidate_for_confirmation=candidate,
                screen_pass=candidate is not None,
            )
        report.update(
            status="passed verification",
            development_screen=(
                "passed" if report["comparisons"]["full"]["screen_pass"] else "failed"
            ),
            decision="No automatic promotion. Confirm an admitted candidate with matched seeds; if none qualifies, close B21 and return to the bounded frozen-teacher usefulness/selector study before student training.",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b21-e-segmental-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b21-e-segmental-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/e-segmental/result-verification.json"),
    )
    args = parser.parse_args()
    verify(args.results, args.checkpoints, args.output)
