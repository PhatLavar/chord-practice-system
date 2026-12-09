"""Audit S1 archives, replay target alignment/draws and rescore saved decisions; never train."""

import argparse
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
from acr.data.student import align_predictions, project_components
from acr.data.swd_cache import reference_prefix
from acr.evaluation.agreement import continuous, read_lab
from acr.evaluation.guitarset import timeline
from acr.evaluation.ted import merge_timeline
from acr.experiments.baselines.mixture import SourceSampler, learning_rate
from acr.models.btc import BTCFrame
from acr.training.btc import initialize, state_hash, write_json
from acr.training.student import CONDITIONS, PLAN, load_plan
from verify_billboard_mixture import rescore
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest
from verify_segmental import same

DT = 2048 / 22050


def frame_truth(times, reference):
    labels = np.full(len(times), -100, dtype=np.int64)
    for event in reference["events"]:
        lo, hi = np.searchsorted(times, [event["time"], event["time"] + event["duration"]])
        labels[lo:hi] = map_symbol(event["value"])["complete"]
    return labels


def event_alignment(crops, times):
    """Reconstruct only predicted event tokens/cuts, with no reference-label input."""
    intervals, labels = [], []
    for row in crops:
        observed = row["observed_duration"]
        assert 0 <= observed <= row["duration"]
        if observed:
            assert row["tokens"][0] == 286 and len(row["tokens"]) <= 512
            for a, b, label in decode_events(row["tokens"], observed, vocabulary_size=289):
                intervals.append([row["start"] + a, row["start"] + b])
                labels.append(label)
        else:
            assert row["tokens"] == [] and not row["forced_stop"]
        if observed < row["duration"]:
            intervals.append([row["start"] + observed, row["start"] + row["duration"]])
            labels.append(-100)
    intervals, labels = merge_timeline(intervals, labels)
    return align_predictions(intervals, labels, times)


def boundary_counts(reference, estimated):
    r, p = reference[1:, 0], estimated[1:, 0]
    return np.array([len(r), len(p), len(mir_eval.util.match_events(r, p, 0.2))])


def audit_endpoint(archive, prefix, refs, expected):
    # This existing auditor rebuilds LAB from frame IDs, verifies sampled references
    # and per-song metrics, then rescores raw-duration Root/MajMin/Triads/Tetrads.
    measured = rescore(archive, prefix, "btc", refs, expected, [])
    same(measured["segmentation_duration_weighted"], expected["segmentation_duration_weighted"])
    counts = np.zeros(3, dtype=int)
    quality = {}
    for rid, ref in sorted(refs.items()):
        ri, rl = timeline(ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X")
        ri, rl = continuous(ri, rl, ref["duration"])
        pi, pl = read_lab(archive.read(prefix + rid + ".lab"))
        pi, pl = continuous(pi, pl, ref["duration"])
        counts += boundary_counts(ri, pi)
        intervals, truth, prediction = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
        # The student quality contract merges equal adjacent labels first. Summing
        # over every unmerged native frame instead adds nanosecond-scale roundoff.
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
    same(quality, expected["quality_tetrads_duration"])
    measured["quality_tetrads"] = quality
    r, p, m = map(int, counts)
    boundary = dict(
        reference=r,
        predicted=p,
        matched=m,
        tolerance_seconds=0.2,
        precision=m / p if p else None,
        recall=m / r if r else None,
        f1=2 * m / (r + p) if r + p else None,
    )
    same(boundary, expected["boundary"])
    return dict(**measured, boundary=boundary)


def window_statistics(archive, root, mode, banks, teachers, manifest):
    """Verify all train-only labels/crops, and retain small windows for draw replay."""
    prefix = mode + "/targets/"
    meta = json.loads(archive.read(root + prefix + "metadata.json"))
    ident = meta["identity"]
    roster = {
        c: sorted(r for r, role in b["roles"].items() if role == "train") for c, b in banks.items()
    }
    assert meta["status"] == "complete" and ident["roster"] == roster
    expected_records = {c + "/" + rid for c, ids in roster.items() for rid in ids}
    assert set(meta["records"]) == expected_records
    assert {n[len(prefix) :] for n in manifest if n.startswith(prefix)} == set(
        meta["artifact_sha256"]
    ) | {"metadata.json"}
    for name, sha in meta["artifact_sha256"].items():
        assert manifest[prefix + name] == sha
    states = {t: teachers[t]["state_sha256"] for t in ("F", "E")}
    assert meta["frozen_states_before"] == meta["frozen_states_after"] == states
    assert ident["normalization"] == teachers["F"]["normalization"]
    assert ident["teachers"] == {
        t: {k: teachers[t][k] for k in ("checkpoint_sha256", "state_sha256", "update")}
        for t in states
    }
    pools, windows, diagnostics = {}, {}, {}
    for corpus, bank in banks.items():
        pools[corpus], windows[corpus] = [], []
        total = dict(observed_seconds=0.0, frames=0, crops=0, forced_stops=0)
        components = {t: np.zeros((2, 3)) for t in states}
        for rid in roster[corpus]:
            key = corpus + "/" + rid
            row = meta["records"][key]
            with np.load(
                io.BytesIO(archive.read(root + prefix + key + ".npz")), allow_pickle=False
            ) as saved:
                arrays = {k: saved[k] for k in saved.files}
            assert set(arrays) == {"times", "F", "E", "F_project", "E_project"}
            times = arrays["times"]
            assert times.ndim == 1 and len(times) and times[0] == 0
            np.testing.assert_allclose(times, np.arange(len(times)) * DT, atol=1e-8, rtol=0)
            ref = bank["references"][rid]
            end = min(ref["duration"], times[-1] + DT)
            inference_duration = end if mode == "smoke" else ref["duration"]
            if mode == "smoke":
                assert len(times) <= 108
            weights = np.diff(np.r_[times, end]).astype(np.float32)
            assert (weights > 0).all()
            human = frame_truth(times, ref)
            trace = json.loads(archive.read(root + prefix + key + ".json"))
            assert (trace["corpus"], trace["recording"], trace["partition"]) == (
                corpus,
                rid,
                "train",
            )
            original = [
                r
                for r in bank["index"]
                if r["recording"] == rid
                and r["partition"] == "train"
                and r["start"] < inference_duration
            ]
            assert len(original) == len(trace["E_crops"])
            for crop, source in zip(trace["E_crops"], original, strict=True):
                for k in ("crop", "start"):
                    same(crop[k], source[k])
                length = min(source["duration"], inference_duration - source["start"])
                close(crop["duration"], length)
                close(crop["observed_duration"], min(source["observed_duration"], length))
            np.testing.assert_array_equal(
                event_alignment(trace["E_crops"], times), arrays["E_project"]
            )
            truth_components = project_components(human)
            assert row["partition"] == "train" and row["frames"] == len(times)
            close(row["observed_seconds"], float(weights.sum()), 1e-3)
            assert row["crops"] == len(original)
            assert row["forced_stops"] == sum(c["forced_stop"] for c in trace["E_crops"])
            for t in states:
                assert arrays[t + "_project"].shape == times.shape
                assert np.isin(arrays[t + "_project"], [-100, *range(169)]).all()
                np.testing.assert_array_equal(arrays[t], project_components(arrays[t + "_project"]))
                for j in range(2):
                    accepted = arrays[t][:, j] >= 0
                    close(row["component_seconds"][t][j], float(weights[accepted].sum()), 1e-3)
                    eligible = accepted & (truth_components[:, j] >= 0)
                    correct = eligible & (arrays[t][:, j] == truth_components[:, j])
                    components[t][j] += [
                        weights[accepted].astype(float).sum(),
                        weights[eligible].astype(float).sum(),
                        weights[correct].astype(float).sum(),
                    ]
            for start in range(0, len(times), 108):
                stop = min(start + 108, len(times))
                w = np.zeros(108, dtype=np.float32)
                h = np.zeros(108, dtype=bool)
                valid = np.zeros((2, 2, 108), dtype=bool)
                w[: stop - start] = weights[start:stop]
                h[: stop - start] = human[start:stop] >= 0
                for t, name in enumerate(("F", "E")):
                    valid[t, :, : stop - start] = arrays[name][start:stop].T >= 0
                pools[corpus].append((w, h, valid))
                windows[corpus].append([rid, start])
            total["observed_seconds"] += float(weights.astype(float).sum())
            for k in ("frames", "crops", "forced_stops"):
                total[k] += row[k]
        diagnostics[corpus] = dict(
            **total,
            recordings=len(roster[corpus]),
            components={
                t: [
                    dict(
                        accepted_seconds=a,
                        human_supported_accepted_seconds=b,
                        correct_seconds=c,
                        coverage=a / total["observed_seconds"],
                        train_supported_precision=c / b if b else None,
                    )
                    for a, b, c in values
                ]
                for t, values in components.items()
            },
        )
    return meta, pools, windows, diagnostics


def replay_history(history, pools, settings, plan):
    sampler = SourceSampler(
        {c: len(p) for c, p in pools.items()},
        list(chroma.CORPORA),
        plan["seed"],
        plan["source_proportions"],
    )
    assert [r["update"] for r in history] == list(
        range(settings["check_every"], settings["updates"] + 1, settings["check_every"])
    )
    by_step = {r["update"]: r for r in history}
    exposure = {
        c: dict(examples=0, observed_frames=0, observed_seconds=0.0, unique_windows=0)
        for c in pools
    }
    seen, stream, available = {c: set() for c in pools}, hashlib.sha256(), np.zeros((2, 2))
    observed = human = 0.0
    best, best_step = None, 0
    for step in range(1, settings["updates"] + 1):
        draws = sampler.draw(settings["global_batch"])
        stream.update(json.dumps(draws, separators=(",", ":")).encode())
        rows = [pools[c][i] for c, i in draws]
        for (c, i), (w, _, _) in zip(draws, rows, strict=True):
            exposure[c]["examples"] += 1
            exposure[c]["observed_frames"] += int((w > 0).sum())
            exposure[c]["observed_seconds"] += float(torch.from_numpy(w).sum())
            seen[c].add(i)
            exposure[c]["unique_windows"] = len(seen[c])
        w, h, valid = [torch.from_numpy(np.stack(parts)) for parts in zip(*rows)]
        observed += float(w.sum())
        human += float((w * h).sum())
        for start in range(0, len(rows), settings["microbatch"]):
            stop = start + settings["microbatch"]
            available += (valid[start:stop] * w[start:stop, None, None, :]).sum((0, 3)).numpy()
        if step not in by_step:
            continue
        row = by_step[step]
        same(row["exposure"], exposure)
        assert row["sampled_sha256"] == stream.hexdigest()
        close(row["learning_rate"], learning_rate(plan["learning_rate"], step, settings["updates"]))
        close(row["observed_seconds"], observed, 1e-3)
        close(row["human_seconds"], human, 1e-3)
        np.testing.assert_allclose(
            row["teacher_component_seconds"], available, rtol=3e-6, atol=0.05
        )
        assert all(np.isfinite(row[k]) and row[k] >= 0 for k in ("human_loss", "auxiliary_loss"))
        assert np.isfinite(row["selection"]) and 0 <= row["selection"] <= 1
        improved = best is None or row["selection"] > best
        if improved:
            best, best_step = row["selection"], step
        assert row["selected"] == improved and row["best_update"] == best_step
        observed = human = 0.0
    return dict(
        selected_update=best_step,
        selected_value=best,
        exposure=exposure,
        sampled_sha256=stream.hexdigest(),
    )


def decision(results, screen):
    contrasts = {}
    for other in ("human", "F", "E"):
        delta = {
            c: 100
            * (
                results["FE"]["selected"][c]["metrics"]["tetrads"]["score"]
                - results[other]["selected"][c]["metrics"]["tetrads"]["score"]
            )
            for c in chroma.CORPORA
        }
        timing = 100 * (
            results["FE"]["selected"]["billboard"]["boundary"]["f1"]
            - results[other]["selected"]["billboard"]["boundary"]["f1"]
        )
        passed = (
            delta["billboard"] >= screen["billboard_gain_points"]
            and min(delta[c] for c in ("guitarset", "swd"))
            >= -screen["maximum_transfer_drop_points"]
            and timing >= -screen["maximum_boundary_f1_drop_points"]
        )
        contrasts[other] = dict(
            tetrads_delta_points=delta,
            billboard_boundary_f1_delta_points=timing,
            screen_pass=passed,
        )
    return contrasts


def verify(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve completed audit; choose a fresh output")
    torch.set_num_threads(4)
    plan = load_plan()
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        endpoints={},
        weights={},
        targets={},
        comparisons={},
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Deterministic artifact/protocol verification and raw-reference saved-decision rescoring; no training, reselection or numerical model-forward replay.",
        external_cross_family_review="REVIEW_UNAVAILABLE: no different-family reviewer backend exposed; executor checks are not an external acquittal.",
    )
    with zipfile.ZipFile(results) as archive, zipfile.ZipFile(
        checkpoints
    ) as weights, zipfile.ZipFile(plan["teachers"]["results"]) as originals:
        root = safe_members(archive)
        assert safe_members(weights) == root
        get = lambda name: json.loads(archive.read(root + name))
        manifest = get("export_manifest.json")
        assert set(archive.namelist()) == {root + n for n in manifest} | {
            root + "export_manifest.json"
        }
        for name, sha in manifest.items():
            assert hashlib.sha256(archive.read(root + name)).hexdigest() == sha, name
        assert set(weights.namelist()) == {root + f"full/{c}/train/best.pt" for c in CONDITIONS}
        assert checksum(Path(plan["teachers"]["results"])) == plan["teachers"]["results_sha256"]
        original_root = plan["teachers"]["root"] + "/"
        assert (
            hashlib.sha256(originals.read(original_root + "export_manifest.json")).hexdigest()
            == plan["teachers"]["manifest_sha256"]
        )
        teachers = get("teachers/info.json")
        evidence = get("inputs/" + plan["teacher_evidence"])["teachers"]
        assert teachers["plan_sha256"] == manifest["inputs/" + PLAN.as_posix()]
        for name, sha in teachers["consumed"].items():
            assert hashlib.sha256(originals.read(original_root + name)).hexdigest() == sha
        for t, family in (("F", "btc"), ("E", "ted")):
            pin = evidence[t]
            assert all(teachers[t][k] == v for k, v in pin.items())
            stem = original_root + f"full/billboard/{family}/train/"
            original_run = json.loads(originals.read(stem + "run.json"))
            original_input = json.loads(originals.read(stem + "inputs.json"))
            assert (
                teachers[t]["model_config"] == original_run["identity"]["frontend"]["model_config"]
            )
            assert teachers[t]["normalization"] == original_input["normalization"]
        revision = get("full/human/train/run.json")["identity"]["revision"]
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
        for name in manifest:
            if name.startswith("inputs/") and name[7:] in pinned:
                assert archive.read(root + name).replace(b"\r\n", b"\n") == pinned[name[7:]], name
        assert get("inputs/" + PLAN.as_posix()) == plan
        report.update(
            revision=revision,
            result_members=len(manifest) + 1,
            checkpoint_members=4,
            source_files=len(code),
        )
        source_plan = get("inputs/" + plan["billboard_plan"])
        for mode, smoke in (("smoke", True), ("full", False)):
            banks, cache_hashes = {}, {}
            for corpus in chroma.CORPORA:
                cache = f"inputs/{source_plan['cache_root']}/{mode}/{corpus}/"
                metadata = get(cache + "metadata.json")
                assert metadata["status"] == "complete"
                assert metadata["identity"]["roles"] == chroma.roster(corpus, smoke)
                assert metadata["identity"]["sources"] == chroma.source_hashes(corpus)
                for path, sha in metadata["identity"]["source_sha256_lf"].items():
                    assert (
                        hashlib.sha256(
                            archive.read(root + "inputs/" + path).replace(b"\r\n", b"\n")
                        ).hexdigest()
                        == sha
                    )
                for name in ("references.json", "index.json", "audio.json"):
                    assert manifest[cache + name] == metadata["artifact_sha256"][name]
                    assert archive.read(root + cache + name) == originals.read(
                        original_root + cache + name
                    )
                refs = get(cache + "references.json")
                banks[corpus] = dict(
                    roles=metadata["identity"]["roles"],
                    references=refs,
                    index=get(cache + "index.json"),
                )
                cache_hashes[corpus] = manifest[cache + "metadata.json"]
            meta, pools, windows, target_diagnostics = window_statistics(
                archive, root, mode, banks, teachers, manifest
            )
            ident = meta["identity"]
            assert ident["plan_sha256"] == teachers["plan_sha256"] and ident["smoke"] == smoke
            assert ident["cache_metadata_sha256"] == cache_hashes
            for p, sha in ident["source_sha256_lf"].items():
                assert sha == code[p]
            report["targets"][mode] = dict(
                records=len(meta["records"]),
                elapsed_seconds=meta["elapsed_seconds"],
                corpora=target_diagnostics,
                frozen_states=meta["frozen_states_after"],
            )
            settings = dict(
                updates=2 if smoke else 2000,
                check_every=1 if smoke else 100,
                global_batch=4 if smoke else 16,
                microbatch=2 if smoke else 16,
            )
            summaries, histories, records = {}, {}, []
            for condition in CONDITIONS:
                stem = f"{mode}/{condition}/"
                profile, train = [get(stem + stage + "/run.json") for stage in ("profile", "train")]
                identity = train["identity"]
                assert profile["identity"] == identity
                assert (
                    identity["plan"] == plan
                    and identity["condition"] == condition
                    and identity["smoke"] == smoke
                )
                assert identity["plan_sha256"] == teachers["plan_sha256"]
                assert identity["effective"] == settings and identity["source_sha256_lf"] == code
                assert (
                    identity["revision"] == revision
                    and identity["cache_metadata_sha256"] == cache_hashes
                )
                assert (
                    identity["targets_metadata_sha256"] == manifest[mode + "/targets/metadata.json"]
                )
                assert identity["teacher_states"] == meta["frozen_states_after"]
                assert identity["device"] == ident["device"] and identity["device"]["type"] == (
                    "cpu" if smoke else "cuda"
                )
                cfg = identity["config"]
                assert cfg == dict(
                    seed=plan["seed"],
                    model=dict(teachers["F"]["model_config"], **plan["student"]),
                    training=dict(
                        learning_rate=1e-4, betas=[0.9, 0.98], eps=1e-9, weight_decay=0.0
                    ),
                )
                assert profile["initial_state_sha256"] == train["initial_state_sha256"]
                assert train["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                for stage, record in (("profile", profile), ("train", train)):
                    assert record["status"] == "complete" and record["kind"] == stage
                    prefix = stem + stage + "/"
                    assert {n[len(prefix) :] for n in manifest if n.startswith(prefix)} == {
                        n for n in record["artifact_sha256"] if not n.endswith(".pt")
                    } | {"run.json"}
                    for name, sha in record["artifact_sha256"].items():
                        if not name.endswith(".pt"):
                            assert manifest[prefix + name] == sha
                        elif not smoke and name == "best.pt":
                            assert (
                                hashlib.sha256(weights.read(root + prefix + name)).hexdigest()
                                == sha
                            )
                    assert record["parameter_count"] == 401578 and record["elapsed_seconds"] > 0
                    report["stages"][prefix.rstrip("/")] = {
                        k: record[k]
                        for k in ("elapsed_seconds", "peak_cuda_bytes", "parameter_count")
                    }
                inputs = get(stem + "train/inputs.json")
                assert inputs == get(stem + "profile/inputs.json")
                assert inputs == dict(
                    normalization=teachers["F"]["normalization"], train_windows=windows
                )
                metrics, history = get(stem + "train/metrics.json"), get(
                    stem + "train/history.json"
                )
                assert metrics["total_updates"] == settings["updates"]
                if condition == "human":
                    init, _ = initialize(cfg, "cpu")
                    report.setdefault("initialization_rebuild", {})[mode] = dict(
                        local_torch=torch.__version__,
                        run_torch=identity["torch"],
                        local_state_sha256=state_hash(init),
                        recorded_state_sha256=train["initial_state_sha256"],
                        exact_match=state_hash(init) == train["initial_state_sha256"],
                        scope="Diagnostic CPU rebuild across recorded runtimes; a mismatch is retained, not accepted as independent initialization replay.",
                    )
                    replay = replay_history(history, pools, settings, plan)
                    report.setdefault("paired_controls", {})[mode] = replay
                else:
                    assert records[0]["initial_state_sha256"] == train["initial_state_sha256"]
                    for row, other in zip(history, histories["human"], strict=True):
                        for k in (
                            "update",
                            "learning_rate",
                            "exposure",
                            "sampled_sha256",
                            "teacher_component_seconds",
                            "human_seconds",
                            "observed_seconds",
                        ):
                            same(row[k], other[k])
                best_row = max(history, key=lambda r: r["selection"])
                best = best_row["selection"]
                assert metrics["selected_update"] == best_row["update"]
                close(metrics["selected_value"], best)
                assert metrics["selected_state_sha256"] == best_row["state_sha256"]
                assert metrics["terminal_state_sha256"] == history[-1]["state_sha256"]
                same(metrics["exposure"], history[-1]["exposure"])
                same(metrics["teacher_component_seconds"], history[-1]["teacher_component_seconds"])
                running_best, running_update = None, 0
                for row in history:
                    improved = running_best is None or row["selection"] > running_best
                    if improved:
                        running_best, running_update = row["selection"], row["update"]
                    assert row["selected"] == improved and row["best_update"] == running_update
                    assert np.isfinite([row["human_loss"], row["auxiliary_loss"]]).all()
                    assert (
                        row["auxiliary_loss"] == 0
                        if condition == "human"
                        else row["auxiliary_loss"] > 0
                    )
                if not smoke:
                    saved = torch.load(
                        io.BytesIO(weights.read(root + stem + "train/best.pt")),
                        map_location="cpu",
                        weights_only=True,
                    )
                    assert set(saved) == {"state_dict", "update", "selection"}
                    assert saved["update"] == best_row["update"] and saved["selection"] == best
                    assert state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                    assert all(torch.isfinite(t).all() for t in saved["state_dict"].values())
                    model = BTCFrame(cfg["model"])
                    model.load_state_dict(saved["state_dict"], strict=True)
                    assert sum(p.numel() for p in model.parameters()) == 401578
                    report["weights"][condition] = dict(
                        update=saved["update"],
                        state_sha256=metrics["selected_state_sha256"],
                        finite=True,
                    )
                for endpoint in ("selected", "terminal"):
                    for corpus, bank in banks.items():
                        refs = {
                            rid: ref
                            for rid, ref in bank["references"].items()
                            if bank["roles"][rid] == "validation"
                        }
                        if smoke:
                            clipped = {}
                            for rid, ref in refs.items():
                                with np.load(
                                    io.BytesIO(
                                        archive.read(
                                            root
                                            + stem
                                            + "train/"
                                            + endpoint
                                            + "/"
                                            + corpus
                                            + "/"
                                            + rid
                                            + ".npz"
                                        )
                                    ),
                                    allow_pickle=False,
                                ) as geometry:
                                    # Match load_inputs' arithmetic exactly, including one-ULP
                                    # differences from multiplying 108 * DT. Only feature
                                    # timestamps set this smoke prefix, never predicted labels.
                                    end = min(ref["duration"], float(geometry["times"][-1]) + DT)
                                clipped[rid] = reference_prefix(ref, end)
                            refs = clipped
                        key = f"{mode}/{condition}/{endpoint}/{corpus}"
                        report["endpoints"][key] = audit_endpoint(
                            archive,
                            root + stem + "train/" + endpoint + "/" + corpus + "/",
                            refs,
                            metrics[endpoint][corpus],
                        )
                close(metrics["selected"]["billboard"]["metrics"]["tetrads"]["score"], best)
                summaries[condition], histories[condition] = metrics, history
                records.append(train)
                print("Verified", mode, condition, "selected", best_row["update"], flush=True)
            comparison = get(mode + "/comparison.json")
            assert comparison["plan"] == plan and comparison["smoke"] == smoke
            same(comparison["conditions"], summaries)
            contrasts = decision(summaries, plan["screen"])
            same(comparison["FE_minus"], contrasts)
            assert comparison["screen_pass"] == (
                not smoke and all(c["screen_pass"] for c in contrasts.values())
            )
            report["comparisons"][mode] = dict(
                FE_minus=contrasts, screen_pass=comparison["screen_pass"]
            )
            if not smoke:
                report["full_summary"] = {
                    c: dict(
                        selected_update=m["selected_update"],
                        selected={
                            s: dict(
                                tetrads=v["metrics"]["tetrads"]["score"],
                                root=v["metrics"]["root"]["score"],
                                boundary=v["boundary"],
                            )
                            for s, v in m["selected"].items()
                        },
                    )
                    for c, m in summaries.items()
                }
        report.update(
            status="verified_exported_evidence",
            independently_rescored_endpoints=len(report["endpoints"]),
            recording_endpoints=sum(e["recordings"] for e in report["endpoints"].values()),
        )
        report["limitations"] = [
            "One seed; reused development, not independent test.",
            "Local CPU initialization rebuild is reported separately; shared initial-state identities are checked across conditions but not claimed as independent bitwise reproduction when rebuild hashes differ.",
            "Teacher/component arrays and selected checkpoint identities verified; no numerical model-forward replay or optimizer replay.",
            "Raw features/audio and terminal/smoke weights omitted. Teacher before/after state records do not independently prove the whole GPU forward computation.",
            "Probability-based gold-event diagnostics cannot be recomputed from argmax-only exports and are not admitted as primary evidence.",
            "Train target precision is an in-sample diagnostic, not held-out teacher accuracy or calibrated confidence.",
            "External different-family reviewer unavailable; deterministic executor audit is not cross-model review.",
        ]
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/s1-hard-transfer-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/s1-hard-transfer-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/student/s1-hard-transfer/result-verification.json"),
    )
    args = parser.parse_args()
    verify(args.results, args.checkpoints, args.output)
