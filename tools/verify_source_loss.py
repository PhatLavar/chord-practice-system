"""Audit B19 source-loss archives, recount metrics and optionally replay CPU crops."""

from collections import Counter
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data import teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import allowed_next, TOKEN_QUALITIES
from acr.data.guitarset.labels import map_symbol
from acr.data.multicorpus import read
from acr.evaluation.guitarset import timeline
from acr.evaluation.ted_unknown import phase, target_summary
from acr.experiments.baselines import mixture, source_loss
from acr.models.ted import greedy_tokens, load_author
from acr.training.ted import state_hash
from acr.vocabulary import COMPONENTS, QUALITIES
from verify_billboard_mixture import rescore
from verify_component_probe import check_aggregate
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest
from verify_teacher_recipes import audit_bank, history_check


def precision_check(z, prefix, references, expected):
    totals = {q: np.zeros(3) for q in QUALITIES}
    eligible = X = N = 0.0
    for rid, ref in references.items():
        rows = [s.split(maxsplit=2) for s in z.read(prefix + rid + ".lab").decode().splitlines()]
        estimated = np.array([[float(a), float(b)] for a, b, _ in rows])
        original, labels = timeline(
            ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
        )
        intervals, truth, predicted = mir_eval.util.merge_labeled_intervals(
            np.asarray(original), labels, estimated, [r[2] for r in rows]
        )
        lengths = np.diff(intervals).ravel()
        correct = mir_eval.chord.tetrads(truth, predicted)
        valid = correct >= 0
        eligible += float(lengths[valid].sum())
        X += sum(d for d, label in zip(lengths, predicted) if label == "X")
        N += sum(d for d, label in zip(lengths, predicted) if label == "N")
        quality = np.array([map_symbol(label)["quality"] for label in predicted])
        for q in QUALITIES:
            selected = quality == q
            scored = selected & valid
            totals[q] += [
                lengths[selected].sum(),
                lengths[scored].sum(),
                (lengths[scored] * correct[scored]).sum(),
            ]
    close(eligible, expected["eligible_reference_seconds"])
    close(X, expected["predicted_X_seconds"])
    close(N, expected["predicted_N_seconds"])
    for q, (predicted, scored, correct) in totals.items():
        actual = dict(
            predicted_seconds=predicted,
            scored_seconds=scored,
            correct_seconds=correct,
            unscorable_predicted_seconds=predicted - scored,
            precision=correct / scored if scored else None,
            coverage=scored / eligible if eligible else None,
        )
        for key, value in actual.items():
            close(value, expected["per_quality"][q][key])
    return expected


def check_probe(probe, selection, banks, checkpoints, get):
    assert probe["protocol"] == "b19-frozen-b18-event-probe-v1"
    assert not probe["training"] and not probe["reselection"]
    assert (
        probe["selection_sha256_lf"]
        == source_loss.load_plan(source_loss.PLAN)["component_selection_sha256_lf"]
    )
    features, checked, replayed = {}, 0, 0
    summaries = {}
    for condition in source_loss.CONDITIONS:
        model = probe["models"][condition]
        assert model["state_unchanged"] and model["checkpoint_sha256"] == checkpoints[condition]
        summaries[condition] = {}
        for corpus, spec in selection["corpora"].items():
            summaries[condition][corpus] = {}
            strict = paired_rows(banks[corpus]["index"], banks[corpus]["all_references"])["strict"]
            saved = get(f"full/{condition}/train/selected/{corpus}/crops.json")
            saved = {(r["recording"], r["crop"]): r for r in saved}
            for part in ("train", "validation"):
                targets = {(r["recording"], r["crop"]): r for r in strict[part]}
                expected = [
                    dict(r, cell=cell)
                    for cell, parts in spec["matched_cells"].items()
                    for r in parts[part]
                ]
                measured = model["measured"][corpus][part]
                events = measured["events"]
                assert [{k: v for k, v in r.items() if k != "measured"} for r in events] == expected
                for item in events:
                    key = item["recording"], item["crop"]
                    row = targets[key]
                    tokens, value = row["tokens"], item["measured"]
                    features[str((corpus, *key))] = part
                    assert (
                        hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                        == item["strict_tokens_sha256"]
                    )
                    for name in ("root", "quality"):
                        p = item[name + "_logit_position"]
                        result = value[name]
                        assert p == (1 if name == "root" else 2) + 3 * item["event"]
                        assert (
                            result["target"] == tokens[p + 1] and result["prefix_length"] == p + 1
                        )
                        assert result["prediction"] in allowed_next(
                            tokens[: p + 1], row["duration"], vocabulary_size=289
                        )
                        assert result["correct"] == (result["target"] == result["prediction"])
                        assert math.isfinite(result["target_ce"]) and result["target_ce"] >= 0
                    assert tokens[2 + 3 * item["event"]] == 257 + item["root"]
                    assert TOKEN_QUALITIES[tokens[3 + 3 * item["event"]] - 270] == item["quality"]
                    a, b = (
                        COMPONENTS[item["quality"]],
                        COMPONENTS[TOKEN_QUALITIES[value["quality"]["prediction"] - 270]],
                    )
                    assert value["triad_correct"] == (a[0] == b[0])
                    assert value["extension_correct"] == (a[1] == b[1])
                    assert value["joint_conditional_correct"] == (
                        value["root"]["correct"] and value["quality"]["correct"]
                    )
                    assert value["previous_X"] == (
                        item["event"] > 0 and tokens[3 * item["event"]] == 285
                    )
                    assert value["any_X_history"] == (285 in tokens[1 : 2 + 3 * item["event"]])
                    if part == "validation" and item["event"] == 0:
                        assert value["first_root_replay_matches"] == (
                            value["root"]["prediction"] == saved[key]["tokens"][2]
                        )
                        assert value["first_root_replay_matches"]
                        replayed += 1
                    checked += 1
                check_aggregate(events, measured["overall"])
                for key in ("root", "quality", "phase", "cell"):
                    assert set(measured["strata"][key]) == {str(r[key]) for r in events}
                    for label, group in measured["strata"][key].items():
                        check_aggregate([r for r in events if str(r[key]) == label], group)
                for previous in (False, True):
                    check_aggregate(
                        [r for r in events if r["measured"]["previous_X"] == previous],
                        measured["strata"]["previous_X"][str(previous)],
                    )
                summaries[condition][corpus][part] = measured["overall"]
    assert checked == 972 and replayed == 124
    assert set(probe["features"]) == set(features) and len(features) == 316
    for key, part in features.items():
        assert (
            probe["features"][key]["partition"] == part
            and len(probe["features"][key]["sha256"]) == 64
        )
    return dict(
        events=checked,
        feature_identities=len(features),
        saved_first_root_matches=replayed,
        summaries=summaries,
    )


def verify():
    output = Path("reports/baselines/e-augmentation/b19-result.json")
    if output.exists():
        raise FileExistsError("Preserve completed audit")
    results = Path("runs/imports/b19-e-source-loss-seed20261119-results.zip")
    checkpoints = results.with_name(results.stem + "-checkpoints.zip")
    torch.set_num_threads(4)
    report = dict(
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        endpoints={},
        diagnostics={},
        summaries={},
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        manifest = get("export_manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "export_manifest.json"}
        for path, expected in manifest.items():
            assert hashlib.sha256(z.read(root + path)).hexdigest() == expected
        assert set(weights.namelist()) == {
            root + f"full/{c}/train/best.pt" for c in source_loss.CONDITIONS
        }
        revision = get("full/pooled_tokens/train/run.json")["identity"]["revision"]
        report["revision"] = revision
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
        for path, expected in sources.items():
            assert (
                hashlib.sha256(z.read(root + "inputs/" + path).replace(b"\r\n", b"\n")).hexdigest()
                == expected
            )
        for path in (
            "configs/baselines/e-source-loss.json",
            "notebooks/baselines/b19_e_source_loss.ipynb",
            "tests/test_source_loss.py",
            "tools/probe_components.py",
            "tools/probe_source_loss.py",
        ):
            assert z.read(root + "inputs/" + path).replace(
                b"\r\n", b"\n"
            ) == subprocess.check_output(["git", "show", revision + ":" + path]).replace(
                b"\r\n", b"\n"
            )
        loss_plan = get("inputs/configs/baselines/e-source-loss.json")
        assert loss_plan == source_loss.load_plan(source_loss.PLAN)
        plan = get("inputs/configs/baselines/ted-augmentation.json")
        selection_bytes = z.read(root + "inputs/" + loss_plan["component_selection"])
        assert (
            hashlib.sha256(selection_bytes).hexdigest()
            == loss_plan["component_selection_sha256_lf"]
        )
        selection = json.loads(selection_bytes)
        assert selection == read(loss_plan["component_selection"])
        full_banks, selected_hashes = {}, {}
        for mode, smoke in (("smoke", True), ("full", False)):
            banks = {c: audit_bank(get, manifest, plan, c, smoke, sources) for c in data.CORPORA}
            paired = {
                c: paired_rows(b["index"], b["all_references"])["backoff"] for c, b in banks.items()
            }
            summary = get(mode + "-summary.json")
            assert summary["plan"] == loss_plan and summary["smoke"] == smoke
            records, histories, snapshots = [], [], []
            for condition in source_loss.CONDITIONS:
                stem = f"{mode}/{condition}/"
                train, profile = (get(stem + s + "/run.json") for s in ("train", "profile"))
                identity = train["identity"]
                assert identity == profile["identity"]
                assert identity["revision"] == revision and identity["source_sha256_lf"] == sources
                base = source_loss.Study(source_loss.PLAN, condition, smoke).base_plan()
                assert identity["plan"] == base
                cfg, settings = mixture.effective(base, "ted", "mixture", smoke)
                assert identity["effective"] == settings
                assert train["initial_state_sha256"] == profile["initial_state_sha256"]
                assert train["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                for stage, record in (("profile", profile), ("train", train)):
                    assert record["status"] == "complete" and record["kind"] == stage
                    expected_files = {
                        stem + stage + "/" + p
                        for p in record["artifact_sha256"]
                        if not p.endswith(".pt")
                    } | {stem + stage + "/run.json"}
                    assert {
                        p for p in manifest if p.startswith(stem + stage + "/")
                    } == expected_files
                    for p, expected in record["artifact_sha256"].items():
                        if not p.endswith(".pt"):
                            assert manifest[stem + stage + "/" + p] == expected
                    report["stages"][stem + stage] = {
                        k: record[k] for k in ("elapsed_seconds", "peak_cuda_bytes")
                    }
                inputs = get(stem + "train/inputs.json")
                assert (
                    inputs == get(stem + "profile/inputs.json") and inputs["normalization"] is None
                )
                for c, bank in banks.items():
                    declared = identity["frontend"]
                    assert (
                        declared["target_policy"] == "backoff"
                        and declared["loss_condition"] == condition
                    )
                    assert (
                        declared["loss_plan_sha256"]
                        == manifest["inputs/configs/baselines/e-source-loss.json"]
                    )
                    assert declared["model_config"] == dict(cfg["model"], d_src_enc=24)
                    assert declared["training_targets"][c] == target_summary(paired[c]["train"])
                    assert declared["train_slots"][c] == [
                        [r["recording"], r["crop"]] for r in paired[c]["train"]
                    ]
                    assert declared["selection_slots"][c] == [
                        [r["recording"], r["crop"]]
                        for r in paired[c]["validation"]
                        if r["tokens"] is not None
                    ]
                    assert inputs["validation_references"][c] == bank["references"]
                    assert inputs["metadata"][c] == bank["metadata"]
                metrics, history = get(stem + "train/metrics.json"), get(
                    stem + "train/history.json"
                )
                assert metrics == summary["conditions"][condition]
                step, value = history_check(
                    history, settings, cfg, {c: paired[c]["train"] for c in banks}
                )
                assert (
                    metrics["selected_update"] == step
                    and metrics["total_updates"] == settings["updates"]
                )
                close(metrics["selected_value"], value)
                for row in history:
                    assert math.isfinite(row["training_loss"]) and row["training_loss"] >= 0
                    assert ("training_objective" in row) == (condition == "source_mean")
                    if condition == "source_mean":
                        assert (
                            math.isfinite(row["training_objective"])
                            and row["training_objective"] >= 0
                        )
                if not smoke:
                    payload = weights.read(root + stem + "train/best.pt")
                    selected_hashes[condition] = hashlib.sha256(payload).hexdigest()
                    assert selected_hashes[condition] == train["artifact_sha256"]["best.pt"]
                    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    assert (
                        saved["update"] == step
                        and state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                    )
                    close(saved["selection"], value)
                for endpoint in ("selected", "terminal"):
                    for c, bank in banks.items():
                        report["endpoints"][stem + endpoint + "/" + c] = rescore(
                            z,
                            root + stem + f"train/{endpoint}/{c}/",
                            "ted",
                            bank["references"],
                            metrics[endpoint][c],
                            paired[c]["validation"],
                        )
                diagnostic = get(stem + "fixed-evaluation.json")
                assert diagnostic == summary["diagnostics"][condition]
                assert diagnostic["state_unchanged"]
                assert diagnostic["identity"] == dict(
                    checkpoint=train["artifact_sha256"]["best.pt"],
                    run=manifest[stem + "train/run.json"],
                    source=manifest["inputs/src/acr/experiments/baselines/source_loss.py"],
                )
                for c in data.CORPORA:
                    tf = diagnostic["conditional_validation"][c]
                    for part in ("train", "validation"):
                        rows = [r for r in paired[c][part] if r["tokens"] is not None]
                        ce = diagnostic["ordinary_token_ce"][c][part]
                        assert (
                            ce["tokens"] == sum(len(r["tokens"]) - 1 for r in rows)
                            and ce["updates"] == 0
                        )
                        assert math.isfinite(ce["loss"]) and ce["loss"] >= 0
                    targets = [r for r in paired[c]["validation"] if r["tokens"] is not None]
                    counts = Counter(
                        phase(i, t) for row in targets for i, t in enumerate(row["tokens"][1:])
                    )
                    assert tf["crops"] == len(targets) and tf["tokens"] == sum(counts.values())
                    for name, count in counts.items():
                        group = tf["groups"][name]
                        assert group["tokens"] == count and 0 <= group["grammar_correct"] <= count
                        close(group["ce"], group["ce_sum"] / count)
                        close(group["grammar_accuracy"], group["grammar_correct"] / count)
                    close(tf["ce"], sum(g["ce_sum"] for g in tf["groups"].values()) / tf["tokens"])
                    close(tf["ce"], diagnostic["ordinary_token_ce"][c]["validation"]["loss"], 1e-6)
                    close(tf["ce"], history[-1]["per_corpus_selection"][c], 1e-6)
                    assert tf["replay"] == dict(
                        first_root_replay_checked=len(targets), first_root_replay_mismatches=0
                    )
                    precision_check(
                        z,
                        root + stem + f"train/selected/{c}/",
                        banks[c]["references"],
                        diagnostic["quality_precision"][c],
                    )
                report["diagnostics"][mode + "/" + condition] = diagnostic
                records.append(train)
                histories.append(history)
                snapshots.append(inputs)
                print("Verified", mode, condition, "selected", step, flush=True)
            assert records[0]["initial_state_sha256"] == records[1]["initial_state_sha256"]
            assert snapshots[0] == snapshots[1]
            for a, b in zip(*histories, strict=True):
                for key in ("sampled_sha256", "exposure", "learning_rate", "update"):
                    assert a[key] == b[key]
            deltas = {
                c: summary["conditions"]["source_mean"]["selected"][c]["metrics"]["tetrads"][
                    "score"
                ]
                - summary["conditions"]["pooled_tokens"]["selected"][c]["metrics"]["tetrads"][
                    "score"
                ]
                for c in data.CORPORA
            }
            for c, v in deltas.items():
                close(summary["selected_tetrads_delta_points"][c], 100 * v)
            assert summary["screen_pass"] == (
                sum(deltas.values()) / 2 >= 0.01 and min(deltas.values()) >= -1e-6
            )
            assert all(summary["matched"].values())
            report["summaries"][mode] = summary
            if not smoke:
                full_banks = banks
        probe = get("matched-components.json")
        assert probe["selection_sha256"] == hashlib.sha256(selection_bytes).hexdigest()
        report["component_probe"] = check_probe(probe, selection, full_banks, selected_hashes, get)
        prior = read("reports/baselines/e-augmentation/b16-result.json")
        control = report["summaries"]["full"]["conditions"]["pooled_tokens"]
        old = prior["summaries"]["full"]["conditions"]["backoff"]
        report["control_reproduces_b16_state"] = (
            control["selected_state_sha256"] == old["selected_state_sha256"]
        )
    report.update(
        status="passed",
        independent_endpoints=len(report["endpoints"]),
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        limitations=[
            "No full training/logit/feature-array replay; fixed CE numeric values are source-bound and internally recounted, not all independently forwarded.",
            "Conditional quality sees gold roots; reused development events/crops are correlated and one seed is not significance evidence.",
        ],
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        "Verified",
        report["independent_endpoints"],
        "recognition endpoints and 972 component events",
    )


def replay():
    """Replay predefined smoke validation IDs against the new full selected models."""
    from probe_components import probe_event

    output = Path("reports/baselines/e-augmentation/b19-replay.json")
    if output.exists():
        raise FileExistsError("Preserve completed replay")
    audit = read("reports/baselines/e-augmentation/b19-result.json")
    results = Path("runs/imports/b19-e-source-loss-seed20261119-results.zip")
    checkpoints = results.with_name(results.stem + "-checkpoints.zip")
    assert audit["status"] == "passed" and checksum(results) == audit["results_sha256"]
    assert checksum(checkpoints) == audit["checkpoints_sha256"]
    torch.set_num_threads(4)
    report = dict(
        results_sha256=audit["results_sha256"],
        checkpoints_sha256=audit["checkpoints_sha256"],
        scope="Predefined smoke validation IDs with matching waveform hashes, crop zero; frozen full weights, no optimization/reselection. Exclude mismatched local waveforms explicitly.",
        runtime=dict(torch=torch.__version__, numpy=np.__version__),
        features={},
        models={},
        excluded_local_waveforms=[],
    )
    arrays = {}
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        probe = get("matched-components.json")
        for c in data.CORPORA:
            local = Path("data/processed/b19-local-smoke") / c
            meta, index = read(local / "metadata.json"), read(local / "index.json")
            assert meta["status"] == "complete" and meta["identity"]["smoke"]
            prefix = f"inputs/data/processed/e-augmentation/full/{c}/"
            remote = get(prefix + "metadata.json")
            for key in ("raw_sources", "source_sha256_lf"):
                assert meta["identity"][key] == remote["identity"][key]
            full = {
                (r["recording"], r["crop"]): r
                for r in get(prefix + "index.json")
                if r["partition"] == "validation"
            }
            assert checksum(local / "index.json") == meta["artifact_sha256"]["index.json"]
            for row in index:
                if row["partition"] != "validation":
                    continue
                rid, crop = row["recording"], row["crop"]
                assert row["view"] == "control" and crop == 0
                for key in ("tokens", "start", "duration", "observed_duration"):
                    assert row[key] == full[rid, crop][key]
                if row["waveform_sha256"] != full[rid, crop]["waveform_sha256"]:
                    report["excluded_local_waveforms"].append(
                        dict(
                            corpus=c,
                            recording=rid,
                            local_sha256=row["waveform_sha256"],
                            exported_sha256=full[rid, crop]["waveform_sha256"],
                            reason="Local preprocessing output differs despite matching raw-source/geometry identity; do not substitute as byte-identical input.",
                        )
                    )
                    continue
                path = local / (rid + ".npz")
                assert checksum(path) == meta["artifact_sha256"][rid + ".npz"]
                with np.load(path, allow_pickle=False) as stored:
                    feature = stored[str(row["feature"]) + "_chroma"].copy()
                assert feature.shape == (257, 24) and np.isfinite(feature).all()
                arrays[c, rid, crop] = feature, row
                fingerprint = hashlib.sha256(feature.tobytes()).hexdigest()
                original = probe["features"].get(str((c, rid, crop)))
                report["features"][str((c, rid, crop))] = dict(
                    sha256=fingerprint,
                    waveform_sha256=row["waveform_sha256"],
                    matches_exported_feature_sha256=(
                        None if original is None else fingerprint == original["sha256"]
                    ),
                )
        assert len(arrays) == 2 and all(c == "guitarset" for c, _, _ in arrays)
        for condition in source_loss.CONDITIONS:
            stem = f"full/{condition}/train/"
            record = get(stem + "run.json")
            author = load_author(Path("runs/external/ACR_seq2seq"), vocabulary_size=289)
            model = author.ChordTransformer(**record["identity"]["frontend"]["model_config"])
            saved = torch.load(
                io.BytesIO(weights.read(root + stem + "best.pt")),
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            before = state_hash(model)
            assert before == get(stem + "metrics.json")["selected_state_sha256"]
            samples = []
            for (c, rid, crop), (feature, row) in arrays.items():
                expected = next(
                    r
                    for r in get(stem + f"selected/{c}/crops.json")
                    if r["recording"] == rid and r["crop"] == crop
                )
                actual = greedy_tokens(
                    model,
                    torch.from_numpy(feature).unsqueeze(0),
                    row["duration"],
                    vocabulary_size=289,
                )
                assert (
                    actual["tokens"] == expected["tokens"]
                    and actual["forced_stop"] == expected["forced_stop"]
                )
                events = [
                    r
                    for r in probe["models"][condition]["measured"][c]["validation"]["events"]
                    if r["recording"] == rid and r["crop"] == crop
                ]
                for item in events:
                    value = probe_event(model, feature, row["tokens"], item, row["duration"], "cpu")
                    for name in ("root", "quality"):
                        assert value[name]["prediction"] == item["measured"][name]["prediction"]
                        close(value[name]["target_ce"], item["measured"][name]["target_ce"], 1e-4)
                samples.append(
                    dict(
                        corpus=c,
                        recording=rid,
                        crop=crop,
                        exact_sequence=True,
                        component_events=len(events),
                        tokens=len(actual["tokens"]),
                    )
                )
            assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
            report["models"][condition] = dict(
                state_sha256=before, state_unchanged=True, samples=samples
            )
            print("Replayed", condition, len(samples), "exact sequences", flush=True)
    report.update(
        status="passed",
        sequence_replays=sum(len(m["samples"]) for m in report["models"].values()),
        component_event_replays=sum(
            r["component_events"] for m in report["models"].values() for r in m["samples"]
        ),
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        limitations=[
            "Small predetermined CPU compatibility sample; no full forward replay or performance re-estimation.",
            "Local runtime differs from Kaggle GPU; only overlapping feature hashes certify exported feature bytes.",
            "Both SWD local waveform hashes differ; no SWD numerical replay is claimed. Recognition/target/aggregate auditing remains separate evidence.",
        ],
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    replay() if args.replay else verify()
