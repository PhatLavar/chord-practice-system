"""Independently audit and rescore the B15 strict/backoff exports; no training."""

import hashlib
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

import torch

from acr.data import teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import decode_events
from acr.evaluation.ted_unknown import target_summary
from acr.experiments.baselines import mixture, target_policy
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest
from verify_billboard_mixture import rescore
from verify_teacher_recipes import audit_bank, diagnostic_check, history_check


def verify(results=None, output=None):
    output = output or Path("reports/baselines/e-augmentation/target-policy-result.json")
    if output.exists():
        raise FileExistsError("Preserve completed audit")
    results = results or Path("runs/imports/b6-e-target-policy-seed20261119-results.zip")
    checkpoints = results.with_name(results.stem + "-checkpoints.zip")
    torch.set_num_threads(4)
    report = dict(
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        stages={},
        endpoints={},
        diagnostics={},
        summaries={},
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda path: json.loads(z.read(root + path))
        manifest = get("export_manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "export_manifest.json"}
        for path, sha in manifest.items():
            assert hashlib.sha256(z.read(root + path)).hexdigest() == sha
        assert set(weights.namelist()) == {
            root + f"full/{p}/train/best.pt" for p in ("strict", "backoff")
        }
        revision = get("full/strict/train/run.json")["identity"]["revision"]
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
        for path, sha in sources.items():
            assert (
                hashlib.sha256(z.read(root + "inputs/" + path).replace(b"\r\n", b"\n")).hexdigest()
                == sha
            )
        plan = get("inputs/configs/baselines/ted-augmentation.json")
        assert plan == data.load_plan()
        for mode, smoke in (("smoke", True), ("full", False)):
            banks = {c: audit_bank(get, manifest, plan, c, smoke, sources) for c in data.CORPORA}
            paired = {c: paired_rows(b["index"], b["all_references"]) for c, b in banks.items()}
            summary = get(mode + "-summary.json")
            records, histories = {}, {}
            for policy in ("strict", "backoff"):
                stem = f"{mode}/{policy}/"
                train = get(stem + "train/run.json")
                profile = get(stem + "profile/run.json")
                identity = train["identity"]
                assert identity == profile["identity"]
                assert identity["revision"] == revision and identity["source_sha256_lf"] == sources
                study = target_policy.Study(data.PLAN, policy, smoke)
                base = study.base_plan()
                assert identity["plan"] == base
                cfg, settings = mixture.effective(base, "ted", "mixture", smoke)
                assert identity["effective"] == settings
                assert train["initial_state_sha256"] == profile["initial_state_sha256"]
                assert train["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                for stage, record in (("profile", profile), ("train", train)):
                    assert record["status"] == "complete" and record["kind"] == stage
                    for path, sha in record["artifact_sha256"].items():
                        if not path.endswith(".pt"):
                            assert manifest[stem + stage + "/" + path] == sha
                    report["stages"][stem + stage] = {
                        k: record[k] for k in ("elapsed_seconds", "peak_cuda_bytes")
                    }
                inputs = get(stem + "train/inputs.json")
                assert inputs == get(stem + "profile/inputs.json")
                for c, bank in banks.items():
                    rows = paired[c][policy]
                    declared = identity["frontend"]
                    assert declared["target_policy"] == policy
                    assert declared["model_config"]["d_src_enc"] == 24
                    assert declared["training_targets"][c] == target_summary(rows["train"])
                    assert declared["train_slots"][c] == [
                        [r["recording"], r["crop"]] for r in rows["train"]
                    ]
                    assert declared["selection_slots"][c] == [
                        [r["recording"], r["crop"]]
                        for r in rows["validation"]
                        if r["tokens"] is not None
                    ]
                    assert inputs["validation_references"][c] == bank["references"]
                    assert inputs["metadata"][c] == bank["metadata"]
                metrics = get(stem + "train/metrics.json")
                assert metrics == summary["conditions"][policy]
                history = get(stem + "train/history.json")
                step, value = history_check(
                    history, settings, cfg, {c: paired[c][policy]["train"] for c in banks}
                )
                assert (
                    metrics["selected_update"] == step
                    and metrics["total_updates"] == settings["updates"]
                )
                close(metrics["selected_value"], value)
                if not smoke:
                    payload = weights.read(root + stem + "train/best.pt")
                    assert (
                        hashlib.sha256(payload).hexdigest() == train["artifact_sha256"]["best.pt"]
                    )
                    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    assert (
                        saved["update"] == step
                        and state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                    )
                    close(saved["selection"], value)
                measured = {}
                for endpoint in ("selected", "terminal"):
                    for c, bank in banks.items():
                        result = rescore(
                            z,
                            root + stem + f"train/{endpoint}/{c}/",
                            "ted",
                            bank["references"],
                            metrics[endpoint][c],
                            paired[c][policy]["validation"],
                        )
                        report["endpoints"][f"{mode}/{policy}/{endpoint}/{c}"] = result
                        if endpoint == "selected":
                            measured[c] = result
                diag = summary["diagnostics"][policy]
                assert diag["checkpoint_sha256"] == train["artifact_sha256"]["best.pt"]
                bridge = dict(corpora={})
                for c, d in diag["corpora"].items():
                    crops = get(stem + f"train/selected/{c}/crops.json")
                    single = sum(
                        len(e) == 1 and e[0][2] < 0
                        for r in crops
                        for e in [decode_events(r["tokens"], r["duration"], vocabulary_size=289)]
                    )
                    assert single == d["single_X_crops"]
                    bridge["corpora"][c] = dict(
                        d, generated_single_X_crops=single, reference_seconds=measured[c]["seconds"]
                    )
                report["diagnostics"][f"{mode}/{policy}"] = diagnostic_check(
                    bridge, {c: paired[c][policy] for c in banks}, measured
                )
                records[policy], histories[policy] = train, history
                print("Verified", mode, policy, step, flush=True)
            a, b = records["strict"], records["backoff"]
            assert a["initial_state_sha256"] == b["initial_state_sha256"]
            for key in ("train_slots", "selection_slots"):
                assert a["identity"]["frontend"][key] == b["identity"]["frontend"][key]
            assert [r["sampled_sha256"] for r in histories["strict"]] == [
                r["sampled_sha256"] for r in histories["backoff"]
            ]
            assert all(summary["matched"].values())
            report["summaries"][mode] = summary
        if root + "full-common-prefix.json" in z.namelist():
            common = get("full-common-prefix.json")
            assert common["protocol"] == "b15-full-common-strict-prefix-v1"
            assert not common["smoke"] and not common["training"] and not common["reselection"]
            script = subprocess.check_output(
                ["git", "show", revision + ":tools/probe_target_policy_full.py"]
            )
            assert (
                hashlib.sha256(script.replace(b"\r\n", b"\n")).hexdigest()
                == common["source_sha256_lf"]
            )
            for c, bank in banks.items():
                cache = data.cache_path(plan, c, False).as_posix()
                assert (
                    common["feature_metadata_sha256"][c]
                    == manifest["inputs/" + cache + "/metadata.json"]
                )
                expected_positions = {
                    f"{r['recording']}/{r['crop']}/{position}": r["tokens"][position] == 285
                    for r in paired[c]["strict"]["validation"]
                    if r["tokens"] is not None
                    for position in range(3, len(r["tokens"]) - 1, 3)
                    if r["tokens"][position + 1] != 287
                }
                detail = common["paired"][c]
                assert set(detail["details"]) == set(expected_positions)
                assert detail["positions"] == len(expected_positions)
                counts = Counter()
                for key, values in detail["details"].items():
                    a, b = values["strict"], values["backoff"]
                    assert a["previous_X"] == b["previous_X"] == expected_positions[key]
                    name = (
                        "both_eos"
                        if a["eos"] and b["eos"]
                        else (
                            "strict_only_eos"
                            if a["eos"]
                            else "backoff_only_eos" if b["eos"] else "neither_eos"
                        )
                    )
                    counts[name] += 1
                    counts[("after_X/" if a["previous_X"] else "after_non_X/") + name] += 1
                assert dict(counts) == detail["counts"]
                for policy in ("strict", "backoff"):
                    model = common["models"][policy]
                    assert model["state_unchanged"] and model["revision"] == revision
                    assert (
                        model["checkpoint_sha256"]
                        == summary["diagnostics"][policy]["checkpoint_sha256"]
                    )
                    assert model["run_manifest_sha256"] == manifest[f"full/{policy}/train/run.json"]
                    tf = model["measured"][c]
                    assert tf["crops"] == sum(
                        r["tokens"] is not None for r in paired[c]["strict"]["validation"]
                    )
                    assert tf["extras"]["continuation"]["tokens"] == len(expected_positions)
                    assert tf["extras"]["continuation"]["premature_eos_top1"] == sum(
                        v[policy]["eos"] for v in detail["details"].values()
                    )
                    if policy == "strict" or c == "swd":
                        close(
                            tf["ce"],
                            summary["diagnostics"][policy]["corpora"][c]["teacher_forced"]["ce"],
                            1e-6,
                        )
            report["common_prefix"] = common
    report.update(
        status="passed",
        independently_rescored_endpoints=len(report["endpoints"]),
        limitations=[
            "No local checkpoint forward or all-crop probability replay; diagnostic counts and binding checked.",
            "One seed on reused development pools; native-policy EOS targets differ, whereas any attached common-prefix report is checked on identical strict positions.",
        ],
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify(args.results, args.output)
