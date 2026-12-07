"""Frozen common-strict-prefix diagnosis on the original B15 cache, no training."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import torch

from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import teacher_forced
from acr.experiments.baselines.target_policy import Study
from acr.models.ted import load_author
from acr.training.btc import write_json
from acr.training.ted import state_hash
from probe_target_policy import continuation_positions
from verify_frontends import checksum


def run(experiment, output, smoke=False, fresh_run=False):
    if output.exists():
        raise FileExistsError("Preserve completed diagnosis")
    torch.set_num_threads(4)
    study = Study(Path("configs/baselines/ted-augmentation.json"), "strict", smoke)
    inputs = study.load_inputs(study.base_plan(), "ted", "mixture", smoke)
    rows = {c: [r for r in rs if r["tokens"] is not None] for c, rs in inputs["validation"].items()}
    expected = {"guitarset": 2, "swd": 2} if smoke else {"guitarset": 98, "swd": 64}
    assert {c: len(rs) for c, rs in rows.items()} == expected
    report = dict(
        protocol="b15-full-common-strict-prefix-v1",
        smoke=smoke,
        checkpoint_origin="fresh paired run" if fresh_run else "audited B15 imported checkpoints",
        training=False,
        reselection=False,
        models={},
        paired={},
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        feature_metadata_sha256={},
        scope="Common-eligible validation only; same original sealed features and strict prefixes. Conditional diagnosis, not free-running accuracy.",
    )
    for c in rows:
        meta = Path(study.base_plan()["sources"][c]["ted_cache"]) / "metadata.json"
        report["feature_metadata_sha256"][c] = checksum(meta)
    paired = {}
    audit = (
        read("reports/baselines/e-augmentation/target-policy-result.json")
        if not smoke and not fresh_run
        else None
    )
    records = {}
    for policy in ("strict", "backoff"):
        folder = experiment / policy / "train"
        record = read(folder / "run.json")
        assert record["status"] == "complete"
        assert record["identity"]["frontend"]["target_policy"] == policy
        assert record["identity"]["smoke"] == smoke
        source_inputs = read(folder / "inputs.json")
        assert source_inputs["validation_references"] == inputs["references"]
        assert source_inputs["metadata"] == inputs["metadata"]
        records[policy] = record
        checkpoint = folder / "best.pt"
        sha = checksum(checkpoint)
        assert sha == record["artifact_sha256"]["best.pt"]
        if audit:
            assert sha == audit["summaries"]["full"]["diagnostics"][policy]["checkpoint_sha256"]
        cfg = record["identity"]["frontend"]["model_config"]
        model = load_author(Path(study.plan["upstream"]), vocabulary_size=289).ChordTransformer(
            **cfg
        )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        before = state_hash(model)
        assert before == read(folder / "metrics.json")["selected_state_sha256"]
        measured = {}
        for c, rs in rows.items():
            predictions = {
                (r["recording"], r["crop"]): r for r in read(folder / "selected" / c / "crops.json")
            }
            measured[c] = teacher_forced(model, inputs["features"], rs, predictions)
            paired[policy, c] = continuation_positions(model, inputs["features"], rs)
            assert len(paired[policy, c]) == measured[c]["extras"]["continuation"]["tokens"]
            print("Probed", policy, c, len(rs), "crops", flush=True)
        assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
        report["models"][policy] = dict(
            checkpoint_sha256=sha,
            state_unchanged=True,
            measured=measured,
            run_manifest_sha256=checksum(folder / "run.json"),
            revision=record["identity"]["revision"],
        )
    assert records["strict"]["initial_state_sha256"] == records["backoff"]["initial_state_sha256"]
    for key in ("train_slots", "selection_slots"):
        assert (
            records["strict"]["identity"]["frontend"][key]
            == records["backoff"]["identity"]["frontend"][key]
        )
    for c in rows:
        a, b = paired["strict", c], paired["backoff", c]
        assert set(a) == set(b)
        counts = Counter()
        for key in a:
            label = (
                "both_eos"
                if a[key]["eos"] and b[key]["eos"]
                else (
                    "strict_only_eos"
                    if a[key]["eos"]
                    else "backoff_only_eos" if b[key]["eos"] else "neither_eos"
                )
            )
            counts[label] += 1
            counts[("after_X/" if a[key]["previous_X"] else "after_non_X/") + label] += 1
        report["paired"][c] = dict(
            positions=len(a),
            counts=dict(counts),
            details={key: dict(strict=a[key], backoff=b[key]) for key in a},
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, required=True, help="Directory containing strict/ and backoff/"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--fresh-run",
        action="store_true",
        help="Bind checkpoints to a newly completed paired run, rather than historical B15 archive hashes",
    )
    args = parser.parse_args()
    run(args.experiment, args.output, args.smoke, args.fresh_run)
