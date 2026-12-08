"""B21: matched frame-flat, span-flat and span-factor boundary-aware experiments."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from acr.data import chroma
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.data.segmental import positive_weight, targets
from acr.evaluation.segmental import evaluate
from acr.experiments.baselines import billboard, mixture
from acr.models.segmental import CONDITIONS, Encoder, Segmental
from acr.training import btc, ted

PLAN = Path("configs/baselines/e-segmental.json")


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b21-boundary-segmental-chroma-v1"
        or tuple(plan["conditions"]) != CONDITIONS
        or plan["seed"] != 20261119
        or plan["updates"] != 1800
        or plan["check_every"] != 100
        or plan["global_batch"] != 32
        or plan["microbatch"] != 4
        or plan["learning_rate"] != 1e-4
        or plan["boundary_loss_weight"] != 1
        or plan["threshold"] != 0.5
        or plan["peak_radius_frames"] != 1
        or plan["source_proportions"] != dict(guitarset=1, swd=1, billboard=2)
        or plan["screen"]
        != dict(
            tetrads_gain_points=1.0,
            maximum_transfer_drop_points=1.0,
            maximum_boundary_f1_drop_points=0.0,
        )
    ):
        raise ValueError("Expected the fixed B21 three-condition screen")
    billboard.load_plan(Path(plan["billboard_plan"]))
    return plan


def prepare(path, condition, device, smoke):
    plan = load_plan(path)
    if condition not in CONDITIONS:
        raise ValueError("Unknown B21 condition")
    study = billboard.Study(Path(plan["billboard_plan"]), smoke)
    base = study.base_plan()
    base.update(
        protocol=plan["protocol"],
        scope=plan["scope"],
        segmental=plan,
        selection_sources=["billboard"],
        frame_normalization="raw NNLS24; native per-frame encoder LayerNorm; no fitted scalar",
    )
    cfg, _ = mixture.effective(base, "ted", "billboard", smoke)
    cfg["model"]["d_src_enc"] = 24
    cfg["training"]["learning_rate"] = plan["learning_rate"]
    data = study.load_inputs(base, "ted", "billboard", smoke)
    data["targets"] = {
        row["feature"]: targets(data["features"], row)
        for rows in data["train"].values()
        for row in rows
    }
    balance = positive_weight(data["train"], data["targets"], plan["source_proportions"])
    settings = dict(
        updates=2 if smoke else plan["updates"],
        check_every=1 if smoke else plan["check_every"],
        global_batch=4 if smoke else plan["global_batch"],
        microbatch=2 if smoke else plan["microbatch"],
    )
    identity = mixture.experiment_identity(base, "ted", "billboard", device, smoke, settings)
    identity.update(
        condition=condition,
        model_config=cfg["model"],
        boundary_balance=balance,
        segmental_plan_sha256=digest(Path(path)),
        training_roster={
            c: [[r["recording"], r["crop"]] for r in rows] for c, rows in data["train"].items()
        },
    )
    return plan, cfg, data, settings, identity


def initialize(cfg, condition, device):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = Segmental(Encoder(cfg), cfg["model"]["d_emb_enc"], condition).to(device)
    t = cfg["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t["learning_rate"],
        betas=t["betas"],
        eps=t["eps"],
        weight_decay=t["weight_decay"],
    )
    # Head shapes consume different initialization draws; training dropout starts identically.
    torch.manual_seed(cfg["seed"] + 1000)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"] + 1000)
    return model, optimizer


def optimizer_step(model, optimizer, data, rows, device, microbatch, positive, boundary_weight):
    if not rows or microbatch < 1 or any(r["partition"] != "train" for r in rows):
        raise ValueError("Expected a nonempty train-only global batch")
    lengths = [len(data["targets"][r["feature"]]["labels"]) for r in rows]
    denominator, boundary_denominator = sum(lengths), sum(n - 1 for n in lengths)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    chord_sum = boundary_sum = 0.0
    pos_weight = torch.tensor(positive, device=device)
    for start in range(0, len(rows), microbatch):
        chunk = rows[start : start + microbatch]
        x = torch.from_numpy(np.stack([data["features"][r["feature"]] for r in chunk])).to(device)
        memory, boundary = model(x)
        chord_loss = memory.sum() * 0
        boundary_loss = memory.sum() * 0
        for i, row in enumerate(chunk):
            supervised = data["targets"][row["feature"]]
            y = torch.from_numpy(supervised["labels"]).to(device)
            logits = model.chord_logits(memory[i], supervised["spans"])
            chord_loss = chord_loss + F.cross_entropy(logits, y, reduction="sum")
            if len(y) > 1:
                truth = torch.from_numpy(supervised["boundary"][1:]).to(device)
                boundary_loss = boundary_loss + F.binary_cross_entropy_with_logits(
                    boundary[i, 1 : len(y)], truth, pos_weight=pos_weight, reduction="sum"
                )
        loss = chord_loss / denominator + boundary_weight * boundary_loss / max(
            1, boundary_denominator
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite B21 training loss")
        loss.backward()
        chord_sum += float(chord_loss.detach())
        boundary_sum += float(boundary_loss.detach())
    optimizer.step()
    return dict(
        chord_loss_sum=chord_sum,
        boundary_loss_sum=boundary_sum,
        frames=denominator,
        boundary_frames=boundary_denominator,
    )


def recognize(model, data, device, threshold, output, oracle=False):
    output.mkdir(parents=True, exist_ok=False)
    with mixture.observation(model, device):
        return {
            c: evaluate(
                model,
                data["features"],
                data["validation"][c],
                data["references"][c],
                device,
                threshold,
                output / c,
                oracle,
            )
            for c in chroma.CORPORA
        }


def run(path, condition, output, device, smoke=False, stage="train", profile=None):
    output = Path(output)
    if stage not in ("profile", "train"):
        raise ValueError("Expected profile or train stage")
    plan, cfg, data, settings, identity = prepare(path, condition, device, smoke)
    profile = Path(profile) if profile is not None else None
    if stage == "train":
        if profile is None:
            raise ValueError("Training requires a matching isolated profile")
        profile_record = mixture.complete(profile, identity, "profile")
    if output.exists():
        record = mixture.complete(output, identity, stage)
        if stage == "train" and record["profile_manifest_sha256"] != digest(profile / "run.json"):
            raise ValueError("Profile linkage changed")
        return record
    output.mkdir(parents=True)
    record = dict(status="running", kind=stage, identity=identity)
    btc.write_json(output / "run.json", record)
    btc.write_json(
        output / "inputs.json",
        dict(
            metadata=data["metadata"], validation_references=data["references"], normalization=None
        ),
    )
    started = time.perf_counter()
    try:
        model, optimizer = initialize(cfg, condition, device)
        record.update(
            initial_state_sha256=ted.state_hash(model),
            initial_encoder_sha256=ted.state_hash(model.encoder),
            initial_boundary_sha256=ted.state_hash(model.boundary),
            parameter_count=sum(p.numel() for p in model.parameters()),
        )
        if (
            stage == "train"
            and record["initial_state_sha256"] != profile_record["initial_state_sha256"]
        ):
            raise ValueError("Profile/training initialization differs")
        sampler = mixture.SourceSampler(
            {c: len(data["train"][c]) for c in chroma.CORPORA},
            list(chroma.CORPORA),
            plan["seed"],
            plan["source_proportions"],
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        positive = identity["boundary_balance"]["positive_weight"]
        if stage == "profile":
            longest = {
                c: max(
                    range(len(data["train"][c])),
                    key=lambda i: len(data["targets"][data["train"][c][i]["feature"]]["labels"]),
                )
                for c in chroma.CORPORA
            }
            rows = [data["train"][c][longest[c]] for c, _ in sampler.draw(settings["global_batch"])]
            record["profile"] = optimizer_step(
                model,
                optimizer,
                data,
                rows,
                device,
                settings["microbatch"],
                positive,
                plan["boundary_loss_weight"],
            )
        else:
            history, best, best_update = [], None, 0
            exposure = {c: dict(examples=0, frames=0, unique_examples=0) for c in chroma.CORPORA}
            seen = {c: set() for c in chroma.CORPORA}
            stream = hashlib.sha256()
            losses = dict(chord_loss_sum=0.0, boundary_loss_sum=0.0, frames=0, boundary_frames=0)
            record["profile_manifest_sha256"] = digest(profile / "run.json")
            for step in range(1, settings["updates"] + 1):
                lr = mixture.learning_rate(plan["learning_rate"], step, settings["updates"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                draws = sampler.draw(settings["global_batch"])
                stream.update(json.dumps(draws, separators=(",", ":")).encode())
                rows = [data["train"][c][i] for c, i in draws]
                for corpus, i in draws:
                    exposure[corpus]["examples"] += 1
                    exposure[corpus]["frames"] += len(
                        data["targets"][data["train"][corpus][i]["feature"]]["labels"]
                    )
                    seen[corpus].add(i)
                    exposure[corpus]["unique_examples"] = len(seen[corpus])
                measured = optimizer_step(
                    model,
                    optimizer,
                    data,
                    rows,
                    device,
                    settings["microbatch"],
                    positive,
                    plan["boundary_loss_weight"],
                )
                for key in losses:
                    losses[key] += measured[key]
                if step % settings["check_every"]:
                    continue
                with mixture.observation(model, device):
                    monitored = evaluate(
                        model,
                        data["features"],
                        data["validation"]["billboard"],
                        data["references"]["billboard"],
                        device,
                        plan["threshold"],
                    )
                value = monitored["metrics"]["tetrads"]["score"]
                if value is None or not np.isfinite(value):
                    raise ValueError("No finite operational Billboard selection metric")
                improved = best is None or value > best
                if improved:
                    best, best_update = value, step
                    torch.save(
                        dict(state_dict=model.state_dict(), update=step, selection=value),
                        output / "best.pt",
                    )
                row = dict(
                    update=step,
                    learning_rate=lr,
                    selection=value,
                    selected=improved,
                    best_update=best_update,
                    training_chord_ce=losses["chord_loss_sum"] / losses["frames"],
                    training_boundary_bce=losses["boundary_loss_sum"]
                    / max(1, losses["boundary_frames"]),
                    exposure=deepcopy(exposure),
                    sampled_sha256=stream.hexdigest(),
                    state_sha256=ted.state_hash(model),
                    selection_scope="operational Billboard Tetrads; no oracle",
                )
                history.append(row)
                btc.write_json(output / "history.json", history)
                print(json.dumps(dict(condition=condition, **row)), flush=True)
                losses = {k: 0 for k in losses}
            torch.save(
                dict(state_dict=model.state_dict(), update=settings["updates"]), output / "last.pt"
            )
            terminal_hash = ted.state_hash(model)
            terminal = recognize(model, data, device, plan["threshold"], output / "terminal")
            saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            selected = recognize(model, data, device, plan["threshold"], output / "selected")
            if selected["billboard"]["metrics"]["tetrads"]["score"] != best:
                raise ValueError("Selected state did not reproduce operational selection")
            oracle = (
                None
                if condition == "frame_flat"
                else recognize(model, data, device, plan["threshold"], output / "oracle", True)
            )
            btc.write_json(
                output / "metrics.json",
                dict(
                    selected=selected,
                    terminal=terminal,
                    oracle_selected=oracle,
                    selected_update=best_update,
                    selected_value=best,
                    total_updates=settings["updates"],
                    selected_state_sha256=ted.state_hash(model),
                    terminal_state_sha256=terminal_hash,
                    exposure=exposure,
                ),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        record.update(
            elapsed_seconds=time.perf_counter() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        btc.finish(output, record)
        return mixture.complete(output, identity, stage)
    except Exception as error:
        record.update(status="failed", error=str(error))
        btc.write_json(output / "run.json", record)
        raise


def admission(candidate, control, screen):
    deltas = {
        c: 100
        * (candidate[c]["metrics"]["tetrads"]["score"] - control[c]["metrics"]["tetrads"]["score"])
        for c in chroma.CORPORA
    }
    timing = 100 * (
        candidate["billboard"]["boundary"]["f1"] - control["billboard"]["boundary"]["f1"]
    )
    passed = (
        deltas["billboard"] >= screen["tetrads_gain_points"]
        and min(deltas[c] for c in ("guitarset", "swd")) >= -screen["maximum_transfer_drop_points"]
        and timing >= -screen["maximum_boundary_f1_drop_points"]
    )
    return dict(
        tetrads_delta_points=deltas, billboard_boundary_f1_delta_points=timing, screen_pass=passed
    )


def compare(root, path, device, smoke=False):
    root, plan = Path(root), load_plan(path)
    records, histories, snapshots, results = [], [], [], {}
    for condition in CONDITIONS:
        folder = root / condition
        if any(not (folder / s / "run.json").is_file() for s in ("profile", "train")):
            raise ValueError("Comparison never launches missing stages")
        for stage in ("profile", "train"):
            record = run(
                path,
                condition,
                folder / stage,
                device,
                smoke,
                stage,
                folder / "profile" if stage == "train" else None,
            )
        records.append(record)
        histories.append(read(folder / "train/history.json"))
        snapshots.append(read(folder / "train/inputs.json"))
        results[condition] = read(folder / "train/metrics.json")
    for key in ("initial_encoder_sha256", "initial_boundary_sha256"):
        if len({r[key] for r in records}) != 1:
            raise ValueError("Initial encoder/boundary weights differ across conditions")
    if records[0]["initial_state_sha256"] != records[1]["initial_state_sha256"]:
        raise ValueError("Flat conditions did not share initial head weights")
    if any(s != snapshots[0] for s in snapshots):
        raise ValueError("Ablation data differs")
    for rows in zip(*histories, strict=True):
        if any(
            any(
                r[k] != rows[0][k]
                for k in ("update", "learning_rate", "sampled_sha256", "exposure")
            )
            for r in rows
        ):
            raise ValueError("Ablation draw/exposure/schedule differs")
    comparisons = {
        name: admission(results[a]["selected"], results[b]["selected"], plan["screen"])
        for name, a, b in (
            ("pooling", "span_flat", "frame_flat"),
            ("factorization", "span_factor", "span_flat"),
            ("combined", "span_factor", "frame_flat"),
        )
    }
    candidate = "span_flat" if comparisons["pooling"]["screen_pass"] else None
    if comparisons["combined"]["screen_pass"] and (
        candidate is None or comparisons["factorization"]["screen_pass"]
    ):
        candidate = "span_factor"
    result = dict(
        plan=plan,
        smoke=smoke,
        conditions=results,
        comparisons=comparisons,
        candidate_for_confirmation=candidate,
        screen_pass=candidate is not None,
        scope="development screen only; oracle never selects; smoke has no performance meaning",
    )
    btc.write_json(root / "comparison.json", result)
    return result


def export(experiment, path, destination):
    experiment, destination = Path(experiment), Path(destination)
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    if (
        destination.exists()
        or weights.exists()
        or destination.resolve().is_relative_to(experiment.resolve())
    ):
        raise ValueError("Use fresh ZIP paths outside the experiment")
    plan = load_plan(path)
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        compare(experiment / mode, path, device, smoke)
    paths = {
        Path(path),
        Path(plan["billboard_plan"]),
        Path("pyproject.toml"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("reports/baselines/ted-source.json"),
        Path("src/acr/vendor/btc/LICENSE"),
        Path("src/acr/vendor/btc/UPSTREAM.json"),
        Path("docs/baselines/E_SEGMENTAL.md"),
        Path("docs/baselines/E_SEGMENTAL-VIE.md"),
        Path("notebooks/baselines/b21_e_segmental.ipynb"),
        Path("tests/test_segmental.py"),
    }
    paths.update(Path("src/acr").rglob("*.py"))
    old = billboard.Study(Path(plan["billboard_plan"])).base_plan()
    paths.update(Path(p) for p in read(plan["billboard_plan"])["split_sha256_lf"])
    paths.update(Path(old["study"][k]) for k in ("admission_config", "mixture_config"))
    for spec in old["sources"].values():
        paths.update(Path(v) for k, v in spec.items() if k.endswith("_config"))
        paths.add(Path(read(spec["btc_config"])["data_config"]))
    for smoke in (True, False):
        for corpus in chroma.CORPORA:
            paths.update(
                chroma.cache_path(read(plan["billboard_plan"]), corpus, smoke) / n
                for n in ("metadata.json", "references.json", "index.json", "audio.json")
            )
    for source in paths:
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Snapshot paths must remain repository-relative")
        target = experiment / "inputs" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if {
        p.relative_to(experiment / "inputs").as_posix()
        for p in (experiment / "inputs").rglob("*")
        if p.is_file()
    } != {p.as_posix() for p in paths}:
        raise ValueError("Unexpected input snapshot inventory")
    files = [
        p
        for p in sorted(experiment.rglob("*"))
        if p.is_file() and p.suffix != ".pt" and p.name != "export_manifest.json"
    ]
    if any(
        p.suffix not in (".json", ".csv", ".lab", ".py", ".md", ".ipynb", ".txt", ".toml")
        and p.name != "LICENSE"
        for p in files
    ):
        raise ValueError("Unexpected result artifact")
    btc.write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files + [experiment / "export_manifest.json"]:
            archive.write(file, file.relative_to(experiment.parent))
    with zipfile.ZipFile(weights, "w", zipfile.ZIP_DEFLATED) as archive:
        for condition in CONDITIONS:
            file = experiment / "full" / condition / "train/best.pt"
            archive.write(file, file.relative_to(experiment.parent))
    for file in (destination, weights):
        with zipfile.ZipFile(file) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP CRC failed")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.condition, args.output, args.device, args.smoke, args.stage, args.profile)
