"""Prespecified unknown-289 event screening, isolated profile and sealed exports."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import mir_eval
import numpy as np
import torch
from torch.nn import functional as F

from acr.data.guitarset.cqt import digest
from acr.data.guitarset.ted_cache import load_cache
from acr.evaluation.ted import evaluate
from acr.models.ted import load_author
from acr.training.btc import device_info, finish, validate_complete, write_json


def load_settings(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    t = cfg["training"]
    if (
        t["selection"] != "earliest strict minimum validation token cross entropy"
        or t["scheduler"]["name"] != "ReduceLROnPlateau"
    ):
        raise ValueError("Unsupported selection/scheduler policy")
    protocols = {
        "ted-unknown289-guitarset-screen-v1",
        "ted-unknown289-guitarset-budget300-v1",
        "ted-unknown289-swd-screen-v1",
    }
    if cfg["protocol"] not in protocols or cfg["model"]["n_labels"] != 289:
        raise ValueError("Expected the admitted TE-DS B1 protocol")
    if cfg["protocol"] == "ted-unknown289-guitarset-budget300-v1":
        baseline = json.loads(Path("configs/baselines/ted-b1-guitarset.json").read_text())
        control = json.loads(Path("reports/baselines/b1-ted-guitarset/control100.json").read_text())
        if baseline != control["identity"]["config"]:
            raise ValueError("Baseline config differs from the verified 100-epoch control")
        baseline["protocol"] = cfg["protocol"]
        baseline["training"]["max_epochs"] = 300
        baseline["diagnostics"] = dict(epochs=[100, 200, 300])
        if cfg != baseline:
            raise ValueError("Budget condition may change only epoch cap and declared monitoring")
    elif "diagnostics" in cfg:
        raise ValueError("Original B1 has no milestone monitoring")
    for key in ("global_batch", "microbatch", "max_epochs", "patience"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError("Invalid training setting: " + key)
    if (
        t["microbatch"] > t["global_batch"]
        or not math.isfinite(t["learning_rate"])
        or t["learning_rate"] <= 0
    ):
        raise ValueError("Invalid batch or learning rate")
    if cfg["vocabulary_size"] != 289 or not 5 <= cfg["inference"]["max_tokens"] <= 512:
        raise ValueError("Invalid vocabulary or decode budget")
    return cfg


def identity(cfg, cache, device, smoke):
    result = dict(
        config=cfg,
        cache_metadata_sha256=digest(cache / "metadata.json"),
        source_sha256_lf={
            p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path("src/acr").rglob("*.py"))
        },
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        numpy=np.__version__,
        mir_eval=mir_eval.__version__,
        python=sys.version,
        device=device_info(device),
        smoke=smoke,
        effective=dict(
            global_batch=5 if smoke else cfg["training"]["global_batch"],
            microbatch=2 if smoke else cfg["training"]["microbatch"],
            max_epochs=2 if smoke else cfg["training"]["max_epochs"],
            max_tokens=8 if smoke else cfg["inference"]["max_tokens"],
        ),
    )
    if "diagnostics" in cfg:
        result["control100_sha256"] = digest(
            Path("reports/baselines/b1-ted-guitarset/control100.json")
        )
        result["effective"]["milestone_epochs"] = [1, 2] if smoke else cfg["diagnostics"]["epochs"]
    return result


def complete(output, expected, kind):
    record = validate_complete(output, expected, kind)
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    if actual != set(record["artifact_sha256"]) | {"run.json"}:
        raise ValueError("Completed TE-DS artifact inventory changed")
    return record


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize(cfg, device):
    author = load_author(Path(cfg["upstream"]), vocabulary_size=289)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = author.ChordTransformer(**cfg["model"]).to(device)
    t = cfg["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t["learning_rate"],
        betas=t["betas"],
        eps=t["eps"],
        weight_decay=t["weight_decay"],
    )
    return model, optimizer


def batch(features, rows, device):
    x = torch.from_numpy(np.stack([features[row["feature"]] for row in rows])).to(device)
    tokens = torch.full(
        (len(rows), max(len(row["tokens"]) for row in rows)), 288, dtype=torch.long, device=device
    )
    for i, row in enumerate(rows):
        tokens[i, : len(row["tokens"])] = torch.tensor(row["tokens"], device=device)
    return x, tokens


def token_loss(
    model,
    features,
    rows,
    device,
    microbatch,
    optimizer=None,
    global_batch=None,
    source_weights=None,
):
    training = optimizer is not None
    if source_weights is not None:
        if (
            not training
            or not source_weights
            or any(not math.isfinite(w) or w <= 0 for w in source_weights.values())
            or not math.isclose(sum(source_weights.values()), 1.0)
            or any(row.get("source") not in source_weights for row in rows)
        ):
            raise ValueError(
                "Source-normalized training needs positive unit-sum weights and tagged rows"
            )
    model.train(training)
    total_loss = total_tokens = updates = 0
    total_objective = 0.0
    group_size = global_batch if training else microbatch
    with torch.set_grad_enabled(training):
        for start in range(0, len(rows), group_size):
            group = rows[start : start + group_size]
            denominator = sum(len(row["tokens"]) - 1 for row in group)
            if source_weights is not None:
                source_tokens = {
                    c: sum(len(r["tokens"]) - 1 for r in group if r["source"] == c)
                    for c in source_weights
                }
                if any(n <= 0 for n in source_tokens.values()):
                    raise ValueError("Each global batch must contain every weighted source")
            if training:
                optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), microbatch):
                chunk = group[offset : offset + microbatch]
                x, tokens = batch(features, chunk, device)
                logits = model(spec_seq=x, dec_seq=tokens[:, :-1])["logits"]
                if source_weights is None:
                    loss = F.cross_entropy(
                        logits.flatten(0, 1),
                        tokens[:, 1:].flatten(),
                        ignore_index=288,
                        reduction="sum",
                    )
                    objective = loss / denominator
                else:
                    per_row = (
                        F.cross_entropy(
                            logits.flatten(0, 1),
                            tokens[:, 1:].flatten(),
                            ignore_index=288,
                            reduction="none",
                        )
                        .reshape(len(chunk), -1)
                        .sum(1)
                    )
                    loss = per_row.sum()
                    scales = per_row.new_tensor(
                        [source_weights[r["source"]] / source_tokens[r["source"]] for r in chunk]
                    )
                    objective = (per_row * scales).sum()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite token loss")
                total_loss += float(loss.detach())
                total_tokens += int((tokens[:, 1:] != 288).sum())
                if training:
                    objective.backward()
                    total_objective += float(objective.detach())
            if training:
                if any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in model.parameters()
                ):
                    raise ValueError("Nonfinite gradient")
                optimizer.step()
                updates += 1
    if not total_tokens:
        raise ValueError("No supervised tokens")
    result = dict(loss=total_loss / total_tokens, tokens=total_tokens, updates=updates)
    if source_weights is not None:
        result["objective"] = total_objective / updates
    return result


def milestone(model, features, train, index, references, device, output, epoch, updates, effective):
    """Observe current weights without changing training weights, mode or RNG streams."""
    previous_mode = model.training
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if device == "cuda" else None,
    )
    before = state_hash(model)
    started = time.perf_counter()
    output.mkdir(parents=True)
    try:
        clean_train = token_loss(model, features, train, device, effective["microbatch"])
        recognition = evaluate(
            model,
            features,
            index,
            references,
            device,
            output / "validation",
            max_tokens=effective["max_tokens"],
        )
        if state_hash(model) != before:
            raise ValueError("Milestone observation changed model state")
        torch.save(
            dict(state_dict=model.state_dict(), epoch=epoch, updates=updates), output / "model.pt"
        )
        if device == "cuda":
            torch.cuda.synchronize()
        result = dict(
            epoch=epoch,
            optimizer_updates=updates,
            state_sha256=before,
            clean_training_token_ce=clean_train,
            validation=recognition,
            elapsed_seconds=time.perf_counter() - started,
            scope="Current epoch, not CE-selected weights; diagnostics never select or tune training.",
        )
        write_json(output / "metrics.json", result)
        return result
    finally:
        model.train(previous_mode)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])


def run(cfg, cache, output, device, smoke, stage, profile=None):
    if stage not in ("profile", "train"):
        raise ValueError("Expected profile or train stage")
    if cfg["protocol"] == "ted-unknown289-swd-screen-v1":
        from acr.data.swd_cache import load_cache as load_swd

        features, index, references, _ = load_swd(cache, cfg, smoke)
    else:
        features, index, references, _ = load_cache(cache, cfg, smoke)
    expected = identity(cfg, cache, device, smoke)
    if stage == "train":
        if profile is None:
            raise ValueError("A matching isolated profile is required")
        profiled = complete(profile, expected, "profile")
    if output.exists():
        record = complete(output, expected, stage)
        if stage == "train":
            metrics = json.loads((output / "metrics.json").read_text())
            if metrics["profile_manifest_sha256"] != digest(profile / "run.json"):
                raise ValueError("Training/profile linkage changed")
        return record
    train = [r for r in index if r["partition"] == "train" and r["tokens"] is not None]
    validation, coverage = validation_targets(index, cfg)
    if not train:
        raise ValueError("Incomplete training targets")
    effective = expected["effective"]
    output.mkdir(parents=True)
    record = dict(status="running", identity=expected, kind=stage)
    write_json(output / "run.json", record)
    model, optimizer = initialize(cfg, device)
    record["initial_state_sha256"] = state_hash(model)
    if stage == "train" and profiled["initial_state_sha256"] != record["initial_state_sha256"]:
        raise ValueError("Profile/training fresh initializations differ")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    if stage == "profile":
        rows = sorted(train, key=lambda r: len(r["tokens"]), reverse=True)[
            : effective["microbatch"]
        ]
        result = token_loss(
            model, features, rows, device, effective["microbatch"], optimizer, len(rows)
        )
        record["profile"] = dict(
            **result,
            examples=len(rows),
            frames=257,
            max_target_tokens=max(len(r["tokens"]) for r in rows),
        )
    else:
        schedule = dict(cfg["training"]["scheduler"])
        schedule.pop("name")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **schedule)
        best, best_epoch, stale, updates, history = math.inf, 0, 0, 0, []
        milestones = []
        for epoch in range(1, effective["max_epochs"] + 1):
            order = torch.randperm(len(train)).tolist()
            lr = optimizer.param_groups[0]["lr"]
            trained = token_loss(
                model,
                features,
                [train[i] for i in order],
                device,
                effective["microbatch"],
                optimizer,
                effective["global_batch"],
            )
            measured = token_loss(model, features, validation, device, effective["microbatch"])
            updates += trained["updates"]
            improved = measured["loss"] < best
            if improved:
                best, best_epoch, stale = measured["loss"], epoch, 0
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        epoch=epoch,
                        updates=updates,
                        validation_token_ce=best,
                    ),
                    output / "best.pt",
                )
            else:
                stale += 1
            scheduler.step(measured["loss"])
            row = dict(
                epoch=epoch,
                learning_rate=lr,
                next_learning_rate=optimizer.param_groups[0]["lr"],
                train=trained,
                validation=measured,
                selected=improved,
                stale=stale,
                total_updates=updates,
            )
            history.append(row)
            write_json(output / "history.json", history)
            print(json.dumps(row), flush=True)
            if epoch in effective.get("milestone_epochs", []):
                observed = milestone(
                    model,
                    features,
                    train,
                    index,
                    references,
                    device,
                    output / "milestones" / f"epoch{epoch}",
                    epoch,
                    updates,
                    effective,
                )
                milestones.append(observed)
                write_json(output / "milestones.json", milestones)
            if stale >= cfg["training"]["patience"]:
                break
        saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        result = evaluate(
            model,
            features,
            index,
            references,
            device,
            output / "validation",
            max_tokens=effective["max_tokens"],
        )
        result.update(
            best_epoch=best_epoch,
            epochs=len(history),
            selected_updates=saved["updates"],
            total_updates=updates,
            selected_validation_token_ce=best,
            selected_state_sha256=state_hash(model),
            profile_manifest_sha256=digest(profile / "run.json"),
            validation_ce_coverage=coverage,
        )
        if "diagnostics" in cfg:
            result["selected_clean_training_token_ce"] = token_loss(
                model, features, train, device, effective["microbatch"]
            )
            result["milestone_epochs_reached"] = [row["epoch"] for row in milestones]
            result["milestone_epochs_unreached"] = [
                e for e in effective["milestone_epochs"] if e > len(history)
            ]
            result["milestone_monitor_seconds"] = sum(row["elapsed_seconds"] for row in milestones)
        write_json(output / "metrics.json", result)
    if device == "cuda":
        torch.cuda.synchronize()
    record["elapsed_seconds"] = time.perf_counter() - started
    record["peak_cuda_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    finish(output, record)
    return complete(output, expected, stage)


def validation_targets(index, cfg):
    """CE needs representable tokens; inference always receives the complete index."""
    audio = [r for r in index if r["partition"] == "validation"]
    selected = [r for r in audio if r["tokens"] is not None]
    if not selected or any(r["feature"] is None for r in audio):
        raise ValueError("Incomplete validation audio/targets")
    if len(selected) != len(audio) and (
        cfg["protocol"] != "ted-unknown289-swd-screen-v1"
        or cfg["data"].get("validation_ce")
        != "encodable crops only; all audio for free-running evaluation"
    ):
        raise ValueError("Incomplete validation targets without a declared CE subset policy")
    seconds = sum(r.get("duration", 0.0) for r in audio)
    return selected, dict(
        crops=len(selected),
        audio_crops=len(audio),
        seconds=sum(r.get("duration", 0.0) for r in selected),
        audio_seconds=seconds,
        scope="CE selection only; all validation audio retained for free-running scoring",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/baselines/ted-b1-guitarset.json")
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        load_settings(args.config),
        args.cache,
        args.output,
        args.device,
        args.smoke,
        args.stage,
        args.profile,
    )
