"""Prespecified BTC B1 screening with weighted accumulation and isolated profiling."""

import argparse
from dataclasses import dataclass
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
from torch.utils.data import DataLoader

from acr.data.guitarset.cqt import digest, load_cache
from acr.data.windows import Windows
from acr.evaluation.btc import evaluate
from acr.models.btc import BTCFrame, project_to_btc, verify_vendor


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_settings(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    settings = cfg["training"]
    for key in ("global_batch", "microbatch", "max_epochs", "patience"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError("Expected positive integer training setting: " + key)
    if settings["microbatch"] > settings["global_batch"]:
        raise ValueError("Microbatch cannot exceed the global batch")
    if not 0 < settings["min_lr"] <= settings["learning_rate"] or not 0 < settings["lr_decay"] <= 1:
        raise ValueError("Invalid learning-rate policy")
    if cfg["stage"] != "B1" or cfg["model"]["timestep"] != 108:
        raise ValueError("Expected the BTC B1 protocol")
    if type(cfg.get("track_training_metrics", False)) is not bool:
        raise ValueError("Expected a boolean track_training_metrics setting")
    return cfg


def device_info(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Select a Kaggle GPU before profiling/training")
        properties = torch.cuda.get_device_properties(0)
        return dict(
            type=device,
            name=properties.name,
            total_memory=properties.total_memory,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    if device != "cpu":
        raise ValueError("Expected cpu or cuda")
    return dict(type="cpu", cuda=torch.version.cuda)


def identity(cfg, cache, device, smoke):
    return dict(
        config=cfg,
        cache_metadata_sha256=digest(cache / "metadata.json"),
        data_config_sha256=digest(Path(cfg["data_config"])),
        source_sha256={
            path.as_posix(): digest(path) for path in sorted(Path("src/acr").rglob("*.py"))
        },
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        numpy=np.__version__,
        python=sys.version,
        mir_eval=mir_eval.__version__,
        device=device_info(device),
        smoke=smoke,
    )


def validate_complete(output, expected_identity, kind):
    record = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if (
        record["status"] != "complete"
        or record["kind"] != kind
        or record["identity"] != expected_identity
    ):
        raise ValueError("Existing run/profile has different code, data, config, device or mode")
    for name, expected in record["artifact_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError("Completed artifact changed: " + name)
    return record


def finish(output, record):
    record["status"] = "complete"
    record["artifact_sha256"] = {
        path.relative_to(output).as_posix(): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != output / "run.json"
    }
    write_json(output / "run.json", record)


def initialize(cfg, device):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = BTCFrame(cfg["model"]).to(device)
    settings = cfg["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
    )
    return model, optimizer


def state_hash(model):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode("utf-8"))
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def optimizer_step(model, optimizer, x, y, microbatch):
    """Exactly one optimizer update, normalized by all supervised global-batch frames."""
    labels = project_to_btc(y)
    count = int((labels != -100).sum())
    if not count:
        raise ValueError("Global batch has no supervised frame")

    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(x), microbatch):
        logits = model(x[start : start + microbatch].to(device))
        loss = F.cross_entropy(
            logits,
            labels[start : start + microbatch].to(device),
            ignore_index=-100,
            reduction="sum",
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite BTC loss")
        (loss / count).backward()
        total += float(loss.detach())

    if any(
        not torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ):
        raise ValueError("Nonfinite BTC gradient")
    optimizer.step()
    return dict(
        loss=total / count,
        loss_sum=total,
        scored_frames=count,
        windows=len(x),
        microbatches=math.ceil(len(x) / microbatch),
    )


@dataclass
class ValidationPolicy:
    patience: int
    decay: float
    min_lr: float
    best: float = -math.inf
    best_epoch: int = 0
    stale: int = 0
    previous: float | None = None

    def update(self, value, epoch, optimizer):
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("No finite primary validation Tetrads")
        improved = value > self.best
        if improved:
            self.best, self.best_epoch, self.stale = value, epoch, 0
        else:
            self.stale += 1

        if self.previous is not None and value < self.previous:
            for group in optimizer.param_groups:
                group["lr"] = max(self.min_lr, group["lr"] * self.decay)
        self.previous = value
        return dict(improved=improved, stop=self.stale >= self.patience)


def inputs(cfg, cache, smoke):
    verify_vendor()
    data_config = json.loads(Path(cfg["data_config"]).read_text(encoding="utf-8"))
    if data_config.get("corpus") == "swd":
        from acr.data.swd_cache import load_cache as load_swd

        songs, references, metadata = load_swd(cache, cfg, smoke, family="btc")
    else:
        songs, references, metadata = load_cache(cache, data_config, smoke)
    train = {key: song for key, song in songs.items() if metadata["recordings"][key] == "train"}
    validation = {
        key: song for key, song in songs.items() if metadata["recordings"][key] == "validation"
    }
    return train, validation, references, metadata


def begin(output, cfg, cache, device, smoke, kind, metadata):
    if output.exists():
        raise FileExistsError(
            "Use a fresh output path, or verify a completed run before reusing it"
        )
    output.mkdir(parents=True)
    record = dict(
        status="running",
        kind=kind,
        identity=identity(cfg, cache, device, smoke),
        git_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
    )
    write_json(output / "run.json", record)
    write_json(output / "config.json", cfg)
    write_json(output / "cache_metadata.json", metadata)
    return record


def profile(cache, config, output, device, smoke=False):
    cfg = load_settings(config)
    device_info(device)
    training, _, _, metadata = inputs(cfg, cache, smoke)
    record = begin(output, cfg, cache, device, smoke, "profile", metadata)
    model, optimizer = initialize(cfg, device)
    initial = state_hash(model)
    dataset = Windows(training, 108, 0)
    microbatch = min(2, cfg["training"]["microbatch"]) if smoke else cfg["training"]["microbatch"]
    chosen = [dataset[index] for index in range(min(microbatch, len(dataset)))]
    if not chosen:
        raise ValueError("No training windows to profile")
    x, y = (torch.stack(parts) for parts in zip(*chosen))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        model.train()
        result = optimizer_step(model, optimizer, x, y, microbatch)
        if device == "cuda":
            torch.cuda.synchronize()
        result.update(
            status="passed",
            initial_state_sha256=initial,
            microbatch=microbatch,
            selected_windows=dataset.windows[: len(x)],
            seconds=time.perf_counter() - started,
            peak_cuda_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            peak_cuda_reserved=torch.cuda.max_memory_reserved() if device == "cuda" else None,
            scope="One real training microbatch including Adam state allocation. No validation inference; full screening starts in a separate process from fresh weights/RNG.",
        )
        write_json(output / "profile.json", result)
        finish(output, record)
        print(json.dumps(result), flush=True)
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(output / "run.json", record)
        raise


def train(cache, config, output, device, smoke=False, profile_path=None):
    cfg = load_settings(config)
    device_info(device)
    training, validation, references, metadata = inputs(cfg, cache, smoke)
    expected = identity(cfg, cache, device, smoke)
    if profile_path is None and not smoke:
        raise ValueError("Full screening requires a matching completed GPU/CPU profile")
    profile_record = None
    if profile_path is not None:
        validate_complete(profile_path, expected, "profile")
        profile_record = json.loads((profile_path / "profile.json").read_text(encoding="utf-8"))
        if profile_record["status"] != "passed":
            raise ValueError("Profile did not pass")

    record = begin(output, cfg, cache, device, smoke, "training", metadata)
    model, optimizer = initialize(cfg, device)
    initial = state_hash(model)
    if profile_record and initial != profile_record["initial_state_sha256"]:
        raise ValueError("Fresh initialization differs from profiled initialization")
    settings = cfg["training"]
    microbatch = min(2, settings["microbatch"]) if smoke else settings["microbatch"]
    global_batch = min(5, settings["global_batch"]) if smoke else settings["global_batch"]
    epochs = 2 if smoke else settings["max_epochs"]
    dataset = Windows(training, 108, 0)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(
        dataset, batch_size=global_batch, shuffle=True, num_workers=0, generator=generator
    )
    if not len(loader):
        raise ValueError("No supervised BTC training windows")

    record.update(
        initial_state_sha256=initial,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        profile_sha256=digest(profile_path / "profile.json") if profile_path else None,
        effective=dict(
            epochs=epochs,
            global_batch=global_batch,
            microbatch=microbatch,
            max_global_batches_per_epoch=2 if smoke else None,
        ),
        training_ids=sorted(training),
        validation_ids=sorted(validation),
        training_windows=len(dataset),
    )
    write_json(output / "run.json", record)
    write_json(output / "validation_references.json", {key: references[key] for key in validation})
    policy = ValidationPolicy(settings["patience"], settings["lr_decay"], settings["min_lr"])
    history, updates = [], 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            scored_frames = windows = microbatches = batches = 0
            learning_rate = optimizer.param_groups[0]["lr"]
            for index, (x, y) in enumerate(loader):
                if smoke and index == 2:
                    break
                batch = optimizer_step(model, optimizer, x, y, microbatch)
                loss_sum += batch["loss_sum"]
                scored_frames += batch["scored_frames"]
                windows += batch["windows"]
                microbatches += batch["microbatches"]
                batches += 1
                updates += 1

            metrics = evaluate(model, validation, references)
            primary = metrics["metrics"]["tetrads"]["score"]
            decision = policy.update(primary, epoch, optimizer)
            row = dict(
                epoch=epoch,
                loss=loss_sum / scored_frames,
                scored_training_frames=scored_frames,
                training_windows=windows,
                global_batches=batches,
                microbatches=microbatches,
                optimizer_updates=updates,
                lr_used=learning_rate,
                lr_next=optimizer.param_groups[0]["lr"],
                validation=metrics,
                best_epoch=policy.best_epoch,
                stale_epochs=policy.stale,
            )
            if cfg.get("track_training_metrics", False):
                evaluation_started = time.perf_counter()
                row["training"] = evaluate(model, training, references)
                row["training_evaluation_seconds"] = time.perf_counter() - evaluation_started

            history.append(row)
            write_json(output / "history.json", history)
            progress = dict(
                epoch=epoch,
                loss=row["loss"],
                validation_tetrads=primary,
                best_epoch=policy.best_epoch,
                optimizer_updates=updates,
                lr_next=row["lr_next"],
            )
            if "training" in row:
                progress["training_tetrads"] = row["training"]["metrics"]["tetrads"]["score"]
            print(json.dumps(progress), flush=True)
            if decision["improved"]:
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        epoch=epoch,
                        config=cfg,
                        primary=primary,
                        optimizer_updates=updates,
                        initial_state_sha256=initial,
                    ),
                    output / "best.pt",
                )
            if decision["stop"]:
                break

        checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        predictions = output / "predictions"
        predictions.mkdir()
        final = evaluate(model, validation, references, predictions)
        if not math.isclose(
            final["metrics"]["tetrads"]["score"], policy.best, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Checkpoint reload did not reproduce selected Tetrads")
        if cfg.get("track_training_metrics", False):
            evaluation_started = time.perf_counter()
            fitted = evaluate(model, training, references)
            fitted.update(
                evaluation_partition="training_subset_smoke" if smoke else "training",
                best_epoch=checkpoint["epoch"],
                optimizer_updates=checkpoint["optimizer_updates"],
                elapsed_seconds=time.perf_counter() - evaluation_started,
            )
            write_json(output / "training_metrics.json", fitted)

        final.update(
            stage="B1",
            model="BTC",
            smoke=smoke,
            seed=cfg["seed"],
            best_epoch=checkpoint["epoch"],
            evaluation_partition="validation_subset_smoke" if smoke else "validation",
            optimizer_updates=updates,
            parameters=record["parameters"],
            elapsed_seconds=time.perf_counter() - started,
            peak_cuda_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            peak_cuda_reserved=torch.cuda.max_memory_reserved() if device == "cuda" else None,
        )
        write_json(output / "metrics.json", final)
        finish(output, record)
        print(
            json.dumps(
                dict(
                    output=str(output),
                    best_epoch=final["best_epoch"],
                    metrics={name: item["score"] for name, item in final["metrics"].items()},
                    smoke=smoke,
                )
            ),
            flush=True,
        )
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(output / "run.json", record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/baselines/btc-b1-guitarset.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.profile_only:
        profile(args.cache, args.config, args.output, args.device, args.smoke)
    else:
        train(args.cache, args.config, args.output, args.device, args.smoke, args.profile)
