"""Paired BTC batch-size repeats using the sealed B1 trainer and frozen cache."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from acr.training.btc import finish, identity, inputs, load_settings, validate_complete, write_json

METHODS = ("batch128", "batch16")
METRICS = ("root", "majmin", "triads", "tetrads", "oracle_event_accuracy")
HISTORICAL = {
    "batch128": Path("reports/baselines/b1-btc-guitarset/verification.json"),
    "batch16": Path("reports/baselines/b11-btc-batch16/verification.json"),
}


def load_plan(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    seeds = plan["seeds"]
    if (
        not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or 20261119 in seeds
        or plan["protocol"] != "btc-guitarset-player-paired-seeds-v1"
    ):
        raise ValueError("Expected distinct additional seeds, excluding historical seed 20261119")
    configs = {method: load_settings(Path(plan[method + "_config"])) for method in METHODS}
    expected = json.loads(json.dumps(configs["batch128"]))
    expected["training"]["global_batch"] = 16
    expected["track_training_metrics"] = True
    expected["protocol"] = "btc-guitarset-player-batch16-v1"
    if (
        configs["batch128"]["seed"] != 20261119
        or configs["batch128"]["training"]["global_batch"] != 128
        or configs["batch128"]["training"]["microbatch"] != 16
        or configs["batch128"].get("track_training_metrics", False)
        or configs["batch16"] != expected
    ):
        raise ValueError(
            "Recipes must differ only in global batch and declared monitoring metadata"
        )
    return plan, configs


def aggregate(rows):
    pairs = {}
    for row in rows:
        method, seed = row["method"], row["seed"]
        if method not in METHODS or method in pairs.setdefault(seed, {}):
            raise ValueError("Unknown or duplicate method/seed")
        for name in METRICS:
            value = row[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Metrics must be finite proportions")
        pairs[seed][method] = row
    if not pairs or any(set(pair) != set(METHODS) for pair in pairs.values()):
        raise ValueError("Every seed needs both batch recipes")
    seeds = sorted(pairs)

    def stats(values):
        return dict(
            mean=statistics.mean(values),
            sample_std=statistics.stdev(values) if len(values) > 1 else None,
        )

    methods = {
        method: {name: stats([pairs[seed][method][name] for seed in seeds]) for name in METRICS}
        for method in METHODS
    }
    deltas = {}
    for name in METRICS:
        values = [pairs[seed]["batch16"][name] - pairs[seed]["batch128"][name] for seed in seeds]
        deltas[name] = dict(
            **stats(values),
            values=values,
            positive_seeds=sum(value > 0 for value in values),
            negative_seeds=sum(value < 0 for value in values),
            tied_seeds=sum(value == 0 for value in values),
        )
    return dict(seeds=seeds, n=len(seeds), methods=methods, paired_delta=deltas)


def scores(method, seed, metrics, **budget):
    return dict(
        method=method,
        seed=seed,
        **{name: metrics["metrics"][name]["score"] for name in METRICS[:-1]},
        oracle_event_accuracy=metrics["supported_oracle_event_accuracy"],
        **budget,
    )


def historical_rows():
    rows, hashes = [], {}
    for method, path in HISTORICAL.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        hashes[path.as_posix()] = hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        metrics = report["metrics"] if method == "batch128" else report["validation"]
        if (
            metrics["seed"] != 20261119
            or metrics["smoke"]
            or metrics["evaluation_partition"] != "validation"
        ):
            raise ValueError("Historical reference must be the verified full validation seed")
        rows.append(
            scores(
                method,
                20261119,
                metrics,
                source="historical_verified",
                best_epoch=metrics["best_epoch"],
                epochs=report["epochs"],
                selected_updates=report.get(
                    "checkpoint_optimizer_updates", report.get("selected_optimizer_updates")
                ),
                total_updates=metrics["optimizer_updates"],
                window_presentations=report["epochs"]
                * report[
                    "windows_per_epoch" if method == "batch16" else "training_windows_per_epoch"
                ],
            )
        )
    return rows, hashes


def run_stage(cache, config_path, output, device, smoke, profile=None):
    cfg = load_settings(config_path)
    expected = identity(cfg, cache, device, smoke)
    kind = "profile" if profile is None else "training"
    if output.exists():
        return validate_complete(output, expected, kind)
    command = [
        sys.executable,
        "-m",
        "acr.training.btc",
        "--cache",
        str(cache),
        "--config",
        str(config_path),
        "--output",
        str(output),
        "--device",
        device,
    ]
    if smoke:
        command.append("--smoke")
    if profile is None:
        command.append("--profile-only")
    else:
        command.extend(["--profile", str(profile)])
    subprocess.run(command, check=True)
    return validate_complete(output, expected, kind)


def run(plan_path, cache, output, device, smoke=False):
    plan, templates = load_plan(plan_path)
    training, validation, references, _ = inputs(templates["batch128"], cache, smoke)
    del training, validation, references
    runtime = identity(templates["batch128"], cache, device, smoke)
    runtime.pop("config")
    historical, hashes = ([], {}) if smoke else historical_rows()
    expected = dict(
        plan=plan, templates=templates, runtime=runtime, historical_reports_sha256_lf=hashes
    )
    record_path = output / "run.json"
    if output.exists():
        if not record_path.is_file():
            raise FileExistsError("Output has no repeat manifest; preserve it and use a fresh tag")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["identity"] != expected or record["kind"] != "btc_repeats":
            raise ValueError("Repeat group belongs to another plan, source, cache, device or mode")
        if record["status"] == "complete":
            validate_complete(output, expected, "btc_repeats")
            print("Reusing verified complete repeat group:", output, flush=True)
            return json.loads((output / "summary.json").read_text(encoding="utf-8"))
    else:
        output.mkdir(parents=True)
    record = dict(status="running", kind="btc_repeats", identity=expected)
    write_json(record_path, record)
    write_json(output / "plan.json", expected)
    (output / "configs").mkdir(exist_ok=True)
    rows = list(historical)
    try:
        for seed in plan["seeds"]:
            initial = None
            for method in METHODS:
                cfg = json.loads(json.dumps(templates[method]))
                cfg["seed"] = seed
                config_path = output / "configs" / f"{method}-{seed}.json"
                if config_path.exists():
                    if json.loads(config_path.read_text(encoding="utf-8")) != cfg:
                        raise ValueError(
                            "Generated config changed; preserve it and use a fresh tag"
                        )
                else:
                    write_json(config_path, cfg)
                job = output / f"{method}-seed{seed}"
                run_stage(cache, config_path, job / "profile", device, smoke)
                completed = run_stage(
                    cache, config_path, job / "screening", device, smoke, job / "profile"
                )
                if initial is not None and initial != completed["initial_state_sha256"]:
                    raise ValueError("Paired batch recipes did not start from identical weights")
                initial = completed["initial_state_sha256"]
                metrics = json.loads((job / "screening/metrics.json").read_text(encoding="utf-8"))
                history = json.loads((job / "screening/history.json").read_text(encoding="utf-8"))
                if (
                    metrics["seed"] != seed
                    or metrics["smoke"] != smoke
                    or metrics["evaluation_partition"]
                    != ("validation_subset_smoke" if smoke else "validation")
                ):
                    raise ValueError("Mixed seed, smoke or evaluation partition in results")
                selected = history[metrics["best_epoch"] - 1]
                rows.append(
                    scores(
                        method,
                        seed,
                        metrics,
                        source="new_repeat",
                        best_epoch=metrics["best_epoch"],
                        epochs=len(history),
                        selected_updates=selected["optimizer_updates"],
                        total_updates=metrics["optimizer_updates"],
                        window_presentations=sum(row["training_windows"] for row in history),
                    )
                )
                write_json(output / "completed.json", rows)
        additional = [row for row in rows if row["seed"] in plan["seeds"]]
        summary = dict(
            smoke=smoke,
            protocol=plan["protocol"],
            rows=rows,
            additional_only=aggregate(additional),
            including_historical=None if smoke else aggregate(rows),
            interpretation="Additional seeds are the prospective confirmation set. Historical seed 20261119 informed recipe choice; the three-seed summary is descriptive. Values are proportions; multiply deltas by 100 for percentage points. No significance claim.",
        )
        with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(output / "summary.json", summary)
        finish(output, record)
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(record_path, record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/baselines/btc-b12-seeds.json"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.cache, args.output, args.device, args.smoke)
