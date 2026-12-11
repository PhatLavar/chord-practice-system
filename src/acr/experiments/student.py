"""S1 matched human/F/E/FE hard-transfer pilot with frozen B13 teachers."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import mir_eval
import numpy as np
import torch

from acr.common.hashing import sha256_file as digest
from acr.common.io import read_json as read
from acr.data import chroma
from acr.data.student import StudentWindows, load_inputs, project_components
from acr.evaluation.btc import evaluate as monitor_frames
from acr.evaluation.student import evaluate
from acr.experiments.baselines import mixture
from acr.experiments.student_targets import (
    generate,
    package_inputs,
    restore,
    target_identity,
    validate_targets,
)
from acr.training import btc
from acr.training.student import CONDITIONS, PLAN, load_plan, optimizer_step


def prepare(path, teachers, target_bank, condition, device, smoke):
    plan = load_plan(path)
    info = read(Path(teachers) / "info.json")
    if info["plan_sha256"] != digest(Path(path)) or condition not in CONDITIONS:
        raise ValueError("Restoration/condition differs from S1 plan")
    data = load_inputs(plan, info["F"]["normalization"], smoke)
    bank = validate_targets(target_bank, target_identity(path, info, data, smoke, device))
    pools = {}
    for corpus, songs in data["train"].items():
        labels = {}
        for rid, song in songs.items():
            key = corpus + "/" + rid
            if key not in bank["records"] or bank["records"][key]["partition"] != "train":
                raise ValueError("Missing or non-train teacher targets")
            with np.load(Path(target_bank) / (key + ".npz"), allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["times"], song["times"])
                labels[rid] = {t: arrays[t] for t in ("F", "E")}
                for teacher in ("F", "E"):
                    np.testing.assert_array_equal(
                        arrays[teacher], project_components(arrays[teacher + "_project"])
                    )
        pools[corpus] = StudentWindows(songs, labels)
    model = dict(info["F"]["model_config"], **plan["student"])
    cfg = dict(
        seed=plan["seed"],
        model=model,
        training=dict(
            learning_rate=plan["learning_rate"], betas=[0.9, 0.98], eps=1e-9, weight_decay=0.0
        ),
    )
    settings = dict(
        updates=2 if smoke else plan["updates"],
        check_every=1 if smoke else plan["check_every"],
        global_batch=4 if smoke else plan["global_batch"],
        microbatch=2 if smoke else plan["microbatch"],
    )
    identity = dict(
        plan=plan,
        plan_sha256=digest(Path(path)),
        condition=condition,
        smoke=smoke,
        config=cfg,
        effective=settings,
        teacher_states={t: info[t]["state_sha256"] for t in ("F", "E")},
        targets_metadata_sha256=digest(Path(target_bank) / "metadata.json"),
        cache_metadata_sha256=data["cache_metadata_sha256"],
        device=btc.device_info(device),
        source_sha256_lf={
            p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path("src/acr").rglob("*.py"))
        },
        torch=torch.__version__,
        numpy=np.__version__,
        mir_eval=mir_eval.__version__,
        python=sys.version,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    return plan, cfg, data, pools, settings, identity


def recognize(model, data, output, device):
    output.mkdir(parents=True, exist_ok=False)
    with mixture.observation(model, device):
        return {
            c: evaluate(model, data["validation"][c], data["references"][c], output / c)
            for c in chroma.CORPORA
        }


def run(
    path,
    teachers,
    target_bank,
    condition,
    output,
    device="cpu",
    smoke=False,
    stage="train",
    profile=None,
):
    if stage not in ("profile", "train"):
        raise ValueError("Expected isolated profile or fresh training")
    output = Path(output)
    plan, cfg, data, pools, settings, identity = prepare(
        path, teachers, target_bank, condition, device, smoke
    )
    profile = Path(profile) if profile is not None else None
    if stage == "train":
        if profile is None:
            raise ValueError("Train requires a matching isolated profile")
        profiled = mixture.complete(profile, identity, "profile")
    if output.exists():
        complete = mixture.complete(output, identity, stage)
        if stage == "train" and complete["profile_manifest_sha256"] != digest(profile / "run.json"):
            raise ValueError("Profile linkage differs")
        return complete
    output.mkdir(parents=True)
    record = dict(status="running", kind=stage, identity=identity)
    btc.write_json(output / "run.json", record)
    btc.write_json(
        output / "inputs.json",
        dict(
            normalization=data["normalization"],
            train_windows={c: pool.windows for c, pool in pools.items()},
        ),
    )
    started = time.monotonic()
    try:
        model, optimizer = btc.initialize(cfg, device)
        record.update(
            initial_state_sha256=btc.state_hash(model),
            parameter_count=sum(p.numel() for p in model.parameters()),
        )
        if stage == "train" and record["initial_state_sha256"] != profiled["initial_state_sha256"]:
            raise ValueError("Profile/train initialization differs")
        sampler = mixture.SourceSampler(
            {c: len(p) for c, p in pools.items()},
            list(chroma.CORPORA),
            plan["seed"],
            plan["source_proportions"],
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        if stage == "profile":
            longest = {
                c: max(range(len(pool)), key=lambda i: float(pool[i][2].sum()))
                for c, pool in pools.items()
            }
            rows = [pools[c][longest[c]] for c, _ in sampler.draw(settings["global_batch"])]
            batch = [torch.stack(parts) for parts in zip(*rows)]
            record["profile"] = optimizer_step(
                model,
                optimizer,
                batch,
                condition,
                device,
                settings["microbatch"],
                plan["auxiliary_weight"],
            )
        else:
            record["profile_manifest_sha256"] = digest(profile / "run.json")
            history, best, best_update, stream = [], None, 0, hashlib.sha256()
            exposure = {
                c: dict(examples=0, observed_frames=0, observed_seconds=0.0, unique_windows=0)
                for c in chroma.CORPORA
            }
            seen = {c: set() for c in chroma.CORPORA}
            counts = np.zeros((2, 2))
            sums = dict(
                human_numerator=0.0,
                auxiliary_numerator=0.0,
                human_seconds=0.0,
                observed_seconds=0.0,
            )
            for step in range(1, settings["updates"] + 1):
                if time.monotonic() - started > plan["training_runtime_cap_seconds"]:
                    raise TimeoutError("Training stage cap reached; preserve artifacts and inspect")
                lr = mixture.learning_rate(plan["learning_rate"], step, settings["updates"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                draws = sampler.draw(settings["global_batch"])
                stream.update(json.dumps(draws, separators=(",", ":")).encode())
                rows = [pools[c][i] for c, i in draws]
                for (corpus, i), row in zip(draws, rows):
                    exposure[corpus]["examples"] += 1
                    exposure[corpus]["observed_frames"] += int((row[2] > 0).sum())
                    exposure[corpus]["observed_seconds"] += float(row[2].sum())
                    seen[corpus].add(i)
                    exposure[corpus]["unique_windows"] = len(seen[corpus])
                batch = [torch.stack(parts) for parts in zip(*rows)]
                measured = optimizer_step(
                    model,
                    optimizer,
                    batch,
                    condition,
                    device,
                    settings["microbatch"],
                    plan["auxiliary_weight"],
                )
                sums["human_numerator"] += measured["human_loss"] * measured["human_seconds"]
                sums["auxiliary_numerator"] += (
                    measured["auxiliary_loss"] * measured["observed_seconds"]
                )
                sums["human_seconds"] += measured["human_seconds"]
                sums["observed_seconds"] += measured["observed_seconds"]
                counts += measured["teacher_component_seconds"]
                if step % settings["check_every"]:
                    continue
                with mixture.observation(model, device):
                    selected = monitor_frames(
                        model, data["validation"]["billboard"], data["references"]["billboard"]
                    )["metrics"]["tetrads"]["score"]
                if selected is None or not np.isfinite(selected):
                    raise ValueError("No finite operational Billboard selection score")
                improved = best is None or selected > best
                if improved:
                    best, best_update = selected, step
                    torch.save(
                        dict(state_dict=model.state_dict(), update=step, selection=selected),
                        output / "best.pt",
                    )
                row = dict(
                    update=step,
                    learning_rate=lr,
                    selection=selected,
                    selected=improved,
                    best_update=best_update,
                    human_loss=sums["human_numerator"] / max(sums["human_seconds"], 1e-12),
                    auxiliary_loss=sums["auxiliary_numerator"] / sums["observed_seconds"],
                    human_seconds=sums["human_seconds"],
                    observed_seconds=sums["observed_seconds"],
                    teacher_component_seconds=counts.tolist(),
                    exposure=deepcopy(exposure),
                    sampled_sha256=stream.hexdigest(),
                    state_sha256=btc.state_hash(model),
                )
                history.append(row)
                btc.write_json(output / "history.json", history)
                print(json.dumps(dict(condition=condition, **row)), flush=True)
                sums = dict.fromkeys(sums, 0.0)
            terminal_hash = btc.state_hash(model)
            torch.save(
                dict(state_dict=model.state_dict(), update=settings["updates"]), output / "last.pt"
            )
            terminal = recognize(model, data, output / "terminal", device)
            saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            selected = recognize(model, data, output / "selected", device)
            if selected["billboard"]["metrics"]["tetrads"]["score"] != best:
                raise ValueError("Selected checkpoint did not reproduce its selection metric")
            btc.write_json(
                output / "metrics.json",
                dict(
                    selected=selected,
                    terminal=terminal,
                    selected_update=best_update,
                    selected_value=best,
                    total_updates=settings["updates"],
                    selected_state_sha256=btc.state_hash(model),
                    terminal_state_sha256=terminal_hash,
                    exposure=exposure,
                    teacher_component_seconds=counts.tolist(),
                ),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        record.update(
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        btc.finish(output, record)
        return mixture.complete(output, identity, stage)
    except Exception as error:
        record.update(status="failed", error=str(error))
        btc.write_json(output / "run.json", record)
        raise


def compare(root, path, teachers, target_bank, device, smoke=False):
    root, plan = Path(root), load_plan(path)
    results, records, histories, inputs = {}, [], [], []
    for condition in CONDITIONS:
        where = root / condition
        for stage in ("profile", "train"):
            if not (where / stage / "run.json").is_file():
                raise ValueError("Comparison never launches missing stages")
            record = run(
                path,
                teachers,
                target_bank,
                condition,
                where / stage,
                device,
                smoke,
                stage,
                where / "profile" if stage == "train" else None,
            )
        results[condition] = read(where / "train/metrics.json")
        records.append(record)
        histories.append(read(where / "train/history.json"))
        inputs.append(read(where / "train/inputs.json"))
    if len({r["initial_state_sha256"] for r in records}) != 1 or any(
        i != inputs[0] for i in inputs
    ):
        raise ValueError("Student initial weights or training windows differ")
    for rows in zip(*histories, strict=True):
        if any(
            any(
                r[k] != rows[0][k]
                for k in (
                    "update",
                    "learning_rate",
                    "exposure",
                    "sampled_sha256",
                    "teacher_component_seconds",
                )
            )
            for r in rows
        ):
            raise ValueError("Student source draws/exposure/target availability differ")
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
        a, b = (
            results["FE"]["selected"]["billboard"]["boundary"]["f1"],
            results[other]["selected"]["billboard"]["boundary"]["f1"],
        )
        timing = None if a is None or b is None else 100 * (a - b)
        passed = (
            delta["billboard"] >= plan["screen"]["billboard_gain_points"]
            and min(delta[c] for c in ("guitarset", "swd"))
            >= -plan["screen"]["maximum_transfer_drop_points"]
            and timing is not None
            and timing >= -plan["screen"]["maximum_boundary_f1_drop_points"]
        )
        contrasts[other] = dict(
            tetrads_delta_points=delta,
            billboard_boundary_f1_delta_points=timing,
            screen_pass=passed,
        )
    result = dict(
        plan=plan,
        smoke=smoke,
        conditions=results,
        FE_minus=contrasts,
        screen_pass=not smoke and all(c["screen_pass"] for c in contrasts.values()),
        scope="Development hard-transfer pilot, not soft KD or independent test. Smoke validates execution only; actual auxiliary coverage is not matched.",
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
        raise ValueError("Use fresh output ZIPs outside the experiment")
    plan = load_plan(path)
    for mode, smoke, device in (("smoke", True, "cpu"), ("full", False, "cuda")):
        compare(
            experiment / mode,
            path,
            experiment / "teachers",
            experiment / mode / "targets",
            device,
            smoke,
        )
    files = {p for p in Path("src/acr").rglob("*.py")}
    files.update(Path("configs").rglob("*.json"))
    files.update(Path("splits").rglob("*.csv"))
    files.update(Path("tests").glob("test_student*.py"))
    files.update(
        Path(p)
        for p in (
            "pyproject.toml",
            "requirements-audio.txt",
            "requirements-eval.txt",
            "reports/baselines/ted-source.json",
            plan["teacher_evidence"],
            "src/acr/vendor/btc/LICENSE",
            "src/acr/vendor/btc/UPSTREAM.json",
            "docs/student/S1_INSTRUCTION.md",
            "docs/student/S1_INSTRUCTION-VIE.md",
            "notebooks/student/s01_hard_transfer.ipynb",
        )
    )
    source = read(plan["billboard_plan"])
    for smoke in (True, False):
        for c in chroma.CORPORA:
            cache = chroma.cache_path(source, c, smoke)
            files.update(
                cache / (name + ".json") for name in ("metadata", "references", "index", "audio")
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive, zipfile.ZipFile(
        weights, "x", zipfile.ZIP_DEFLATED
    ) as checkpoint_zip:
        for p in sorted(experiment.rglob("*")):
            if not p.is_file():
                continue
            relative = p.relative_to(experiment).as_posix()
            name = experiment.name + "/" + relative
            if p.suffix == ".pt":
                if any(relative == f"full/{c}/train/best.pt" for c in CONDITIONS):
                    checkpoint_zip.write(p, name)
                continue
            if relative.startswith("teachers/") and relative != "teachers/info.json":
                continue
            archive.write(p, name)
            manifest[relative] = digest(p)
        for p in sorted(files):
            if not p.is_file():
                raise FileNotFoundError("Required export snapshot missing: " + str(p))
            relative = "inputs/" + p.as_posix()
            archive.write(p, experiment.name + "/" + relative)
            manifest[relative] = digest(p)
        archive.writestr(
            experiment.name + "/export_manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument(
        "--stage", choices=("pack-inputs", "restore", "targets", "profile", "train"), required=True
    )
    parser.add_argument("--teachers", type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-source", type=Path)
    parser.add_argument("--checkpoints-source", type=Path)
    args = parser.parse_args()
    if args.stage == "pack-inputs":
        if args.output is None:
            parser.error("--output is required for pack-inputs")
        print(package_inputs(args.plan, args.output))
    elif args.teachers is None:
        parser.error("--teachers is required")
    elif args.stage == "restore":
        restore(args.plan, args.teachers, args.results_source, args.checkpoints_source)
    elif args.stage == "targets":
        if args.targets is None:
            parser.error("--targets is required")
        generate(args.plan, args.teachers, args.targets, args.device, args.smoke)
    else:
        if args.targets is None or args.condition is None or args.output is None:
            parser.error("--targets, --condition and --output are required")
        run(
            args.plan,
            args.teachers,
            args.targets,
            args.condition,
            args.output,
            args.device,
            args.smoke,
            args.stage,
            args.profile,
        )
