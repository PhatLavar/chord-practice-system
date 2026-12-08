"""Matched-update source replacement and added-compute controls for BTC and TE-DS."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import CORPORA, load_inputs, read
from acr.data.windows import Windows
from acr.evaluation.btc import evaluate as frame_evaluate
from acr.evaluation.ted import evaluate as event_evaluate
from acr.training import btc, ted

ARMS = ("guitarset", "swd", "mixture", "mixture_double")


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b2-guitarset-swd-mixture-v1"
        or plan["early_stopping"] is not False
        or plan["augmentation"] != "none"
    ):
        raise ValueError("Expected the declared fixed-update mixture protocol")
    expected = {
        "guitarset": dict(sources=["guitarset"], budget_multiplier=1),
        "swd": dict(sources=["swd"], budget_multiplier=1),
        "mixture": dict(sources=list(CORPORA), budget_multiplier=1),
        "mixture_double": dict(sources=list(CORPORA), budget_multiplier=2),
    }
    if (
        plan["arms"] != expected
        or plan["budgets"] != dict(btc=2000, ted=1800)
        or plan["check_every"] != 100
    ):
        raise ValueError("Do not silently change declared arms or budgets")
    for family in ("btc", "ted"):
        configs = [read(plan["sources"][c][family + "_config"]) for c in CORPORA]
        if configs[0]["model"] != configs[1]["model"]:
            raise ValueError("Source model topologies differ")
        for key in ("global_batch", "microbatch", "learning_rate", "betas", "eps", "weight_decay"):
            if configs[0]["training"][key] != configs[1]["training"][key]:
                raise ValueError("Source optimizer policies differ: " + key)
        if family == "ted" and configs[0]["audio"] != configs[1]["audio"]:
            raise ValueError("Native event front ends differ")
        if family == "btc":
            a, b = [read(c["data_config"]) for c in configs]
            if any(
                a[k] != b[k]
                for k in ("sample_rate", "hop_length", "n_bins", "bins_per_octave", "fmin")
            ):
                raise ValueError("Raw frame feature recipes differ")
    return plan


def effective(plan, family, arm, smoke):
    cfg = deepcopy(read(plan["sources"]["guitarset"][family + "_config"]))
    cfg["seed"] = plan["seed"]
    base = 2 if smoke else plan["budgets"][family]
    return cfg, dict(
        base_updates=base,
        updates=base * plan["arms"][arm]["budget_multiplier"],
        check_every=1 if smoke else plan["check_every"],
        global_batch=4 if smoke else cfg["training"]["global_batch"],
        microbatch=2 if smoke else cfg["training"]["microbatch"],
        max_tokens=8 if smoke else 512,
    )


def learning_rate(initial, update, base_budget):
    """Absolute update schedule: a doubled arm shares the entire B-update prefix."""
    factor = 0.25 if update > 3 * base_budget / 4 else (0.5 if update > base_budget / 2 else 1.0)
    return initial * factor


class SourceSampler:
    def __init__(self, sizes, allowed, seed, proportions=None):
        self.sizes, self.allowed = sizes, allowed
        if not allowed or any(sizes[c] < 1 for c in allowed):
            raise ValueError("Missing source training examples")
        self.weights = {c: 1 for c in allowed} if proportions is None else proportions
        if set(self.weights) != set(allowed) or any(
            type(v) is not int or v < 1 for v in self.weights.values()
        ):
            raise ValueError("Expected positive integer source proportions")
        self.rng = {c: np.random.default_rng(seed + i) for i, c in enumerate(sizes)}

    def draw(self, size):
        total = sum(self.weights.values())
        if size % total:
            raise ValueError("Mixed global batch must divide equally into source-proportion cycles")
        # Interleaving keeps partial microbatches from becoming source-specific by accident.
        indices = {
            c: iter(self.rng[c].integers(self.sizes[c], size=size * self.weights[c] // total))
            for c in self.allowed
        }
        return [
            (c, int(next(indices[c])))
            for _ in range(size // total)
            for c in self.allowed
            for _ in range(self.weights[c])
        ]


@contextmanager
def observation(model, device):
    """Keep selection/recognition observation from consuming training RNG or state."""
    mode, before = model.training, ted.state_hash(model)
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if device == "cuda" else None,
    )
    try:
        yield
        if ted.state_hash(model) != before:
            raise ValueError("Observation changed model state")
    finally:
        model.train(mode)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])


def monitor(model, data, family, device, microbatch):
    sources = data.get("selection_sources", CORPORA)
    if (
        not sources
        or len(set(sources)) != len(sources)
        or any(c not in data["validation"] for c in sources)
    ):
        raise ValueError("Selection sources must be distinct admitted validation corpora")
    with observation(model, device):
        if family == "btc":
            values = {
                c: frame_evaluate(model, data["validation"][c], data["references"][c])["metrics"][
                    "tetrads"
                ]["score"]
                for c in sources
            }
        else:
            values = {
                c: ted.token_loss(
                    model,
                    data["features"],
                    [r for r in data["validation"][c] if r["tokens"] is not None],
                    device,
                    microbatch,
                )["loss"]
                for c in sources
            }
    if any(v is None or not np.isfinite(v) for v in values.values()):
        raise ValueError("No finite joint-development selection metric")
    return float(np.mean(list(values.values()))), values


def recognize(model, data, family, device, output, max_tokens):
    output.mkdir()
    result = {}
    with observation(model, device):
        for corpus in data["validation"]:
            if family == "btc":
                destination = output / corpus
                destination.mkdir()
                result[corpus] = frame_evaluate(
                    model,
                    data["validation"][corpus],
                    data["references"][corpus],
                    destination,
                    **({"save_logits": False} if data.get("save_frame_logits") is False else {}),
                )
            else:
                # Retain every audio crop but remove reference token context from decoding.
                index = [
                    {k: v for k, v in r.items() if k != "tokens"}
                    for r in data["validation"][corpus]
                ]
                result[corpus] = event_evaluate(
                    model,
                    data["features"],
                    index,
                    data["references"][corpus],
                    device,
                    output / corpus,
                    max_tokens=max_tokens,
                )
    btc.write_json(output / "metrics.json", result)
    return result


def experiment_identity(plan, family, arm, device, smoke, settings):
    return dict(
        plan=plan,
        family=family,
        arm=arm,
        smoke=smoke,
        effective=settings,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256_lf={
            p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path("src/acr").rglob("*.py"))
        },
        input_sha256={
            path: digest(Path(path))
            for spec in plan["sources"].values()
            for key, path in spec.items()
            if key.endswith("_config")
        },
        cache_metadata_sha256={
            c: {
                f: digest(Path(plan["sources"][c][f + "_cache"]) / "metadata.json")
                for f in ("btc", "ted")
            }
            for c in plan["sources"]
        },
        torch=torch.__version__,
        numpy=np.__version__,
        mir_eval=mir_eval.__version__,
        python=sys.version,
        device=btc.device_info(device),
    )


def complete(output, expected, kind):
    record = btc.validate_complete(output, expected, kind)
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    if actual != set(record["artifact_sha256"]) | {"run.json"}:
        raise ValueError("Mixture stage inventory changed")
    return record


def train_step(
    model, optimizer, data, pools, family, draws, device, microbatch, source_weights=None
):
    if family == "btc":
        x, y = (torch.stack(parts) for parts in zip(*(pools[c][i] for c, i in draws)))
        model.train()
        result = btc.optimizer_step(model, optimizer, x, y, microbatch)
        return dict(loss_sum=result["loss_sum"], units=result["scored_frames"])
    rows = [data["train"][c][i] for c, i in draws]
    options = {}
    if source_weights is not None:
        rows = [dict(row, source=c) for row, (c, _) in zip(rows, draws, strict=True)]
        options["source_weights"] = source_weights
    result = ted.token_loss(
        model, data["features"], rows, device, microbatch, optimizer, len(rows), **options
    )
    if result["updates"] != 1:
        raise ValueError("Expected exactly one global optimizer update")
    measured = dict(loss_sum=result["loss"] * result["tokens"], units=result["tokens"])
    if "objective" in result:
        measured["objective"] = result["objective"]
    return measured


def run(
    plan_path,
    family,
    arm,
    output,
    device,
    smoke=False,
    stage="train",
    profile=None,
    recognition_selection=None,
    frontend=None,
):
    plan = frontend.base_plan() if frontend is not None else load_plan(plan_path)
    if recognition_selection is not None and (family != "ted" or arm != "mixture"):
        raise ValueError("Recognition selection is restricted to the declared E mixture arm")
    cfg, settings = effective(plan, family, arm, smoke)
    expected = experiment_identity(plan, family, arm, device, smoke, settings)
    if recognition_selection is not None:
        expected["recognition_selection"] = recognition_selection.plan
    data = (
        load_inputs(plan, family, arm, smoke)
        if frontend is None
        else frontend.load_inputs(plan, family, arm, smoke)
    )
    if frontend is not None:
        cfg, data, frontend_identity = frontend.configure(plan, family, cfg, data, smoke)
        expected["frontend"] = frontend_identity
    pools = (
        {c: Windows(data["train"][c], 108, 0) for c in data["train"]}
        if family == "btc"
        else data["train"]
    )
    allowed = plan["arms"][arm]["sources"]
    sampler = SourceSampler(
        {c: len(pools[c]) for c in pools},
        allowed,
        plan["seed"],
        plan["arms"][arm].get("proportions"),
    )

    profile_record = None
    if stage == "train":
        if profile is None:
            raise ValueError("A matching isolated profile is required")
        profile_record = complete(profile, expected, "profile")

    if output.exists():
        record = complete(output, expected, stage)
        if stage == "train" and record["profile_manifest_sha256"] != digest(profile / "run.json"):
            raise ValueError("Profile/training linkage changed")
        return record

    output.mkdir(parents=True)
    record = dict(status="running", kind=stage, identity=expected)
    btc.write_json(output / "run.json", record)
    btc.write_json(
        output / "inputs.json",
        dict(
            metadata=data["metadata"],
            normalization=data["normalization"],
            validation_references=data["references"],
        ),
    )

    if frontend is None:
        model, optimizer = (btc if family == "btc" else ted).initialize(cfg, device)
    else:
        model, optimizer = frontend.initialize(cfg, device, family)
    record["initial_state_sha256"] = ted.state_hash(model)
    if frontend is not None:
        record["frontend_backbone_sha256"] = model.frontend_backbone_sha256
        record["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    if profile_record and profile_record["initial_state_sha256"] != record["initial_state_sha256"]:
        raise ValueError("Profile/training initialization differs")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        if stage == "profile":
            if family == "ted":
                longest = {
                    c: max(range(len(pools[c])), key=lambda i: len(pools[c][i]["tokens"]))
                    for c in allowed
                }
                draws = [(c, longest[c]) for c, _ in sampler.draw(settings["global_batch"])]
            else:
                draws = sampler.draw(settings["global_batch"])
            record["profile"] = train_step(
                model,
                optimizer,
                data,
                pools,
                family,
                draws,
                device,
                settings["microbatch"],
                cfg.get("source_loss_weights"),
            )
            record["profile"]["examples"] = len(draws)
            if recognition_selection is not None:
                observed = time.perf_counter()
                recognize(
                    model, data, family, device, output / "recognition", settings["max_tokens"]
                )
                record["recognition_profile_seconds"] = time.perf_counter() - observed
        elif stage == "train":
            record["profile_manifest_sha256"] = digest(profile / "run.json")
            history, best, best_step = [], None, 0
            exposure = {c: dict(examples=0, supervised_units=0, unique_examples=0) for c in pools}
            seen = {c: set() for c in pools}
            sampled_hash = hashlib.sha256()
            loss_sum = units = 0
            objective_sum = 0.0
            for step in range(1, settings["updates"] + 1):
                lr = learning_rate(cfg["training"]["learning_rate"], step, settings["base_updates"])
                for group in optimizer.param_groups:
                    group["lr"] = lr

                draws = sampler.draw(settings["global_batch"])
                sampled_hash.update(json.dumps(draws, separators=(",", ":")).encode())
                for corpus, i in draws:
                    count = (
                        int((pools[corpus][i][1] >= 0).sum())
                        if family == "btc"
                        else len(pools[corpus][i]["tokens"]) - 1
                    )
                    exposure[corpus]["examples"] += 1
                    exposure[corpus]["supervised_units"] += count
                    seen[corpus].add(i)
                    exposure[corpus]["unique_examples"] = len(seen[corpus])

                trained = train_step(
                    model,
                    optimizer,
                    data,
                    pools,
                    family,
                    draws,
                    device,
                    settings["microbatch"],
                    cfg.get("source_loss_weights"),
                )
                loss_sum += trained["loss_sum"]
                units += trained["units"]
                objective_sum += trained.get("objective", 0.0)

                if step % settings["check_every"] == 0:
                    value, per_source = monitor(model, data, family, device, settings["microbatch"])
                    improved = best is None or (value > best if family == "btc" else value < best)
                    if improved:
                        best, best_step = value, step
                        torch.save(
                            dict(state_dict=model.state_dict(), update=step, selection=value),
                            output / "best.pt",
                        )
                    row = dict(
                        update=step,
                        learning_rate=lr,
                        training_loss=loss_sum / units,
                        supervised_units=units,
                        selection=value,
                        per_corpus_selection=per_source,
                        selected=improved,
                        best_update=best_step,
                        exposure=deepcopy(exposure),
                        sampled_sha256=sampled_hash.hexdigest(),
                        state_sha256=ted.state_hash(model),
                    )
                    if cfg.get("source_loss_weights") is not None:
                        row["training_objective"] = objective_sum / settings["check_every"]
                    if recognition_selection is not None:
                        row["recognition"] = recognition_selection.observe(
                            model, data, device, output, step, settings["max_tokens"]
                        )
                    history.append(row)
                    btc.write_json(output / "history.json", history)
                    print(json.dumps(dict(family=family, arm=arm, **row)), flush=True)
                    loss_sum = units = 0
                    objective_sum = 0.0

                if step == settings["base_updates"]:
                    btc.write_json(
                        output / "base-budget.json",
                        dict(
                            update=step,
                            state_sha256=ted.state_hash(model),
                            best_update=best_step,
                            selected_state_sha256=(
                                ted.state_hash(model)
                                if improved
                                else torch_state_hash(output / "best.pt")
                            ),
                            sampled_sha256=sampled_hash.hexdigest(),
                        ),
                    )

            torch.save(
                dict(state_dict=model.state_dict(), update=settings["updates"]), output / "last.pt"
            )
            record["terminal_state_sha256"] = ted.state_hash(model)
            terminal = recognize(
                model, data, family, device, output / "terminal", settings["max_tokens"]
            )

            saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            measured, _ = monitor(model, data, family, device, settings["microbatch"])
            if measured != best:
                raise ValueError("Selected checkpoint did not reproduce selection score")
            selected = recognize(
                model, data, family, device, output / "selected", settings["max_tokens"]
            )

            result = dict(
                selected=selected,
                terminal=terminal,
                selected_update=best_step,
                total_updates=settings["updates"],
                selected_value=best,
                exposure=exposure,
                selected_state_sha256=ted.state_hash(model),
                terminal_state_sha256=record["terminal_state_sha256"],
                validation_ce_coverage=(
                    {
                        c: dict(
                            audio_crops=len(data["validation"][c]),
                            scored_crops=sum(
                                r["tokens"] is not None for r in data["validation"][c]
                            ),
                        )
                        for c in data["validation"]
                    }
                    if family == "ted"
                    else None
                ),
            )
            if recognition_selection is not None:
                result["recognition_selection"] = recognition_selection.finalize(
                    model, data, device, output, settings["max_tokens"], settings["microbatch"]
                )
            btc.write_json(output / "metrics.json", result)
        else:
            raise ValueError("Expected profile or train stage")

        if device == "cuda":
            torch.cuda.synchronize()
        record["elapsed_seconds"] = time.perf_counter() - started
        record["peak_cuda_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
        btc.finish(output, record)
        return complete(output, expected, stage)
    except Exception as error:
        record.update(status="failed", error=str(error))
        btc.write_json(output / "run.json", record)
        raise


def torch_state_hash(path):
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(experiment, plan_path, device, smoke=False):
    """Keep every arm and target visible; do not select a winner from the matrix."""
    plan = load_plan(plan_path)
    result = dict(protocol=plan["protocol"], smoke=smoke, families={}, scope=plan["scope"])
    for family in ("btc", "ted"):
        data = load_inputs(plan, family, "mixture", smoke)
        rows, states = {}, []
        for arm in ARMS:
            cfg, settings = effective(plan, family, arm, smoke)
            expected = experiment_identity(plan, family, arm, device, smoke, settings)
            folder = experiment / family / arm
            profiled = complete(folder / "profile", expected, "profile")
            trained = complete(folder / "train", expected, "train")
            if trained["profile_manifest_sha256"] != digest(folder / "profile/run.json"):
                raise ValueError("Training/profile linkage changed")
            if trained["initial_state_sha256"] != profiled["initial_state_sha256"]:
                raise ValueError("Profile/train initialization differs")
            measured = read(folder / "train/metrics.json")
            history = read(folder / "train/history.json")
            if (
                measured["total_updates"] != settings["updates"]
                or history[-1]["update"] != settings["updates"]
            ):
                raise ValueError("A fixed-budget arm is incomplete")
            states.append(trained["initial_state_sha256"])
            rows[arm] = measured
        if len(set(states)) != 1:
            raise ValueError("Arms did not start from identical model weights")

        single, extended = (
            experiment / family / "mixture/train",
            experiment / family / "mixture_double/train",
        )
        base, long = read(single / "base-budget.json"), read(extended / "base-budget.json")
        if base["sampled_sha256"] != long["sampled_sha256"]:
            raise ValueError("The mixed arms have different first-budget training draws")
        prefix_equal = base == long
        source_prefix = read(single / "history.json")
        extended_prefix = read(extended / "history.json")[: len(source_prefix)]
        prefix_equal = prefix_equal and source_prefix == extended_prefix
        if (
            read(single / "inputs.json")["normalization"]
            != read(extended / "inputs.json")["normalization"]
        ):
            raise ValueError("Mixed normalization changed between budgets")

        deltas = {}
        for stage in ("selected", "terminal"):
            deltas[stage] = {
                corpus: dict(
                    mixture_minus_native_points=100
                    * (
                        rows["mixture"][stage][corpus]["metrics"]["tetrads"]["score"]
                        - rows[corpus][stage][corpus]["metrics"]["tetrads"]["score"]
                    ),
                    doubled_minus_mixture_points=100
                    * (
                        rows["mixture_double"][stage][corpus]["metrics"]["tetrads"]["score"]
                        - rows["mixture"][stage][corpus]["metrics"]["tetrads"]["score"]
                    ),
                )
                for corpus in CORPORA
            }
        result["families"][family] = dict(
            arms=rows,
            deltas=deltas,
            identical_initial_states=True,
            mixed_first_budget_exact=prefix_equal,
            mixed_first_budget_sampling_exact=True,
            prefix_scope="If numerical trajectories differ, preserve all arms but do not claim exact nested continuation.",
            validation_recordings={c: len(data["references"][c]) for c in CORPORA},
        )
    return result


def export(experiment, plan_path, archive):
    """Verify both complete modes before exporting artifacts, never source audio/CQT."""
    plan = load_plan(plan_path)
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        summary = compare(experiment / mode, plan_path, device, smoke)
        btc.write_json(experiment / (mode + "-summary.json"), summary)
        expected = set(CORPORA)
        if set(summary["families"]) != {"btc", "ted"}:
            raise ValueError("Missing model family")
        for corpus in expected:
            frame = read(experiment / mode / "btc/mixture/train/inputs.json")[
                "validation_references"
            ][corpus]
            events = read(experiment / mode / "ted/mixture/train/inputs.json")[
                "validation_references"
            ][corpus]
            # Smoke intentionally uses a 108-frame F prefix and a native E crop.
            if not smoke and frame != events:
                raise ValueError("Frame/event validation references differ")
    allowed = {
        "smoke",
        "full",
        "smoke-summary.json",
        "full-summary.json",
        "inputs",
        "export_manifest.json",
    }
    if {p.name for p in experiment.iterdir()} - allowed:
        raise ValueError("Unexpected experiment files")
    for mode in ("smoke", "full"):
        if {p.name for p in (experiment / mode).iterdir()} != {"btc", "ted"}:
            raise ValueError("Unexpected model family folders")
        for family in ("btc", "ted"):
            root = experiment / mode / family
            if {p.name for p in root.iterdir()} != set(ARMS):
                raise ValueError("Unexpected arm folders")
            for arm in ARMS:
                if {p.name for p in (root / arm).iterdir()} != {"profile", "train"}:
                    raise ValueError("Unexpected profile/train folders")

    inputs = experiment / "inputs"
    expected_inputs = set()
    sources = {
        plan_path,
        Path("splits/guitarset-player-v1.csv"),
        Path("splits/swd-composition-v1.csv"),
    }
    for corpus, spec in plan["sources"].items():
        for family in ("btc", "ted"):
            sources.add(Path(spec[family + "_config"]))
            cfg = read(spec[family + "_config"])
            if family == "btc":
                sources.add(Path(cfg["data_config"]))
            cache = Path(spec[family + "_cache"])
            for name in ("metadata.json", "references.json", "index.json"):
                if (cache / name).is_file():
                    relative = Path("sources") / corpus / family / name
                    target = inputs / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cache / name, target)
                    expected_inputs.add(relative.as_posix())
    for path in sources:
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Export expects repository-relative source paths")
        target = inputs / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        expected_inputs.add(path.as_posix())
    if {
        p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()
    } != expected_inputs:
        raise ValueError("Unexpected input export inventory")

    files = [
        p
        for p in sorted(experiment.rglob("*"))
        if p.is_file() and p != experiment / "export_manifest.json"
    ]
    if any(p.suffix not in {".json", ".csv", ".pt", ".lab", ".npz"} for p in files):
        raise ValueError(
            "Unexpected export type; audio, native features and upstream source excluded"
        )
    btc.write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files + [experiment / "export_manifest.json"]:
            z.write(path, path.relative_to(experiment.parent))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Export ZIP CRC failed")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/baselines/mixture.json"))
    parser.add_argument("--family", choices=("btc", "ted"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        args.plan,
        args.family,
        args.arm,
        args.output,
        args.device,
        args.smoke,
        args.stage,
        args.profile,
    )
