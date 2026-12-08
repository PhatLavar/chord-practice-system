"""B20: fixed-budget sequence versus frame-supervised encoder warmup on NNLS24."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.data import chroma, nnls
from acr.data.guitarset.cqt import digest, frame_labels
from acr.data.multicorpus import read
from acr.evaluation.agreement import continuous, read_lab
from acr.evaluation.guitarset import timeline
from acr.experiments.baselines import billboard, mixture
from acr.training import btc, ted

PLAN = Path("configs/baselines/e-encoder-warmup.json")
CONDITIONS = ("sequence_prefix", "frame_prefix")
ENCODER_NAMES = ("ln_src_enc.", "enc_emb.", "position_emb_enc.", "ln_enc_1.", "encoder.")


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b20-three-corpus-encoder-warmup-v1"
        or tuple(plan["conditions"]) != CONDITIONS
        or plan["prefix_updates"] != 400
        or plan["sequence_updates"] != 1800
        or plan["selection_sources"] != ["billboard"]
        or plan["source_proportions"] != dict(guitarset=1, swd=1, billboard=2)
        or plan["frame_classes"] != 170
        or plan["frame_unknown_class"] != 169
        or plan["ignore_index"] != -100
        or plan["seed"] != 20261119
        or plan["prefix_learning_rate"] != 1e-5
        or plan["screen"]
        != dict(
            billboard_tetrads_gain_points=1.0,
            maximum_transfer_drop_points=1.0,
            maximum_billboard_boundary_f1_drop_points=0.0,
            boundary_tolerance_seconds=0.2,
        )
    ):
        raise ValueError("Expected the fixed B20 two-condition protocol")
    billboard.load_plan(Path(plan["billboard_plan"]))
    return plan


def frame_targets(bank, row):
    """Same raw references, 0.1-s frames; missing/OOV is X, padding is ignored."""
    corpus, number = row["feature"]
    original = bank.rows[corpus][number]
    if original["recording"] != row["recording"] or original["start"] != row["start"]:
        raise ValueError("Frame supervision address differs from event crop")
    ref = bank.references[corpus][row["recording"]]
    times = row["start"] + np.arange(257) / 10
    native_times, _ = bank.arrays[corpus][row["recording"]]
    valid = (
        (times < row["start"] + row["duration"] - 1e-9)
        & (times < ref["duration"])
        & (times <= native_times[-1] + nnls.STEP / nnls.RATE + 1e-8)
    )
    labels = frame_labels(times, ref["events"])
    labels[labels < 0] = 169
    labels[~valid] = -100
    if not valid.any():
        raise ValueError("Training crop contains no observed frame targets")
    return labels


def frame_step(model, head, optimizer, bank, rows, device, microbatch):
    if not rows or microbatch < 1:
        raise ValueError("Expected nonempty training rows and a positive microbatch")
    if any(row["partition"] != "train" for row in rows):
        raise ValueError("Encoder warmup may use training recordings only")
    targets = [frame_targets(bank, row) for row in rows]
    denominator = sum(int((target >= 0).sum()) for target in targets)
    model.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for start in range(0, len(rows), microbatch):
        chunk = rows[start : start + microbatch]
        x = torch.from_numpy(np.stack([bank[row["feature"]] for row in chunk])).to(device)
        y = torch.from_numpy(np.stack(targets[start : start + microbatch])).to(device)
        encoded = model._encoding(model.enc_embedding(spec_seq=x))
        logits = head(encoded)
        loss = F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum"
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite frame-prefix loss")
        (loss / denominator).backward()
        loss_sum += float(loss.detach())
    optimizer.step()
    return dict(loss_sum=loss_sum, units=denominator)


def part_hash(model, encoder):
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith(ENCODER_NAMES) == encoder:
            value.update(name.encode())
            value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


class Study(billboard.Study):
    def __init__(self, path, condition, smoke=False, prefix=None):
        self.warmup_path, self.warmup = Path(path), load_plan(path)
        if condition not in CONDITIONS:
            raise ValueError("Unknown B20 condition")
        self.condition, self.prefix = condition, Path(prefix) if prefix is not None else None
        super().__init__(Path(self.warmup["billboard_plan"]), smoke)

    def base_plan(self):
        plan = super().base_plan()
        plan.update(
            protocol=self.warmup["protocol"], warmup=self.warmup, scope=self.warmup["scope"]
        )
        return plan

    def configure(self, base, family, cfg, data, smoke):
        if family != "ted" or self.prefix is None:
            raise ValueError("B20 is E-only and needs a completed prefix stage")
        cfg, data, identity = super().configure(base, family, cfg, data, smoke)
        record = read(self.prefix / "run.json")
        expected = prefix_identity(self, cfg, data, record["identity"]["device"]["type"])
        mixture.complete(self.prefix, expected, "prefix")
        data["selection_sources"] = self.warmup["selection_sources"]
        identity.update(
            warmup=self.warmup,
            condition=self.condition,
            warmup_plan_sha256=digest(self.warmup_path),
            prefix_run_sha256=digest(self.prefix / "run.json"),
            prefix_state_sha256=record["terminal_state_sha256"],
            selection_sources=data["selection_sources"],
        )
        return cfg, data, identity

    def initialize(self, cfg, device, family):
        model, optimizer = super().initialize(cfg, device, family)
        saved = torch.load(self.prefix / "state.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        expected = read(self.prefix / "run.json")["terminal_state_sha256"]
        if ted.state_hash(model) != expected or optimizer.state:
            raise ValueError("Prefix transfer or fresh full-model Adam failed")
        model.frontend_backbone_sha256 = ted.state_hash(model)
        return model, optimizer


def prefix_settings(study):
    return dict(
        updates=1 if study.smoke else study.warmup["prefix_updates"],
        global_batch=4 if study.smoke else 32,
        microbatch=2 if study.smoke else 4,
    )


def prefix_identity(study, cfg, data, device):
    settings = prefix_settings(study)
    identity = mixture.experiment_identity(
        study.base_plan(), "ted", "billboard", device, study.smoke, settings
    )
    identity.update(
        condition=study.condition,
        model_config=cfg["model"],
        warmup_plan_sha256=digest(study.warmup_path),
        selection_uses_prefix=False,
        train_roster={
            c: [[r["recording"], r["crop"]] for r in data["train"][c]] for c in chroma.CORPORA
        },
    )
    return identity


def prefix_run(path, condition, output, device, smoke=False):
    study = Study(path, condition, smoke)
    base = study.base_plan()
    cfg, _ = mixture.effective(base, "ted", "billboard", smoke)
    cfg["model"]["d_src_enc"] = 24
    data = study.load_inputs(base, "ted", "billboard", smoke)
    expected = prefix_identity(study, cfg, data, device)
    if output.exists():
        return mixture.complete(output, expected, "prefix")
    output.mkdir(parents=True)
    record = dict(status="running", kind="prefix", identity=expected)
    btc.write_json(output / "run.json", record)
    model, optimizer = billboard.Study.initialize(study, cfg, device, "ted")
    record.update(
        initial_state_sha256=ted.state_hash(model),
        initial_encoder_sha256=part_hash(model, True),
        initial_nonencoder_sha256=part_hash(model, False),
    )
    settings = prefix_settings(study)
    head = None
    if condition == "frame_prefix":
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(ENCODER_NAMES))
        devices = list(range(torch.cuda.device_count())) if device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(study.warmup["seed"] + 173)
            head = nn.Linear(cfg["model"]["d_emb_enc"], 170).to(device)
        parameters = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        optimizer = torch.optim.Adam(
            parameters,
            lr=study.warmup["prefix_learning_rate"],
            betas=cfg["training"]["betas"],
            eps=cfg["training"]["eps"],
            weight_decay=cfg["training"]["weight_decay"],
        )
    for group in optimizer.param_groups:
        group["lr"] = study.warmup["prefix_learning_rate"]
    sampler = mixture.SourceSampler(
        {c: len(data["train"][c]) for c in chroma.CORPORA},
        list(chroma.CORPORA),
        study.warmup["seed"],
        study.warmup["source_proportions"],
    )
    exposure = {c: 0 for c in chroma.CORPORA}
    sampled = hashlib.sha256()
    history, loss_sum, units = [], 0.0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        for step in range(1, settings["updates"] + 1):
            draws = sampler.draw(settings["global_batch"])
            sampled.update(json.dumps(draws, separators=(",", ":")).encode())
            for corpus, _ in draws:
                exposure[corpus] += 1
            rows = [data["train"][c][i] for c, i in draws]
            if head is None:
                result = ted.token_loss(
                    model,
                    data["features"],
                    rows,
                    device,
                    settings["microbatch"],
                    optimizer,
                    len(rows),
                )
                trained = dict(loss_sum=result["loss"] * result["tokens"], units=result["tokens"])
            else:
                trained = frame_step(
                    model, head, optimizer, data["features"], rows, device, settings["microbatch"]
                )
            loss_sum += trained["loss_sum"]
            units += trained["units"]
            if step % 100 == 0 or step == settings["updates"]:
                row = dict(
                    update=step,
                    loss=loss_sum / units,
                    supervised_units=units,
                    units="frames" if head is not None else "tokens",
                    exposure=deepcopy(exposure),
                    sampled_sha256=sampled.hexdigest(),
                )
                history.append(row)
                btc.write_json(output / "history.json", history)
                print(json.dumps(dict(condition=condition, stage="prefix", **row)), flush=True)
                loss_sum, units = 0.0, 0
        record.update(
            terminal_state_sha256=ted.state_hash(model),
            terminal_encoder_sha256=part_hash(model, True),
            terminal_nonencoder_sha256=part_hash(model, False),
            exposure=exposure,
            sampled_sha256=sampled.hexdigest(),
        )
        if head is not None:
            if record["initial_nonencoder_sha256"] != record["terminal_nonencoder_sha256"]:
                raise ValueError("Frame warmup changed non-encoder weights")
            record["temporary_head_sha256"] = ted.state_hash(head)
        if record["initial_encoder_sha256"] == record["terminal_encoder_sha256"]:
            raise ValueError("Prefix produced no encoder update")
        torch.save(dict(state_dict=model.state_dict()), output / "state.pt")
        if device == "cuda":
            torch.cuda.synchronize()
        record.update(
            elapsed_seconds=time.perf_counter() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        btc.finish(output, record)
        return mixture.complete(output, expected, "prefix")
    except Exception as error:
        record.update(status="failed", error=str(error))
        btc.write_json(output / "run.json", record)
        raise


def run(path, condition, output, device, smoke=False, stage="train", profile=None, prefix=None):
    if stage == "prefix":
        return prefix_run(path, condition, Path(output), device, smoke)
    return mixture.run(
        path,
        "ted",
        "billboard",
        Path(output),
        device,
        smoke,
        stage,
        profile,
        frontend=Study(path, condition, smoke, prefix),
    )


def boundary_summary(folder, references, tolerance):
    """Same chronological one-to-one count used by the earlier B13 audit."""
    reference_count = predicted_count = matched = 0
    for rid, ref in references.items():
        ri, rl = timeline(ref["events"], ref["duration"], [r["value"] for r in ref["events"]], "X")
        ri, _ = continuous(ri, rl, ref["duration"])
        pi, pl = read_lab((folder / (rid + ".lab")).read_bytes())
        pi, _ = continuous(pi, pl, ref["duration"])
        rb, pb = ri[1:, 0], pi[1:, 0]
        i = j = 0
        while i < len(rb) and j < len(pb):
            if pb[j] < rb[i] - tolerance:
                j += 1
            elif rb[i] < pb[j] - tolerance:
                i += 1
            else:
                i += 1
                j += 1
                matched += 1
        reference_count += len(rb)
        predicted_count += len(pb)
    return dict(
        reference=reference_count,
        predicted=predicted_count,
        matched=matched,
        f1=(
            2 * matched / (reference_count + predicted_count)
            if reference_count + predicted_count
            else None
        ),
    )


def compare(root, path, device, smoke=False):
    root, plan = Path(root), load_plan(path)
    result = dict(plan=plan, smoke=smoke, conditions={}, boundaries={})
    prefixes, histories, snapshots = [], [], []
    for condition in CONDITIONS:
        folder = root / condition
        if any(
            not (folder / stage / "run.json").is_file() for stage in ("prefix", "profile", "train")
        ):
            raise ValueError(
                "Comparison requires both completed conditions; it never launches a missing stage"
            )
        prefixes.append(run(path, condition, folder / "prefix", device, smoke, "prefix"))
        for stage in ("profile", "train"):
            run(
                path,
                condition,
                folder / stage,
                device,
                smoke,
                stage,
                folder / "profile" if stage == "train" else None,
                folder / "prefix",
            )
        measured = read(folder / "train/metrics.json")
        result["conditions"][condition] = measured
        inputs = read(folder / "train/inputs.json")
        snapshots.append(inputs)
        histories.append(read(folder / "train/history.json"))
        settings = read(folder / "train/run.json")["identity"]["effective"]
        for row in histories[-1]:
            if set(row["per_corpus_selection"]) != {"billboard"}:
                raise ValueError("B20 selection must use Billboard only")
            for corpus, weight in plan["source_proportions"].items():
                expected = row["update"] * settings["global_batch"] * weight // 4
                if row["exposure"][corpus]["examples"] != expected:
                    raise ValueError("Main source exposure differs from the declared budget")
        result["boundaries"][condition] = boundary_summary(
            folder / "train/selected/billboard",
            inputs["validation_references"]["billboard"],
            plan["screen"]["boundary_tolerance_seconds"],
        )
        if (
            read(folder / "train/run.json")["initial_state_sha256"]
            != prefixes[-1]["terminal_state_sha256"]
        ):
            raise ValueError("Sequence stage did not load its own prefix")
    for key in ("initial_state_sha256", "sampled_sha256", "exposure"):
        if prefixes[0][key] != prefixes[1][key]:
            raise ValueError("Paired prefix differs: " + key)
    for corpus, weight in plan["source_proportions"].items():
        settings = prefixes[0]["identity"]["effective"]
        if (
            prefixes[0]["exposure"][corpus]
            != settings["updates"] * settings["global_batch"] * weight // 4
        ):
            raise ValueError("Prefix source exposure differs from the declared budget")
    if snapshots[0] != snapshots[1]:
        raise ValueError("Paired sequence-stage inputs differ")
    for a, b in zip(*histories, strict=True):
        for key in ("sampled_sha256", "exposure", "learning_rate", "update"):
            if a[key] != b[key]:
                raise ValueError("Paired sequence-stage budget/draws differ")
    deltas = {
        c: 100
        * (
            result["conditions"]["frame_prefix"]["selected"][c]["metrics"]["tetrads"]["score"]
            - result["conditions"]["sequence_prefix"]["selected"][c]["metrics"]["tetrads"]["score"]
        )
        for c in chroma.CORPORA
    }
    boundary_delta = 100 * (
        result["boundaries"]["frame_prefix"]["f1"] - result["boundaries"]["sequence_prefix"]["f1"]
    )
    screen = plan["screen"]
    result.update(
        selected_tetrads_delta_points=deltas,
        billboard_boundary_f1_delta_points=boundary_delta,
        screen_pass=(
            deltas["billboard"] >= screen["billboard_tetrads_gain_points"]
            and min(deltas[c] for c in ("guitarset", "swd"))
            >= -screen["maximum_transfer_drop_points"]
            and boundary_delta >= -screen["maximum_billboard_boundary_f1_drop_points"]
        ),
        matched=dict(
            prefix_initialization=True,
            inputs=True,
            prefix_draws=True,
            sequence_draws=True,
            sequence_schedule=True,
            updates_per_condition=3 if smoke else 2200,
            total_updates=6 if smoke else 4400,
        ),
    )
    btc.write_json(root / "comparison.json", result)
    return result


def export(experiment, path, destination):
    experiment, destination = Path(experiment), Path(destination)
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    if destination.resolve().is_relative_to(experiment.resolve()):
        raise ValueError("ZIP destination must be outside the experiment")
    if destination.exists() or weights.exists():
        raise FileExistsError("Preserve existing exports")
    plan = load_plan(path)
    for mode, smoke in (("smoke", True), ("full", False)):
        compare(experiment / mode, path, "cpu" if smoke else "cuda", smoke)
    snapshots = {
        Path(path),
        Path(plan["billboard_plan"]),
        Path("notebooks/baselines/b20_e_encoder_warmup.ipynb"),
        Path("tests/test_encoder_warmup.py"),
        Path("docs/baselines/E_ENCODER_WARMUP.md"),
        Path("docs/baselines/E_ENCODER_WARMUP-VIE.md"),
        Path("src/acr/vendor/btc/LICENSE"),
        Path("src/acr/vendor/btc/UPSTREAM.json"),
        Path("pyproject.toml"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("reports/baselines/ted-source.json"),
    }
    snapshots.update(Path("src/acr").rglob("*.py"))
    old = billboard.Study(Path(plan["billboard_plan"])).base_plan()
    snapshots.update(Path(s) for s in read(plan["billboard_plan"])["split_sha256_lf"])
    snapshots.add(Path(old["study"]["admission_config"]))
    snapshots.add(Path(old["study"]["mixture_config"]))
    for spec in old["sources"].values():
        snapshots.update(Path(value) for key, value in spec.items() if key.endswith("_config"))
        snapshots.add(Path(read(spec["btc_config"])["data_config"]))
    for smoke in (True, False):
        for corpus in chroma.CORPORA:
            snapshots.update(
                chroma.cache_path(read(plan["billboard_plan"]), corpus, smoke) / name
                for name in ("metadata.json", "references.json", "index.json", "audio.json")
            )
    for source in snapshots:
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Snapshot must stay repository relative")
        target = experiment / "inputs" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if {
        p.relative_to(experiment / "inputs").as_posix()
        for p in (experiment / "inputs").rglob("*")
        if p.is_file()
    } != {p.as_posix() for p in snapshots}:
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
        raise ValueError("Unexpected result export artifact")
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
                raise ValueError("Export CRC failed")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("prefix", "profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        args.plan,
        args.condition,
        args.output,
        args.device,
        args.smoke,
        args.stage,
        args.profile,
        args.prefix,
    )
