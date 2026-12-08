"""Matched E target-policy experiment using the original B14 feature banks."""

import argparse
from pathlib import Path
import zipfile

import torch

from acr.data import teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import target_summary, teacher_forced
from acr.experiments.baselines import mixture, recipes
from acr.models.ted import load_author
from acr.training.btc import write_json
from acr.training.ted import state_hash


class Study(recipes.Study):
    def __init__(self, path, policy, smoke=False):
        if policy not in ("strict", "backoff"):
            raise ValueError("Expected strict or backoff policy")
        super().__init__(path, "chroma_control", smoke)
        self.policy = policy

    def base_plan(self):
        plan = super().base_plan()
        plan["protocol"] = "b6-e-target-policy-paired-v1"
        plan["scope"] = "E strict versus exact-then-base on common eligible crops"
        return plan

    def load_inputs(self, base, family, arm, smoke):
        inputs = super().load_inputs(base, family, arm, smoke)
        for corpus in data.CORPORA:
            cache = data.cache_path(self.plan, corpus, smoke)
            references = read(cache / "references.json")
            rows = read(cache / "index.json")
            paired = paired_rows(rows, references)[self.policy]
            for part in ("train", "validation"):
                available = {(row["recording"], row["crop"]): row for row in inputs[part][corpus]}
                output = []
                for row in paired[part]:
                    key = (row["recording"], row["crop"])
                    if key not in available:
                        raise ValueError("Paired row is absent from sealed feature bank")
                    output.append(dict(available[key], tokens=row["tokens"]))
                inputs[part][corpus] = output
        return inputs

    def configure(self, base, family, cfg, inputs, smoke):
        cfg, inputs, identity = super().configure(base, family, cfg, inputs, smoke)
        identity["target_policy"] = self.policy
        identity["training_targets"] = {
            corpus: target_summary(inputs["train"][corpus]) for corpus in data.CORPORA
        }
        identity["train_slots"] = {
            corpus: [[r["recording"], r["crop"]] for r in inputs["train"][corpus]]
            for corpus in data.CORPORA
        }
        identity["selection_slots"] = {
            corpus: [
                [r["recording"], r["crop"]]
                for r in inputs["validation"][corpus]
                if r["tokens"] is not None
            ]
            for corpus in data.CORPORA
        }
        return cfg, inputs, identity


def run(path, policy, output, device, smoke=False, stage="train", profile=None):
    return mixture.run(
        path,
        "ted",
        "mixture",
        Path(output),
        device,
        smoke,
        stage,
        profile,
        frontend=Study(path, policy, smoke),
    )


def diagnose(folder, path, policy, smoke):
    record = read(folder / "train/run.json")
    study = Study(path, policy, smoke)
    inputs = study.load_inputs(study.base_plan(), "ted", "mixture", smoke)
    cfg = read(record["identity"]["plan"]["sources"]["guitarset"]["ted_config"])
    torch.set_num_threads(4)
    model = load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
        **record["identity"]["frontend"]["model_config"]
    )
    saved = torch.load(folder / "train/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    before = state_hash(model)
    if before != read(folder / "train/metrics.json")["selected_state_sha256"]:
        raise ValueError("Selected diagnostic checkpoint differs")
    result = dict(checkpoint_sha256=digest(folder / "train/best.pt"), corpora={})
    for corpus in data.CORPORA:
        predictions = read(folder / "train/selected" / corpus / "crops.json")
        indexed = {(r["recording"], r["crop"]): r for r in predictions}
        targets = [r for r in inputs["validation"][corpus] if r["tokens"] is not None]
        observed = [
            decode_events(r["tokens"], r["duration"], vocabulary_size=289) for r in predictions
        ]
        result["corpora"][corpus] = dict(
            teacher_forced=teacher_forced(model, inputs["features"], targets, indexed),
            validation_crops=len(predictions),
            single_X_crops=sum(len(e) == 1 and e[0][2] < 0 for e in observed),
            predicted_X_seconds=sum(b - a for events in observed for a, b, c in events if c < 0),
        )
    if state_hash(model) != before:
        raise ValueError("Diagnostic changed selected model")
    return result


def compare(root, path, device, smoke=False):
    result = {"conditions": {}, "diagnostics": {}}
    records, histories = {}, {}
    for policy in ("strict", "backoff"):
        folder = root / policy
        for stage in ("profile", "train"):
            run(
                path,
                policy,
                folder / stage,
                device,
                smoke,
                stage,
                folder / "profile" if stage == "train" else None,
            )
        records[policy] = read(folder / "train/run.json")
        histories[policy] = read(folder / "train/history.json")
        result["conditions"][policy] = read(folder / "train/metrics.json")
        result["diagnostics"][policy] = diagnose(folder, path, policy, smoke)
    a, b = (records[p] for p in ("strict", "backoff"))
    if a["initial_state_sha256"] != b["initial_state_sha256"]:
        raise ValueError("Initial weights differ")
    for key in ("train_slots", "selection_slots"):
        if a["identity"]["frontend"][key] != b["identity"]["frontend"][key]:
            raise ValueError("Paired roster differs: " + key)
    for left, right in zip(histories["strict"], histories["backoff"], strict=True):
        if left["sampled_sha256"] != right["sampled_sha256"]:
            raise ValueError("Sampling streams differ")
    result["matched"] = dict(initial_state=True, roster=True, draws=True)
    return result


def export(
    root, path, destination, *, conditions=("strict", "backoff"), compare_fn=None, extra_inputs=()
):
    """Export results and selected weights separately after both matrices validate."""
    root, destination = Path(root), Path(destination)
    if (
        destination.exists()
        or destination.with_name(destination.stem + "-checkpoints.zip").exists()
    ):
        raise FileExistsError("Preserve existing results archives")
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive must be outside experiment directory")
    compare_fn = compare if compare_fn is None else compare_fn
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        write_json(root / (mode + "-summary.json"), compare_fn(root / mode, path, device, smoke))
    plan = data.load_plan(path)
    inputs = root / "inputs"
    if inputs.exists():
        raise FileExistsError("Preserve existing input snapshot")
    paths = {
        Path(path),
        Path(plan["mixture_config"]),
        *Path("src/acr").rglob("*.py"),
        *Path("splits").glob("*.csv"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("reports/baselines/ted-source.json"),
        *(Path(p) for p in extra_inputs),
    }
    for spec in mixture.load_plan(plan["mixture_config"])["sources"].values():
        for family in ("btc", "ted"):
            config = Path(spec[family + "_config"])
            paths.add(config)
            if family == "btc":
                paths.add(Path(read(config)["data_config"]))
    for smoke in (True, False):
        for corpus in data.CORPORA:
            paths.update(
                data.cache_path(plan, corpus, smoke) / name
                for name in ("metadata.json", "index.json", "references.json", "audio.json")
            )
    import shutil

    for source in sorted(paths):
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Invalid snapshot path")
        target = inputs / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".pt" and p.name != "export_manifest.json"
    ]
    write_json(
        root / "export_manifest.json", {p.relative_to(root).as_posix(): digest(p) for p in files}
    )
    weights = [root / "full" / policy / "train/best.pt" for policy in conditions]
    weight_archive = destination.with_name(destination.stem + "-checkpoints.zip")
    for archive_path, members in (
        (destination, files + [root / "export_manifest.json"]),
        (weight_archive, weights),
    ):
        with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED) as archive:
            for member in members:
                archive.write(member, member.relative_to(root.parent))
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Export CRC failed")
    return destination, weight_archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=data.PLAN)
    parser.add_argument("--policy", choices=("strict", "backoff"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.policy, args.output, args.device, args.smoke, args.stage, args.profile)
