"""B6 E-only paired representation/frozen waveform augmentation screen."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import zipfile

import torch

from acr.data import teacher_recipes as data
from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import target_summary, teacher_forced
from acr.models.ted import load_author
from acr.training.ted import state_hash
from acr.experiments.baselines import mixture
from acr.experiments.baselines.frontends import Frontend
from acr.training.btc import write_json


class Study(Frontend):
    def __init__(self, path, condition, smoke=False):
        self.path, self.plan = Path(path), data.load_plan(path)
        if condition not in self.plan["conditions"]:
            raise ValueError("Unknown E recipe condition")
        self.recipe = condition
        self.condition = condition.split("_")[0]
        self.smoke = smoke

    def base_plan(self):
        base = deepcopy(mixture.load_plan(self.plan["mixture_config"]))
        base.update(
            protocol=self.plan["protocol"],
            seed=self.plan["seed"],
            study=self.plan,
            augmentation="none" if self.recipe.endswith("_control") else self.plan["augmentation"],
            scope=self.plan["scope"],
        )
        for corpus in data.CORPORA:
            for family in ("btc", "ted"):
                base["sources"][corpus][family + "_cache"] = data.cache_path(
                    self.plan, corpus, self.smoke
                ).as_posix()
        return base

    def load_inputs(self, base, family, arm, smoke):
        if family != "ted" or arm != "mixture":
            raise ValueError("B6 is an E-only two-source study")
        return data.inputs(self.plan, self.recipe, smoke)

    def configure(self, base, family, cfg, inputs, smoke):
        cfg["model"]["d_src_enc"] = 144 if self.condition == "cqt" else 24
        cfg["frontend_condition"] = self.recipe
        return (
            cfg,
            inputs,
            dict(
                plan=self.plan,
                plan_sha256=digest(self.path),
                condition=self.recipe,
                model_config=cfg["model"],
                training_targets={c: target_summary(inputs["train"][c]) for c in data.CORPORA},
                train_slots={
                    c: [[r["recording"], r["crop"]] for r in inputs["train"][c]]
                    for c in data.CORPORA
                },
            ),
        )


def run(path, condition, output, device, smoke=False, stage="train", profile=None):
    return mixture.run(
        path,
        "ted",
        "mixture",
        output,
        device,
        smoke,
        stage,
        profile,
        frontend=Study(path, condition, smoke),
    )


def diagnose_selected(folder, path, condition, smoke):
    """Frozen CPU diagnostics on original validation only; never a selection criterion."""
    destination = folder / "diagnostics.json"
    record = read(folder / "train/run.json")
    expected = dict(
        checkpoint_sha256=digest(folder / "train/best.pt"),
        run_manifest_sha256=digest(folder / "train/run.json"),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )
    if destination.exists():
        result = read(destination)
        if result["identity"] != expected:
            raise ValueError("Frozen diagnostic identity differs")
        return result
    plan = data.load_plan(path)
    torch.set_num_threads(4)
    inputs = data.inputs(plan, condition, smoke)
    cfg = read(record["identity"]["plan"]["sources"]["guitarset"]["ted_config"])
    model = load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
        **record["identity"]["frontend"]["model_config"]
    )
    saved = torch.load(folder / "train/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    before = state_hash(model)
    if before != read(folder / "train/metrics.json")["selected_state_sha256"]:
        raise ValueError("Diagnostic loaded a different selected state")
    result = dict(
        identity=expected,
        scope="CPU frozen selected model; gold-prefix token diagnostics and saved full-validation free-running behavior; no optimization or reselection.",
        corpora={},
    )
    for corpus in data.CORPORA:
        predictions = read(folder / "train/selected" / corpus / "crops.json")
        indexed = {(r["recording"], r["crop"]): r for r in predictions}
        targets = [r for r in inputs["validation"][corpus] if r["tokens"] is not None]
        tf = teacher_forced(model, inputs["features"], targets, indexed)
        seconds = X_seconds = 0.0
        single_X = 0
        for row in predictions:
            events = decode_events(row["tokens"], row["duration"], vocabulary_size=289)
            seconds += row["duration"]
            X_seconds += sum(b - a for a, b, c in events if c < 0)
            single_X += int(len(events) == 1 and events[0][2] < 0)
        result["corpora"][corpus] = dict(
            teacher_forced=tf,
            validation_crops=len(predictions),
            generated_single_X_crops=single_X,
            predicted_X_seconds=X_seconds,
            reference_seconds=seconds,
        )
    if state_hash(model) != before:
        raise ValueError("Diagnostic changed selected weights")
    result["state_unchanged"] = True
    write_json(destination, result)
    return result


def compare(experiment, path, device, smoke=False):
    plan = data.load_plan(path)
    result = dict(plan=plan, smoke=smoke, conditions={})
    records, inputs = {}, {}
    for condition in plan["conditions"]:
        folder = experiment / condition
        for stage in ("profile", "train"):
            if not (folder / stage / "run.json").is_file():
                raise ValueError("Cannot compare an incomplete recipe matrix")
            run(
                path,
                condition,
                folder / stage,
                device,
                smoke,
                stage,
                folder / "profile" if stage == "train" else None,
            )
        records[condition] = read(folder / "train/run.json")
        inputs[condition] = read(folder / "train/inputs.json")
        result["conditions"][condition] = read(folder / "train/metrics.json")
        result.setdefault("selected_diagnostics", {})[condition] = diagnose_selected(
            folder, path, condition, smoke
        )
        record = records[condition]
        for row in read(folder / "train/history.json"):
            for corpus in data.CORPORA:
                if (
                    row["exposure"][corpus]["examples"]
                    != row["update"] * record["identity"]["effective"]["global_batch"] // 2
                ):
                    raise ValueError("Unexpected source-example exposure")
    if any(value != next(iter(inputs.values())) for value in inputs.values()):
        raise ValueError("Validation references/cache metadata differ across conditions")
    backbones = {r["frontend_backbone_sha256"] for r in records.values()}
    if len(backbones) != 1:
        raise ValueError("Same-shape backbone initialization differs")
    for representation in ("cqt", "chroma"):
        a, b = (representation + "_" + policy for policy in ("control", "augmented"))
        if records[a]["initial_state_sha256"] != records[b]["initial_state_sha256"]:
            raise ValueError("Within-representation initialization differs")
    slots = [r["identity"]["frontend"]["train_slots"] for r in records.values()]
    if any(value != slots[0] for value in slots):
        raise ValueError("Augmentation changed training slot membership/order")
    histories = [read(experiment / c / "train/history.json") for c in plan["conditions"]]
    for rows in zip(*histories, strict=True):
        if any(row["sampled_sha256"] != rows[0]["sampled_sha256"] for row in rows):
            raise ValueError("Logical source-slot sampling differs")
    result["matched_checks"] = dict(
        shared_validation=True,
        shared_backbone=True,
        paired_initialization=True,
        logical_slot_sampling=True,
    )
    result["augmented_minus_control_points"] = {
        representation: {
            endpoint: {
                corpus: {
                    metric: 100
                    * (
                        result["conditions"][representation + "_augmented"][endpoint][corpus][
                            "metrics"
                        ][metric]["score"]
                        - result["conditions"][representation + "_control"][endpoint][corpus][
                            "metrics"
                        ][metric]["score"]
                    )
                    for metric in ("root", "majmin", "triads", "tetrads")
                }
                for corpus in data.CORPORA
            }
            for endpoint in ("selected", "terminal")
        }
        for representation in ("cqt", "chroma")
    }
    return result


def export(experiment, path, destination):
    if Path(destination).resolve().is_relative_to(experiment.resolve()):
        raise ValueError("Archive destination must be outside the experiment")
    plan = data.load_plan(path)
    allowed = {
        "smoke",
        "full",
        "inputs",
        "smoke-summary.json",
        "full-summary.json",
        "export_manifest.json",
    }
    if {p.name for p in experiment.iterdir()} - allowed:
        raise ValueError("Unexpected experiment artifacts")
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        write_json(
            experiment / (mode + "-summary.json"), compare(experiment / mode, path, device, smoke)
        )
    paths = {
        Path(path),
        Path(plan["mixture_config"]),
        *Path("src/acr").rglob("*.py"),
        *Path("splits").glob("*.csv"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("src/acr/vendor/btc/LICENSE"),
        Path("src/acr/vendor/btc/UPSTREAM.json"),
        Path("reports/baselines/ted-source.json"),
        Path("docs/baselines/E_AUGMENTATION_INSTRUCTION.md"),
        Path("docs/baselines/E_AUGMENTATION_INSTRUCTION-VIE.md"),
    }
    base = mixture.load_plan(plan["mixture_config"])
    for spec in base["sources"].values():
        for family in ("btc", "ted"):
            config = Path(spec[family + "_config"])
            paths.add(config)
            if family == "btc":
                paths.add(Path(read(config)["data_config"]))
    for smoke in (False, True):
        for corpus in data.CORPORA:
            paths.update(
                data.cache_path(plan, corpus, smoke) / name
                for name in ("metadata.json", "index.json", "references.json", "audio.json")
            )
    snapshot = experiment / "inputs"
    for source in sorted(paths):
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Snapshot paths must remain repository-relative")
        target = snapshot / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()} != {
        p.as_posix() for p in paths
    }:
        raise ValueError("Unexpected snapshot artifacts")
    files = [
        p
        for p in sorted(experiment.rglob("*"))
        if p.is_file() and p.suffix != ".pt" and p.name != "export_manifest.json"
    ]
    if any(
        p.suffix not in {".json", ".csv", ".lab", ".npz", ".py", ".md", ".txt"}
        and p.name != "LICENSE"
        for p in files
    ):
        raise ValueError("Unexpected export file type")
    write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    destination = Path(destination)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files + [experiment / "export_manifest.json"]:
            archive.write(p, p.relative_to(experiment.parent))
    selected = sorted((experiment / "full").glob("*/train/best.pt"))
    if len(selected) != 4:
        raise ValueError("Expected four selected E checkpoints")
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    with zipfile.ZipFile(weights, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in selected:
            archive.write(p, p.relative_to(experiment.parent))
    for p in (destination, weights):
        with zipfile.ZipFile(p) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP CRC failed")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=data.PLAN)
    parser.add_argument("--condition", choices=data.load_plan()["conditions"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.condition, args.output, args.device, args.smoke, args.stage, args.profile)
