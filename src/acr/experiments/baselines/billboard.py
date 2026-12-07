"""B5 fixed-budget F/E controls with a shared NNLS-1 frontend and auxiliary Billboard."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import zipfile

from acr.data import chroma
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.experiments.baselines import mixture
from acr.training import btc, ted

PLAN = Path("configs/baselines/billboard-mixture.json")


def load_plan(path):
    plan = read(path)
    if plan["protocol"] != "b5-three-corpus-nnls1-v1" or plan["seed"] != 20261119:
        raise ValueError("Expected the prespecified one-seed B5 screen")
    expected = {
        "control": dict(
            sources=["guitarset", "swd"], proportions=dict(guitarset=1, swd=1), budget_multiplier=1
        ),
        "billboard": dict(
            sources=list(chroma.CORPORA),
            proportions=dict(guitarset=1, swd=1, billboard=2),
            budget_multiplier=1,
        ),
    }
    if (
        plan["arms"] != expected
        or plan["selection_sources"] != ["guitarset", "swd"]
        or plan["normalization_sources"] != ["guitarset", "swd"]
    ):
        raise ValueError(
            "Do not change source allocation, selection or shared normalization silently"
        )
    for key in ("cache_root", "tools_root"):
        value = Path(plan[key])
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("Use repository-relative cache/tool roots")
    mixture.load_plan(plan["mixture_config"])
    return plan


class Study:
    def __init__(self, path, smoke=False):
        self.path, self.plan = Path(path), load_plan(path)
        self.smoke = smoke

    def base_plan(self):
        base = deepcopy(mixture.load_plan(self.plan["mixture_config"]))
        base.update(
            protocol=self.plan["protocol"],
            seed=self.plan["seed"],
            arms=self.plan["arms"],
            study=self.plan,
            sampling="uniform with replacement within source; exact declared source proportions",
            frame_normalization="one pooled scalar fitted on GuitarSet/SWD train only; shared across arms",
            scope=self.plan["scope"],
        )
        base["sources"]["billboard"] = deepcopy(base["sources"]["guitarset"])
        # Both families share the mode-specific native NNLS recording cache.
        for corpus in chroma.CORPORA:
            for family in ("btc", "ted"):
                base["sources"][corpus][family + "_cache"] = str(
                    chroma.cache_path(self.plan, corpus, self.smoke)
                )
        return base

    def load_inputs(self, base, family, arm, smoke):
        return chroma.inputs(self.plan, family, arm, smoke)

    def configure(self, base, family, cfg, data, smoke):
        cfg["model"]["feature_size" if family == "btc" else "d_src_enc"] = 24
        cfg["frontend_condition"] = "whole-record-nnls1"
        return (
            cfg,
            data,
            dict(
                plan=self.plan,
                plan_sha256=digest(self.path),
                admission_config_sha256=digest(Path(self.plan["admission_config"])),
                model_config=cfg["model"],
                selection_sources=self.plan["selection_sources"],
                normalization_sources=self.plan["normalization_sources"],
                frame_export="argmax decisions and event CSV diagnostics; 170-way logits omitted",
            ),
        )

    def initialize(self, cfg, device, family):
        model, optimizer = (btc if family == "btc" else ted).initialize(cfg, device)
        model.frontend_backbone_sha256 = ted.state_hash(model)
        return model, optimizer


def run(path, family, arm, output, device, smoke=False, stage="train", profile=None):
    study = Study(path, smoke)
    return mixture.run(path, family, arm, output, device, smoke, stage, profile, frontend=study)


def compare(experiment, path, device, smoke=False):
    plan = load_plan(path)
    result = dict(plan=plan, smoke=smoke, families={})
    for family in ("btc", "ted"):
        metrics, initial, inputs = {}, [], []
        for arm in plan["arms"]:
            root = experiment / arm / family
            for stage in ("profile", "train"):
                if not (root / stage / "run.json").is_file():
                    raise ValueError("Cannot export an incomplete matrix")
                run(
                    path,
                    family,
                    arm,
                    root / stage,
                    device,
                    smoke,
                    stage,
                    root / "profile" if stage == "train" else None,
                )
            record = read(root / "train/run.json")
            initial.append(record["initial_state_sha256"])
            inputs.append(read(root / "train/inputs.json"))
            metrics[arm] = read(root / "train/metrics.json")
            settings = record["identity"]["effective"]
            weights = plan["arms"][arm]["proportions"]
            for row in read(root / "train/history.json"):
                for corpus in chroma.CORPORA:
                    expected = (
                        row["update"]
                        * settings["global_batch"]
                        * weights.get(corpus, 0)
                        // sum(weights.values())
                    )
                    if row["exposure"][corpus]["examples"] != expected:
                        raise ValueError("Declared source exposure differs from recorded training")
        if initial[0] != initial[1] or inputs[0] != inputs[1]:
            raise ValueError("Data/normalization/initialization differs across matched arms")
        if family == "btc" and any(
            not rid.startswith(("guitarset/", "swd/"))
            for rid in inputs[0]["normalization"]["train_ids"]
        ):
            raise ValueError("Billboard or validation influenced the shared scalar")
        deltas = {
            stage: {
                corpus: {
                    metric: 100
                    * (
                        metrics["billboard"][stage][corpus]["metrics"][metric]["score"]
                        - metrics["control"][stage][corpus]["metrics"][metric]["score"]
                    )
                    for metric in ("root", "majmin", "triads", "tetrads")
                }
                for corpus in chroma.CORPORA
            }
            for stage in ("selected", "terminal")
        }
        result["families"][family] = dict(
            arms=metrics,
            billboard_minus_control_points=deltas,
            matched_initialization=True,
            shared_normalization_and_validation=True,
        )
    return result


def export(experiment, path, destination):
    plan = load_plan(path)
    if Path(destination).resolve().is_relative_to(experiment.resolve()):
        raise ValueError("ZIP destination must be outside the experiment")
    allowed = {
        "smoke",
        "full",
        "inputs",
        "smoke-summary.json",
        "full-summary.json",
        "export_manifest.json",
    }
    if {p.name for p in experiment.iterdir()} - allowed:
        raise ValueError("Unexpected experiment inventory")
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        btc.write_json(
            experiment / (mode + "-summary.json"), compare(experiment / mode, path, device, smoke)
        )
    paths = {
        path,
        Path(plan["mixture_config"]),
        Path(plan["admission_config"]),
        *Path("src/acr").rglob("*.py"),
        *Path("splits").glob("*.csv"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("src/acr/vendor/btc/LICENSE"),
        Path("src/acr/vendor/btc/UPSTREAM.json"),
        Path("reports/baselines/ted-source.json"),
        Path("docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION.md"),
        Path("docs/baselines/BILLBOARD_MIXTURE_INSTRUCTION-VIE.md"),
    }
    source = mixture.load_plan(plan["mixture_config"])
    for spec in source["sources"].values():
        for family in ("btc", "ted"):
            config = Path(spec[family + "_config"])
            paths.add(config)
            if family == "btc":
                paths.add(Path(read(config)["data_config"]))
    for smoke in (False, True):
        for corpus in chroma.CORPORA:
            paths.update(
                chroma.cache_path(plan, corpus, smoke) / name
                for name in ("metadata.json", "references.json", "index.json", "audio.json")
            )
    snapshot = experiment / "inputs"
    for source in sorted(paths):
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Source snapshot paths must remain repository-relative")
        target = snapshot / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()} != {
        p.as_posix() for p in paths
    }:
        raise ValueError("Unexpected source snapshot artifacts")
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
        raise ValueError("Unexpected export type")
    btc.write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    destination = Path(destination)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files + [experiment / "export_manifest.json"]:
            archive.write(file, file.relative_to(experiment.parent))
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    checkpoints = sorted((experiment / "full").glob("*/*/train/best.pt"))
    if len(checkpoints) != 4:
        raise ValueError("Expected four selected full weights")
    with zipfile.ZipFile(weights, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in checkpoints:
            archive.write(file, file.relative_to(experiment.parent))
    for file in (destination, weights):
        with zipfile.ZipFile(file) as archive:
            if archive.testzip() is not None:
                raise ValueError("Export CRC failed")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--family", choices=("btc", "ted"), required=True)
    parser.add_argument("--arm", choices=("control", "billboard"), required=True)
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
