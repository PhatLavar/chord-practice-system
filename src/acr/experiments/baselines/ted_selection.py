"""One E trajectory, two prespecified checkpoint criteria; no student or recipe sweep."""

import argparse
import hashlib
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import torch

from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import CORPORA, read
from acr.experiments.baselines import mixture
from acr.training import btc, ted


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b3-ted-checkpoint-selection-v1"
        or plan["family"] != "ted"
        or plan["arm"] != "mixture"
        or plan["control"] != "earliest strict minimum equal-corpus validation token CE"
        or plan["candidate"]
        != "earliest strict maximum equal-corpus free-running validation Tetrads"
        or hashlib.sha256(Path(plan["base_plan"]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != plan["base_plan_sha256_lf"]
    ):
        raise ValueError("Changed E selection protocol")
    mixture.load_plan(Path(plan["base_plan"]))
    return plan


def recognition_value(result):
    if set(result) != set(CORPORA):
        raise ValueError("Both validation corpora are required")
    values = {c: result[c]["metrics"]["tetrads"]["score"] for c in CORPORA}
    if any(v is None or not np.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Missing finite recognition score")
    return float(np.mean(list(values.values()))), values


class RecognitionSelection:
    """Observe existing weights without touching optimization, sampling or RNG state."""

    def __init__(self, plan):
        self.plan = plan
        self.best = None
        self.best_update = None

    def observe(self, model, data, device, output, step, max_tokens):
        started = time.perf_counter()
        (output / "checks").mkdir(exist_ok=True)
        result = mixture.recognize(
            model, data, "ted", device, output / "checks" / f"u{step:06d}", max_tokens
        )
        value, per_corpus = recognition_value(result)
        improved = self.best is None or value > self.best
        if improved:
            self.best, self.best_update = value, step
            torch.save(
                dict(state_dict=model.state_dict(), update=step, selection=value),
                output / "best-recognition.pt",
            )
        return dict(
            value=value,
            per_corpus=per_corpus,
            selected=improved,
            best_update=self.best_update,
            state_sha256=ted.state_hash(model),
            elapsed_seconds=time.perf_counter() - started,
        )

    def finalize(self, model, data, device, output, max_tokens, microbatch):
        saved = torch.load(output / "best-recognition.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        selected = mixture.recognize(
            model, data, "ted", device, output / "recognition-selected", max_tokens
        )
        value, per_corpus = recognition_value(selected)
        if value != self.best or saved["update"] != self.best_update:
            raise ValueError("Recognition-selected checkpoint did not reproduce its score")
        ce, ce_per_corpus = mixture.monitor(model, data, "ted", device, microbatch)
        return dict(
            selected=selected,
            selected_update=self.best_update,
            selected_value=value,
            per_corpus=per_corpus,
            selected_ce=ce,
            selected_ce_per_corpus=ce_per_corpus,
            selected_state_sha256=ted.state_hash(model),
        )


def run(plan_path, output, device, smoke=False, stage="train", profile=None):
    plan = load_plan(plan_path)
    return mixture.run(
        Path(plan["base_plan"]),
        "ted",
        "mixture",
        output,
        device,
        smoke,
        stage,
        profile,
        recognition_selection=RecognitionSelection(plan),
    )


def verify_mode(experiment, plan_path, device, smoke):
    audit = load_plan(plan_path)
    plan_path_base = Path(audit["base_plan"])
    base = mixture.load_plan(plan_path_base)
    _, settings = mixture.effective(base, "ted", "mixture", smoke)
    expected = mixture.experiment_identity(base, "ted", "mixture", device, smoke, settings)
    expected["recognition_selection"] = audit
    profile = mixture.complete(experiment / "profile", expected, "profile")
    trained = mixture.complete(experiment / "train", expected, "train")
    if (
        trained["profile_manifest_sha256"] != digest(experiment / "profile/run.json")
        or profile["initial_state_sha256"] != trained["initial_state_sha256"]
    ):
        raise ValueError("Profile/train identity changed")
    folder = experiment / "train"
    history, result = read(folder / "history.json"), read(folder / "metrics.json")
    updates = list(range(settings["check_every"], settings["updates"] + 1, settings["check_every"]))
    if [row["update"] for row in history] != updates or result["total_updates"] != settings[
        "updates"
    ]:
        raise ValueError("Incomplete fixed-budget observations")
    ce_best = rec_best = None
    ce_update = rec_update = None
    for row in history:
        ce = float(np.mean(list(row["per_corpus_selection"].values())))
        rec, _ = recognition_value(
            read(folder / "checks" / f"u{row['update']:06d}" / "metrics.json")
        )
        better_ce = ce_best is None or ce < ce_best
        better_rec = rec_best is None or rec > rec_best
        if better_ce:
            ce_best, ce_update = ce, row["update"]
        if better_rec:
            rec_best, rec_update = rec, row["update"]
        if (
            ce != row["selection"]
            or rec != row["recognition"]["value"]
            or better_ce != row["selected"]
            or better_rec != row["recognition"]["selected"]
            or row["best_update"] != ce_update
            or row["recognition"]["best_update"] != rec_update
            or row["state_sha256"] != row["recognition"]["state_sha256"]
        ):
            raise ValueError("Selection history or observation state changed")
    candidate = result["recognition_selection"]
    if (result["selected_update"], candidate["selected_update"]) != (ce_update, rec_update):
        raise ValueError("Wrong selected checkpoints")
    for name, state in (
        ("best.pt", result["selected_state_sha256"]),
        ("best-recognition.pt", candidate["selected_state_sha256"]),
        ("last.pt", result["terminal_state_sha256"]),
    ):
        if mixture.torch_state_hash(folder / name) != state:
            raise ValueError("Checkpoint state mismatch")
    control_value, _ = recognition_value(result["selected"])
    candidate_value, _ = recognition_value(candidate["selected"])
    if candidate_value != rec_best or result["selected_value"] != ce_best:
        raise ValueError("Selected values changed")
    for update, endpoint in (
        (ce_update, result["selected"]),
        (rec_update, candidate["selected"]),
        (settings["updates"], result["terminal"]),
    ):
        observed = read(folder / "checks" / f"u{update:06d}" / "metrics.json")
        if endpoint != observed:
            raise ValueError("Endpoint predictions did not reproduce their observation metrics")
    # Both criteria observe the same checkpoint grid, so the monitored primary score cannot fall.
    if candidate_value < control_value - 1e-12:
        raise ValueError("Recognition selection lost its own development selection metric")
    return dict(
        control_update=ce_update,
        candidate_update=rec_update,
        control_tetrads=control_value,
        candidate_tetrads=candidate_value,
        per_corpus_delta_points={
            c: 100
            * (
                candidate["selected"][c]["metrics"]["tetrads"]["score"]
                - result["selected"][c]["metrics"]["tetrads"]["score"]
            )
            for c in CORPORA
        },
        same_selected_state=result["selected_state_sha256"] == candidate["selected_state_sha256"],
        recognition_observation_seconds=sum(
            row["recognition"]["elapsed_seconds"] for row in history
        ),
        scope="Paired checkpoint selection on reused development data. Primary improvement is selected for, not independent generalization evidence.",
    )


def export(experiment, plan_path, archive):
    audit = load_plan(plan_path)
    base = mixture.load_plan(Path(audit["base_plan"]))
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        if {p.name for p in (experiment / mode).iterdir()} != {"profile", "train"}:
            raise ValueError("Unexpected E stage directories")
        result = verify_mode(experiment / mode, plan_path, device, smoke)
        btc.write_json(experiment / (mode + "-summary.json"), result)
    if {p.name for p in experiment.iterdir()} - {
        "smoke",
        "full",
        "smoke-summary.json",
        "full-summary.json",
        "inputs",
        "export_manifest.json",
    }:
        raise ValueError("Unexpected experiment files")
    inputs = experiment / "inputs"
    expected_inputs = set()
    sources = {
        plan_path,
        Path(audit["base_plan"]),
        Path("splits/guitarset-player-v1.csv"),
        Path("splits/swd-composition-v1.csv"),
        Path("reports/baselines/ted-source.json"),
        Path("reports/baselines/swd-admission/admission.json"),
    }
    for corpus, spec in base["sources"].items():
        for family in ("btc", "ted"):
            config_path = Path(spec[family + "_config"])
            sources.add(config_path)
            if family == "btc":
                sources.add(Path(read(config_path)["data_config"]))
                source = Path(spec["btc_cache"]) / "metadata.json"
                target = inputs / "sources" / corpus / "btc-metadata.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                expected_inputs.add(target.relative_to(inputs).as_posix())
        for name in ("metadata.json", "index.json", "references.json"):
            source = Path(spec["ted_cache"]) / name
            target = inputs / "sources" / corpus / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            expected_inputs.add(target.relative_to(inputs).as_posix())
    for source in sources:
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Expected repository-relative export inputs")
        target = inputs / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        expected_inputs.add(target.relative_to(inputs).as_posix())
    if {
        p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()
    } != expected_inputs:
        raise ValueError("Unexpected input inventory")
    files = [
        p for p in sorted(experiment.rglob("*")) if p.is_file() and p.name != "export_manifest.json"
    ]
    if any(p.suffix not in {".json", ".csv", ".pt", ".lab"} for p in files):
        raise ValueError("Unexpected export file; audio/features/source are excluded")
    btc.write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files + [experiment / "export_manifest.json"]:
            z.write(path, path.relative_to(experiment.parent))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Export CRC failed")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/baselines/ted-selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.output, args.device, args.smoke, args.stage, args.profile)
