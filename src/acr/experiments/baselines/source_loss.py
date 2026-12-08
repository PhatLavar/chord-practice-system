"""B19: matched pooled-token versus source-normalized CE on the B16 backoff task."""

import argparse
import hashlib
from pathlib import Path

import torch
import mir_eval
import numpy as np

from acr.data import teacher_recipes as data
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.labels import map_symbol
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import teacher_forced
from acr.evaluation.guitarset import timeline
from acr.experiments.baselines import mixture, target_policy
from acr.models.ted import load_author
from acr.training import ted
from acr.training.btc import write_json
from acr.vocabulary import QUALITIES

PLAN = Path("configs/baselines/e-source-loss.json")
CONDITIONS = ("pooled_tokens", "source_mean")


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b19-e-source-loss-v1"
        or plan["seed"] != 20261119
        or plan["conditions"] != list(CONDITIONS)
        or plan["target_policy"] != "backoff"
        or plan["source_weights"] != dict(guitarset=0.5, swd=0.5)
        or plan["updates"] != 1800
        or plan["success_mean_tetrads_points"] != 1.0
        or plan["recipe_plan"] != "configs/baselines/ted-augmentation.json"
        or plan["component_selection"]
        != "reports/baselines/e-augmentation/component-probe-plan.json"
        or plan["selection"] != "earliest strict minimum equal-corpus ordinary validation token CE"
    ):
        raise ValueError("Expected the fixed B19 paired source-loss design")
    selection = Path(plan["component_selection"]).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(selection).hexdigest() != plan["component_selection_sha256_lf"]:
        raise ValueError("Frozen B18 event selection changed")
    return plan


class Study(target_policy.Study):
    def __init__(self, path, condition, smoke=False):
        self.loss_path, self.loss_plan = Path(path), load_plan(path)
        if condition not in CONDITIONS:
            raise ValueError("Unknown B19 loss condition")
        self.loss_condition = condition
        super().__init__(self.loss_plan["recipe_plan"], "backoff", smoke)

    def base_plan(self):
        plan = super().base_plan()
        plan.update(
            protocol=self.loss_plan["protocol"],
            loss_study=self.loss_plan,
            scope=self.loss_plan["scope"],
        )
        return plan

    def configure(self, base, family, cfg, inputs, smoke):
        cfg, inputs, identity = super().configure(base, family, cfg, inputs, smoke)
        if self.loss_condition == "source_mean":
            cfg["source_loss_weights"] = self.loss_plan["source_weights"]
        identity.update(loss_condition=self.loss_condition, loss_plan_sha256=digest(self.loss_path))
        if not smoke:
            for field, expected in (("train_slots", [392, 260]), ("selection_slots", [98, 64])):
                if [len(identity[field][c]) for c in data.CORPORA] != expected:
                    raise ValueError("B16 common roster changed: " + field)
        return cfg, inputs, identity


def run(path, condition, output, device, smoke=False, stage="train", profile=None):
    return mixture.run(
        path,
        "ted",
        "mixture",
        Path(output),
        device,
        smoke,
        stage,
        profile,
        frontend=Study(path, condition, smoke),
    )


def selected_model(folder, device):
    record = read(folder / "train/run.json")
    cfg = read(record["identity"]["plan"]["sources"]["guitarset"]["ted_config"])
    model = (
        load_author(Path(cfg["upstream"]), vocabulary_size=289)
        .ChordTransformer(**record["identity"]["frontend"]["model_config"])
        .to(device)
    )
    saved = torch.load(folder / "train/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    if ted.state_hash(model) != read(folder / "train/metrics.json")["selected_state_sha256"]:
        raise ValueError("Selected checkpoint state differs")
    return model


def quality_precision(folder, references):
    """Duration precision for emitted known chords; X references never count as correct."""
    result = {
        q: dict(predicted_seconds=0.0, scored_seconds=0.0, correct_seconds=0.0) for q in QUALITIES
    }
    eligible = X_seconds = N_seconds = 0.0
    for rid, ref in references.items():
        rows = [
            line.split(maxsplit=2) for line in (folder / (rid + ".lab")).read_text().splitlines()
        ]
        estimated = np.array([[float(a), float(b)] for a, b, _ in rows])
        labels = [label for _, _, label in rows]
        original, symbols = timeline(
            ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
        )
        aligned, truth, predicted = mir_eval.util.merge_labeled_intervals(
            np.asarray(original), symbols, estimated, labels
        )
        correctness = mir_eval.chord.tetrads(truth, predicted)
        for seconds, label, correct in zip(
            np.diff(aligned).ravel(), predicted, correctness, strict=True
        ):
            seconds = float(seconds)
            eligible += seconds if correct >= 0 else 0.0
            X_seconds += seconds if label == "X" else 0.0
            N_seconds += seconds if label == "N" else 0.0
            quality = map_symbol(label)["quality"]
            if quality not in result:
                continue
            item = result[quality]
            item["predicted_seconds"] += seconds
            if correct >= 0:
                item["scored_seconds"] += seconds
                item["correct_seconds"] += seconds * float(correct)
    for item in result.values():
        item["precision"] = (
            item["correct_seconds"] / item["scored_seconds"] if item["scored_seconds"] else None
        )
        item["coverage"] = item["scored_seconds"] / eligible if eligible else None
        item["unscorable_predicted_seconds"] = item["predicted_seconds"] - item["scored_seconds"]
    return dict(
        per_quality=result,
        eligible_reference_seconds=eligible,
        predicted_X_seconds=X_seconds,
        predicted_N_seconds=N_seconds,
        coverage_definition="Scored emitted known-chord duration / tetrads-eligible reference duration (including N); hard labels, no confidence threshold.",
    )


def observe(folder, study, device):
    # Existing teacher_forced diagnostics are CPU-only; keep them off the training GPU.
    device = "cpu"
    output = folder / "fixed-evaluation.json"
    identity = dict(
        checkpoint=digest(folder / "train/best.pt"),
        run=digest(folder / "train/run.json"),
        source=digest(Path(__file__)),
    )
    if output.exists():
        result = read(output)
        if result["identity"] != identity:
            raise ValueError("Preserve a diagnostic with a changed identity")
        return result
    inputs = study.load_inputs(study.base_plan(), "ted", "mixture", study.smoke)
    model = selected_model(folder, device)
    before = ted.state_hash(model)
    result = dict(
        identity=identity, ordinary_token_ce={}, conditional_validation={}, quality_precision={}
    )
    for c in data.CORPORA:
        result["quality_precision"][c] = quality_precision(
            folder / "train/selected" / c, inputs["references"][c]
        )
        result["ordinary_token_ce"][c] = {}
        for part in ("train", "validation"):
            rows = [r for r in inputs[part][c] if r["tokens"] is not None]
            result["ordinary_token_ce"][c][part] = ted.token_loss(
                model, inputs["features"], rows, device, 4
            )
        predictions = read(folder / "train/selected" / c / "crops.json")
        indexed = {(r["recording"], r["crop"]): r for r in predictions}
        rows = [r for r in inputs["validation"][c] if r["tokens"] is not None]
        result["conditional_validation"][c] = teacher_forced(
            model, inputs["features"], rows, indexed
        )
    if ted.state_hash(model) != before or any(p.grad is not None for p in model.parameters()):
        raise ValueError("Frozen evaluation changed weights or gradients")
    result["state_unchanged"] = True
    write_json(output, result)
    return result


def compare(root, path, device, smoke=False):
    result = dict(plan=load_plan(path), smoke=smoke, conditions={}, diagnostics={})
    records, histories, snapshots = [], [], []
    for condition in CONDITIONS:
        folder = root / condition
        for stage in ("profile", "train"):
            if not (folder / stage / "run.json").exists():
                raise ValueError("Incomplete B19 matrix")
            run(
                path,
                condition,
                folder / stage,
                device,
                smoke,
                stage,
                folder / "profile" if stage == "train" else None,
            )
        records.append(read(folder / "train/run.json"))
        histories.append(read(folder / "train/history.json"))
        snapshots.append(read(folder / "train/inputs.json"))
        result["conditions"][condition] = read(folder / "train/metrics.json")
        result["diagnostics"][condition] = observe(folder, Study(path, condition, smoke), device)
    a, b = records
    if a["initial_state_sha256"] != b["initial_state_sha256"] or snapshots[0] != snapshots[1]:
        raise ValueError("Paired initialization/inputs differ")
    for field in ("train_slots", "selection_slots", "training_targets", "model_config"):
        if a["identity"]["frontend"][field] != b["identity"]["frontend"][field]:
            raise ValueError("Paired contract differs: " + field)
    for left, right in zip(*histories, strict=True):
        for key in ("sampled_sha256", "exposure", "learning_rate", "update"):
            if left[key] != right[key]:
                raise ValueError("Paired sampling/schedule differs: " + key)
    deltas = {
        c: result["conditions"]["source_mean"]["selected"][c]["metrics"]["tetrads"]["score"]
        - result["conditions"]["pooled_tokens"]["selected"][c]["metrics"]["tetrads"]["score"]
        for c in data.CORPORA
    }
    result["selected_tetrads_delta_points"] = {c: 100 * v for c, v in deltas.items()}
    result["screen_pass"] = sum(deltas.values()) / 2 >= 0.01 and min(deltas.values()) >= -1e-6
    result["matched"] = dict(
        initialization=True, inputs=True, roster=True, draws=True, schedule=True
    )
    return result


def export(root, path, destination):
    plan = load_plan(path)
    probe_path = Path(root) / "matched-components.json"
    if not probe_path.is_file():
        raise ValueError("Run the frozen matched-component probe before export")
    probe = read(probe_path)
    if probe["selection_sha256_lf"] != plan["component_selection_sha256_lf"]:
        raise ValueError("Component probe uses a different event selection")
    for condition in CONDITIONS:
        if probe["models"][condition]["checkpoint_sha256"] != digest(
            Path(root) / "full" / condition / "train/best.pt"
        ):
            raise ValueError("Probe is not bound to the selected B19 weights")
    return target_policy.export(
        root,
        Path(plan["recipe_plan"]),
        destination,
        conditions=CONDITIONS,
        compare_fn=lambda folder, unused, device, smoke: compare(folder, path, device, smoke),
        extra_inputs=(
            path,
            plan["component_selection"],
            "tools/probe_components.py",
            "tools/probe_source_loss.py",
            "tests/test_source_loss.py",
            "notebooks/baselines/b19_e_source_loss.ipynb",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.condition, args.output, args.device, args.smoke, args.stage, args.profile)
