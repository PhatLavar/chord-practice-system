"""Apply the frozen B18 component protocol to fresh B19 selected checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

from acr.data.multicorpus import read
from acr.training.ted import state_hash
from probe_components import probe_event, aggregate, write
from verify_frontends import checksum


def run_fresh(experiment, plan_path, output, device):
    """Reuse the B18 event/prefix protocol on both newly selected B19 checkpoints."""
    from acr.experiments.baselines import source_loss, target_policy

    if output.exists():
        raise FileExistsError("Preserve the completed/partial fresh probe")
    plan = source_loss.load_plan(plan_path)
    selection = read(plan["component_selection"])
    study = target_policy.Study(Path(plan["recipe_plan"]), "strict")
    inputs = study.load_inputs(study.base_plan(), "ted", "mixture", False)
    report = dict(
        protocol="b19-frozen-b18-event-probe-v1",
        training=False,
        reselection=False,
        selection_sha256=checksum(Path(plan["component_selection"])),
        selection_sha256_lf=plan["component_selection_sha256_lf"],
        models={},
        features={},
    )
    chosen, indexed = {}, {}
    for c, spec in selection["corpora"].items():
        chosen[c], indexed[c] = {}, {}
        for part in ("train", "validation"):
            chosen[c][part] = [
                dict(r, cell=cell)
                for cell, parts in spec["matched_cells"].items()
                for r in parts[part]
            ]
            assert len(chosen[c][part]) == spec["selected_events_per_partition"][part]
            indexed[c][part] = {(r["recording"], r["crop"]): r for r in inputs[part][c]}
            for item in chosen[c][part]:
                row = indexed[c][part][item["recording"], item["crop"]]
                assert (
                    hashlib.sha256(json.dumps(row["tokens"]).encode()).hexdigest()
                    == item["strict_tokens_sha256"]
                )
                feature = inputs["features"][row["feature"]]
                report["features"][str((c, item["recording"], item["crop"]))] = dict(
                    partition=part, sha256=hashlib.sha256(feature.tobytes()).hexdigest()
                )
    assert len(report["features"]) == 316
    for condition in source_loss.CONDITIONS:
        folder = experiment / "full" / condition
        model = source_loss.selected_model(folder, device)
        before = state_hash(model)
        measured = {}
        for c in chosen:
            measured[c] = {}
            saved = read(folder / "train/selected" / c / "crops.json")
            predictions = {(r["recording"], r["crop"]): r for r in saved}
            for part, entries in chosen[c].items():
                events = []
                for item in entries:
                    row = indexed[c][part][item["recording"], item["crop"]]
                    value = probe_event(
                        model,
                        inputs["features"][row["feature"]],
                        row["tokens"],
                        item,
                        row["duration"],
                        device,
                    )
                    if part == "validation" and item["event"] == 0:
                        value["first_root_replay_matches"] = (
                            value["root"]["prediction"]
                            == predictions[item["recording"], item["crop"]]["tokens"][2]
                        )
                        assert value["first_root_replay_matches"]
                    events.append(dict(item, measured=value))
                strata = {
                    key: {
                        str(v): aggregate([r for r in events if r[key] == v])
                        for v in sorted({r[key] for r in events})
                    }
                    for key in ("quality", "root", "phase", "cell")
                }
                strata["previous_X"] = {
                    str(v): aggregate([r for r in events if r["measured"]["previous_X"] == v])
                    for v in (False, True)
                }
                measured[c][part] = dict(overall=aggregate(events), strata=strata, events=events)
                print("Probed", condition, c, part, len(events), flush=True)
        assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
        report["models"][condition] = dict(
            checkpoint_sha256=checksum(folder / "train/best.pt"),
            state_unchanged=True,
            measured=measured,
        )
    report["limitations"] = [
        "Quality uses gold root; shared strict history may differ from native backoff targets.",
        "Conditional one-seed development diagnostic, not free-running chord accuracy.",
    ]
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/baselines/e-source-loss.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run_fresh(args.experiment, args.plan, args.output, args.device)
