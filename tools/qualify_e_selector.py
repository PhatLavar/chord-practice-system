"""Test frozen event-teacher selection against duration/chord-matched F-target masks."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np

from acr.data.billboard.admission import roles
from acr.evaluation.agreement import (
    FIELDS,
    HEADS,
    components,
    continuous,
    decisions,
    rates,
    read_lab,
    sha,
    write_json,
    write_rows,
)
from acr.evaluation.selector import (
    COMPONENTS,
    DurationScorer,
    agreement_mask,
    duration_by_label,
    matched_mask,
    merge_selected,
    paired_bootstrap,
    qualify,
)
from verify_frontends import safe_members

PLAN = Path("configs/student/e-selector.json")
OUTPUT = Path("reports/student/e-selector-qualification")
MASKS = Path("runs/e-selector-qualification/masks.npz")


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    fixed = dict(
        protocol="e-selector-qualified-duration-v1",
        arm="billboard",
        corpus="billboard",
        components=list(COMPONENTS),
        recordings=110,
        mask_seeds=list(range(20261119, 20261150)),
        block_seconds=1.0,
        bootstrap_draws=1000,
        bootstrap_seed=20261209,
        screen=dict(
            mean_useful_mass_gain_points=1.0,
            lower_95_bound_greater_than=0.0,
            maximum_component_useful_mass_drop_points=0.5,
            maximum_component_precision_drop_points=1.0,
        ),
        runtime_cap_seconds=1800,
    )
    if any(plan.get(key) != value for key, value in fixed.items()):
        raise ValueError("Expected the prespecified frozen-E selector screen")
    return plan


def add(bucket, row):
    for key in FIELDS:
        bucket[key] += row[key]


def compare_previous(rows, current, policy):
    """New ALL tallies must reproduce the previously audited component results."""
    for component in COMPONENTS:
        previous = next(
            r
            for r in rows
            if r["arm"] == "billboard"
            and r["scope"] == "ALL"
            and r["component"] == component
            and r["policy"] == policy
        )
        for key in FIELDS:
            if abs(float(previous[key]) - current[component][key]) > 1e-7:
                raise ValueError(f"Historical tally mismatch: {component}/{policy}/{key}")


def read_inputs(plan):
    audit = json.loads(Path(plan["teacher_audit"]).read_text(encoding="utf-8"))
    if audit["protocol"] != "b13-billboard-hard-teacher-audit-v1":
        raise ValueError("Unexpected frozen-teacher audit")
    original = json.loads(Path(plan["audit_run"]).read_text(encoding="utf-8"))
    verified = json.loads(Path(audit["verification"]).read_text(encoding="utf-8"))
    evidence = json.loads(Path(audit["teacher_evidence"]).read_text(encoding="utf-8"))
    if original["status"] != "complete" or verified["status"] != "passed":
        raise ValueError("B13 audit has not completed")
    for kind in ("results", "checkpoints"):
        actual = sha(audit[kind])
        if actual != original[kind + "_sha256"] or actual != verified[kind + "_sha256"]:
            raise ValueError("Frozen B13 archives changed")
    if sha(audit["teacher_evidence"]) != original["evidence_sha256"]:
        raise ValueError("Frozen teacher identities changed")
    for path in (plan["audit_metrics"], plan["quality_support"]):
        if sha(path) != original["artifact_sha256"][Path(path).name]:
            raise ValueError("Previously audited evidence changed")
    with Path(plan["audit_metrics"]).open(newline="", encoding="utf-8") as stream:
        previous = list(csv.DictReader(stream))
    with Path(plan["quality_support"]).open(newline="", encoding="utf-8") as stream:
        rarity = {
            r["quality"]: r["rarity"]
            for r in csv.DictReader(stream)
            if r["partition"] == "train" and r["rarity"] in ("common", "rare", "unseen")
        }
    _, roster = roles(Path(plan["split"]))
    groups = {rid: r["group"] for rid, r in roster.items() if r["partition"] == "validation"}
    if len(groups) != plan["recordings"]:
        raise ValueError("Unexpected Billboard development cohort")
    consumed, teachers, labs = {}, {}, {}
    with zipfile.ZipFile(audit["results"]) as archive:
        root = safe_members(archive)
        manifest = json.loads(archive.read(root + "export_manifest.json"))

        def get_bytes(path):
            value = archive.read(root + path)
            digest = hashlib.sha256(value).hexdigest()
            if digest != manifest[path]:
                raise ValueError("Archive manifest mismatch: " + path)
            consumed[path] = digest
            return value

        if get_bytes("inputs/" + plan["split"]).replace(b"\r\n", b"\n") != Path(
            plan["split"]
        ).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Frozen split changed")
        refs = None
        for teacher, family in (("F", "btc"), ("E", "ted")):
            stem = f"full/billboard/{family}/train/"
            run = json.loads(get_bytes(stem + "run.json"))
            metric = json.loads(get_bytes(stem + "metrics.json"))
            inputs = json.loads(get_bytes(stem + "inputs.json"))
            expected = next(v for v in evidence["variants"] if v["id"] == f"B13/{family}/billboard")
            pin = verified["weights"]["billboard/" + family]
            # Identity is pinned by both prior audit/evidence and the result/checkpoint hashes.
            if (
                run["status"] != "complete"
                or run["identity"]["arm"] != "billboard"
                or run["identity"]["plan"]["seed"] != 20261119
                or metric["selected_update"] != expected["selected_update"]
                or metric["selected_state_sha256"] != expected["state_sha256"]
                or pin["update"] != metric["selected_update"]
                or pin["state_sha256"] != metric["selected_state_sha256"]
            ):
                raise ValueError("Frozen teacher selection changed")
            teacher_refs = inputs["validation_references"]["billboard"]
            if set(teacher_refs) != set(groups) or (refs is not None and refs != teacher_refs):
                raise ValueError("Teachers use different development references")
            refs = teacher_refs
            teachers[teacher] = dict(
                family=family,
                run=stem,
                update=metric["selected_update"],
                state_sha256=metric["selected_state_sha256"],
                checkpoint_sha256=run["artifact_sha256"]["best.pt"],
            )
            labs[teacher] = {
                rid: continuous(
                    *read_lab(get_bytes(stem + "selected/billboard/" + rid + ".lab")),
                    refs[rid]["duration"],
                )
                for rid in sorted(refs)
            }
    paths = [
        plan["teacher_audit"],
        plan["audit_run"],
        plan["audit_metrics"],
        plan["quality_support"],
        plan["split"],
        audit["verification"],
        audit["teacher_evidence"],
    ]
    return dict(
        references=refs,
        groups=groups,
        labs=labs,
        rarity=rarity,
        previous=previous,
        teachers=teachers,
        consumed_artifact_sha256=consumed,
        input_sha256={p: sha(p) for p in paths},
        archives={
            kind: dict(path=audit[kind], sha256=original[kind + "_sha256"])
            for kind in ("results", "checkpoints")
        },
    )


def run(path=PLAN, output=OUTPUT, mask_path=MASKS):
    path, output, mask_path = Path(path), Path(output), Path(mask_path)
    if mask_path.suffix != ".npz":
        raise ValueError("Detailed development masks require an explicit .npz path")
    if output.exists() or mask_path.exists():
        raise FileExistsError("Preserve completed/partial analyses; choose fresh paths")
    plan = load_plan(path)
    started = time.monotonic()
    inputs = read_inputs(plan)
    output.mkdir(parents=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        status="running",
        base_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256_lf={
            (p.relative_to(Path.cwd()) if p.is_absolute() else p)
            .as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n"))
            .hexdigest()
            for p in [
                Path(__file__),
                Path("src/acr/evaluation/selector.py"),
                Path("src/acr/evaluation/agreement.py"),
                Path("src/acr/data/guitarset/labels.py"),
                Path("src/acr/vocabulary.py"),
            ]
        },
        plan_sha256=sha(path),
        input_sha256=inputs["input_sha256"],
        archives=inputs["archives"],
        consumed_artifact_sha256=inputs["consumed_artifact_sha256"],
        teachers=inputs["teachers"],
        numpy_version=np.__version__,
        scope=plan["scope"],
    )
    write_json(output / "run.json", record)
    write_json(output / "plan.json", plan)
    totals = defaultdict(lambda: defaultdict(float))
    song_rows, stored_masks, per_group = [], {}, {}
    quotas = []
    try:
        for number, (rid, reference) in enumerate(sorted(inputs["references"].items()), 1):
            if time.monotonic() - started > plan["runtime_cap_seconds"]:
                raise TimeoutError("Analysis cap reached; preserve outputs and inspect")
            f_intervals, f_labels = inputs["labs"]["F"][rid]
            e_intervals, e_labels = inputs["labs"]["E"][rid]
            decision = decisions(
                f_intervals, f_labels, e_intervals, e_labels, reference["duration"]
            )
            group = inputs["groups"][rid]
            paired = np.zeros((2, 3))
            for j, component in enumerate(COMPONENTS):
                real = agreement_mask(decision, component)
                quota = duration_by_label(f_intervals, f_labels, real)
                scorer = DurationScorer(decision, reference, component, inputs["rarity"])
                f_values, _ = components(f_labels, prediction=True)
                defined = merge_selected(f_intervals[f_values[:, HEADS.index(component)] >= 0])
                policies = [("F_all", defined), ("real_E", real)]
                policies.extend(
                    (
                        f"matched_F_{seed}",
                        matched_mask(f_intervals, f_labels, component, quota, seed, rid),
                    )
                    for seed in plan["mask_seeds"]
                )
                null_correct = []
                for policy, selected in policies:
                    stored_masks[f"{rid}/{component}/{policy}"] = selected
                    measured = scorer.score(selected)
                    row = measured["ALL"]
                    if policy == "real_E":
                        paired[j, 0], paired[j, 2] = row["correct_seconds"], row["eligible_seconds"]
                    elif policy.startswith("matched_F_"):
                        null_correct.append(row["correct_seconds"])
                    song_rows.append(
                        dict(recording=rid, group=group, component=component, policy=policy, **row)
                    )
                    for scope, values in measured.items():
                        add(totals[(scope, component, policy)], values)
                paired[j, 1] = float(np.mean(null_correct))
                quotas.extend(
                    dict(recording=rid, component=component, F_symbol=label, selected_seconds=value)
                    for label, value in sorted(quota.items())
                )
            per_group[group] = per_group.get(group, np.zeros((2, 3))) + paired
            print(
                f"Scored frozen selectors {number}/{len(inputs['references'])}: {rid}", flush=True
            )
        rows = [
            dict(scope=scope, component=component, policy=policy, **dict(values), **rates(values))
            for (scope, component, policy), values in sorted(totals.items())
        ]
        indexed = {(r["scope"], r["component"], r["policy"]): r for r in rows}
        real = {c: indexed[("ALL", c, "real_E")] for c in COMPONENTS}
        unfiltered = {c: indexed[("ALL", c, "F_all")] for c in COMPONENTS}
        nulls = {
            c: [indexed[("ALL", c, f"matched_F_{s}")] for s in plan["mask_seeds"]]
            for c in COMPONENTS
        }
        compare_previous(inputs["previous"], real, "component_agreement")
        compare_previous(inputs["previous"], unfiltered, "F_only")
        interval = paired_bootstrap(
            [v for _, v in sorted(per_group.items())],
            plan["bootstrap_draws"],
            plan["bootstrap_seed"],
        )
        decision = qualify(real, nulls, interval, plan["screen"])
        summary = dict(
            protocol=plan["protocol"],
            corpus="billboard",
            split="exposed development only",
            recordings=len(inputs["references"]),
            groups=len(per_group),
            mask_draws=len(plan["mask_seeds"]),
            real=real,
            F_all=unfiltered,
            decision=decision,
            scope=plan["scope"],
            interpretation="This tests E-conditioned temporal selection only. It does not measure student improvement, soft KD, E-only correction, annotation savings, or a deployable E-free selector. Failure concerns this selection mechanism, not all two-teacher KD.",
        )
        write_rows(
            output / "metrics.csv",
            [r for r in rows if r["scope"] in ("ALL", "NON_MAJOR", "RARE", "UNSEEN")],
        )
        write_rows(
            output / "quality_metrics.csv",
            [r for r in rows if r["scope"] not in ("ALL", "NON_MAJOR", "RARE", "UNSEEN")],
        )
        write_rows(output / "per_recording.csv", song_rows)
        write_rows(output / "quotas.csv", quotas)
        write_json(
            output / "bootstrap-inputs.json", {k: v.tolist() for k, v in sorted(per_group.items())}
        )
        write_json(output / "summary.json", summary)
        np.savez_compressed(mask_path, **stored_masks)
        record.update(
            status="complete",
            elapsed_seconds=time.monotonic() - started,
            artifact_sha256={
                p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "run.json"
            },
            masks_path=mask_path.as_posix(),
            masks_sha256=sha(mask_path),
            masks=len(stored_masks),
            checks=dict(
                exact_operational_quota_per_full_F_symbol=True,
                no_reference_in_mask_construction=True,
                original_F_and_agreement_tallies_reproduced=True,
                grouped_paired_bootstrap=True,
            ),
        )
        write_json(output / "run.json", record)
        print(json.dumps(decision, indent=2), flush=True)
        return summary
    except Exception as error:
        record.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        write_json(output / "run.json", record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--masks", type=Path, default=MASKS)
    args = parser.parse_args()
    run(args.plan, args.output, args.masks)
