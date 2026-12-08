"""Audit frozen B13 teacher timelines; no inference, fitting or checkpoint selection."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import mir_eval
import numpy as np

from acr.evaluation.agreement import (
    CELLS,
    FIELDS,
    HEADS,
    POLICIES,
    complementarity,
    components,
    continuous,
    decisions,
    quality_support,
    rates,
    read_lab,
    scoring_slices,
    sha,
    tally,
    write_json,
    write_rows,
)
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import METRICS, score
from acr.vocabulary import EXTENSIONS, QUALITIES, TRIADS
from analyze_eos_errors import bucket, match_boundaries
from verify_frontends import safe_members

PLAN = Path("configs/baselines/billboard-teacher-audit.json")
OUTPUT = Path("reports/baselines/billboard-mixture/teacher-audit")
DECISIONS = Path("runs/b13-teacher-audit/decisions.csv")


def ratio(a, b):
    return a / b if b else None


def add(target, values):
    for key, value in values.items():
        target[key] += value


def reference_timeline(reference):
    return continuous(
        *timeline(
            reference["events"],
            reference["duration"],
            [event["value"] for event in reference["events"]],
            "X",
        ),
        reference["duration"],
    )


def scopes(qualities, rarity):
    return {
        "ALL": np.ones(len(qualities), dtype=bool),
        "CHORD": ~np.isin(qualities, ["N", "X"]),
        **{quality: qualities == quality for quality in [*QUALITIES, "N", "X", "OOV"]},
        "RARE": np.isin(qualities, [q for q, kind in rarity.items() if kind == "rare"]),
        "UNSEEN": np.isin(qualities, [q for q, kind in rarity.items() if kind == "unseen"]),
    }


def agreement_totals(sliced, rarity, metrics, cells):
    for scope, mask in scopes(sliced["quality"], rarity).items():
        seconds = sliced["seconds"][mask]
        for j, head in enumerate(HEADS):
            truth, f, e = (sliced[key][mask, j] for key in ("truth", "F", "E"))
            add(cells[(scope, head)], complementarity(truth, f, e, seconds))
            absence = (
                sliced["truth"][mask, 4] == 0
                if head in ("root", "triad", "extension")
                else np.zeros(len(seconds), dtype=bool)
            )
            for policy in POLICIES:
                prediction = e if policy == "E_only" else f
                add(
                    metrics[(scope, head, policy)],
                    tally(truth, prediction, sliced["masks"][policy][mask, j], seconds, absence),
                )


def cell_row(arm, scope, head, values):
    total = values["eligible_seconds"]
    four = [
        "both_correct_seconds",
        "F_only_correct_seconds",
        "E_only_correct_seconds",
        "both_wrong_seconds",
    ]
    if not np.isclose(sum(values[key] for key in four), total, atol=1e-7, rtol=0):
        raise ValueError("Four correctness cells do not partition eligible duration")
    return dict(
        arm=arm,
        scope=scope,
        component=head,
        **dict(values),
        F_accuracy=ratio(values["both_correct_seconds"] + values["F_only_correct_seconds"], total),
        E_accuracy=ratio(values["both_correct_seconds"] + values["E_only_correct_seconds"], total),
        oracle_union_accuracy=ratio(total - values["both_wrong_seconds"], total),
        E_only_correct_fraction=ratio(values["E_only_correct_seconds"], total),
    )


def quality_rows(arm, family, sliced, support):
    """Exact component-label precision and quality-type precision are distinct."""
    prediction = sliced[family]
    truth, seconds = sliced["truth"], sliced["seconds"]
    valid = truth[:, 4] >= 0
    exact = valid & (prediction[:, 4] == truth[:, 4])
    predicted_quality = np.asarray(
        ["X" if c < 0 else ("N" if c == 0 else QUALITIES[(c - 1) % 14]) for c in prediction[:, 4]]
    )
    rows = []
    for quality in [*QUALITIES, "N", "X", "OOV"]:
        reference_mask = sliced["quality"] == quality
        predicted_mask = predicted_quality == quality
        scored_prediction = predicted_mask & valid
        reference_seconds = float(seconds[reference_mask & valid].sum())
        correct_seconds = float(seconds[reference_mask & exact].sum())
        predicted_seconds = float(seconds[predicted_mask].sum())
        scored_seconds = float(seconds[scored_prediction].sum())
        type_correct = float(seconds[scored_prediction & reference_mask].sum())
        rows.append(
            dict(
                arm=arm,
                teacher=family,
                quality=quality,
                reference_seconds=float(seconds[reference_mask].sum()),
                eligible_complete_seconds=reference_seconds,
                correct_complete_seconds=correct_seconds,
                complete_recall=ratio(correct_seconds, reference_seconds),
                predicted_seconds=predicted_seconds,
                scored_prediction_seconds=scored_seconds,
                unscorable_prediction_seconds=predicted_seconds - scored_seconds,
                complete_precision=ratio(correct_seconds, scored_seconds),
                quality_type_precision=ratio(type_correct, scored_seconds),
                reference_recordings=support[quality],
            )
        )
    return rows


def boundary_rates(counts):
    precision = ratio(counts["matched"], counts["predicted"])
    recall = ratio(counts["matched"], counts["reference"])
    return dict(
        **dict(counts),
        precision=precision,
        recall=recall,
        f1=ratio(2 * counts["matched"], counts["reference"] + counts["predicted"]),
        mean_absolute_error_seconds=ratio(counts["absolute_error_seconds"], counts["matched"]),
    )


def audit(plan_path, output, decision_path):
    if output.exists() or decision_path.exists():
        raise FileExistsError("Preserve previous audits; choose fresh report and decision paths")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["protocol"] != "b13-billboard-hard-teacher-audit-v1":
        raise ValueError("Unexpected audit protocol")
    verified = json.loads(Path(plan["verification"]).read_text())
    evidence = json.loads(Path(plan["teacher_evidence"]).read_text())
    if verified["status"] != "passed":
        raise ValueError("Source B13 artifact audit has not passed")
    for key, expected in (("results", "results_sha256"), ("checkpoints", "checkpoints_sha256")):
        if sha(plan[key]) != verified[expected]:
            raise ValueError("Previously verified archive changed: " + key)

    metric_rows, cell_rows, qualities, song_rows, distributions = [], [], [], [], []
    consumed, identities, totals = {}, {}, {}
    decision_count = 0
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(plan["results"]) as archive,
        decision_path.open("w", newline="", encoding="utf-8") as stream,
    ):
        root = safe_members(archive)
        manifest = json.loads(archive.read(root + "export_manifest.json"))

        def raw(name):
            content = archive.read(root + name)
            if hashlib.sha256(content).hexdigest() != manifest[name]:
                raise ValueError("Consumed export member changed: " + name)
            consumed[name] = manifest[name]
            return content

        def get(name):
            return json.loads(raw(name))

        corpus = plan["corpus"]
        cache = f"inputs/data/processed/whole-record-nnls1/full/{corpus}/"
        references = get(cache + "references.json")
        metadata = get(cache + "metadata.json")
        roles = metadata["identity"]["roles"]
        validation_ids = {rid for rid, role in roles.items() if role == "validation"}
        if len(validation_ids) != plan["validation_recordings"] or len(roles) != 477:
            raise ValueError("Unexpected B13 representative cohort")
        rarity, support = quality_support(references, roles, plan["rare_fraction"])
        support_counts = {
            row["quality"]: row["recordings"] for row in support if row["partition"] == "validation"
        }
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "arm",
                "recording",
                "start",
                "end",
                "F_label",
                "E_label",
                *[h + "_agreement" for h in HEADS],
            ],
        )
        writer.writeheader()

        for arm in plan["arms"]:
            for teacher, family in (("F", "btc"), ("E", "ted")):
                prefix = f"full/{arm}/{family}/train/"
                run, measured, inputs = [
                    get(prefix + name) for name in ("run.json", "metrics.json", "inputs.json")
                ]
                pin = verified["weights"][arm + "/" + family]
                candidate = next(
                    v for v in evidence["variants"] if v["id"] == f"B13/{family}/{arm}"
                )
                if (
                    run["status"] != "complete"
                    or run["identity"]["plan"]["seed"] != plan["seed"]
                    or run["identity"]["arm"] != arm
                    or measured["selected_state_sha256"] != pin["state_sha256"]
                    or measured["selected_update"] != pin["update"]
                    or candidate["state_sha256"] != pin["state_sha256"]
                    or candidate["selected_update"] != pin["update"]
                    or inputs["validation_references"][corpus]
                    != {rid: references[rid] for rid in validation_ids}
                ):
                    raise ValueError("Selected teacher/cohort differs from frozen B13 evidence")
                selected = {
                    name.removeprefix(prefix + "selected/" + corpus + "/").removesuffix(".lab")
                    for name in manifest
                    if name.startswith(prefix + "selected/" + corpus + "/")
                    and name.endswith(".lab")
                }
                if selected != validation_ids:
                    raise ValueError("Missing or unexpected selected predictions")
                identities[(arm, teacher)] = dict(
                    **pin, run=prefix, expected_metrics=measured["selected"][corpus]["metrics"]
                )

            metrics, cells = defaultdict(Counter), defaultdict(Counter)
            joined = defaultdict(list)
            label_seconds = Counter()
            for teacher in ("F", "E"):
                totals[(arm, teacher)] = dict(
                    metrics={m: Counter() for m in METRICS},
                    boundaries={str(t): Counter() for t in plan["boundary_tolerances_seconds"]},
                    segmentation=Counter(),
                    buckets=Counter(),
                    seconds=0.0,
                )
            for number, rid in enumerate(sorted(validation_ids), 1):
                reference = references[rid]
                labs = {
                    t: read_lab(raw(identities[(arm, t)]["run"] + f"selected/{corpus}/{rid}.lab"))
                    for t in ("F", "E")
                }
                decision = decisions(*labs["F"], *labs["E"], reference["duration"])
                for i, (start, end) in enumerate(decision["intervals"]):
                    writer.writerow(
                        dict(
                            arm=arm,
                            recording=rid,
                            start=start,
                            end=end,
                            F_label=decision["F_labels"][i],
                            E_label=decision["E_labels"][i],
                            **{
                                h
                                + "_agreement": bool(decision["masks"]["component_agreement"][i, j])
                                for j, h in enumerate(HEADS)
                            },
                        )
                    )
                decision_count += len(decision["intervals"])
                sliced = scoring_slices(decision, reference)
                agreement_totals(sliced, rarity, metrics, cells)
                for key in ("seconds", "truth", "quality", "F", "E"):
                    joined[key].append(sliced[key])
                for j, head in enumerate(HEADS):
                    for value in np.unique(decision["F"][:, j]):
                        mask = decision["masks"]["component_agreement"][:, j] & (
                            decision["F"][:, j] == value
                        )
                        if mask.any():
                            label_seconds[(head, int(value))] += float(
                                np.diff(decision["intervals"], axis=1).ravel()[mask].sum()
                            )

                ri, rl = reference_timeline(reference)
                for teacher in ("F", "E"):
                    pi, pl = continuous(*labs[teacher], reference["duration"])
                    measured = score(ri, rl, pi, pl)
                    total = totals[(arm, teacher)]
                    for name in METRICS:
                        add(
                            total["metrics"][name],
                            {k: v for k, v in measured["metrics"][name].items() if k != "score"},
                        )
                    boundary = {}
                    for tolerance in plan["boundary_tolerances_seconds"]:
                        counts = match_boundaries(ri[1:, 0], pi[1:, 0], tolerance)
                        add(total["boundaries"][str(tolerance)], counts)
                        boundary[str(tolerance)] = boundary_rates(counts)
                    segmentation = {
                        name: float(getattr(mir_eval.chord, name + "seg")(ri, pi))
                        for name in ("over", "under")
                    }
                    add(
                        total["segmentation"],
                        {k: v * reference["duration"] for k, v in segmentation.items()},
                    )
                    total["seconds"] += reference["duration"]
                    intervals, truth_labels, predicted = mir_eval.util.merge_labeled_intervals(
                        ri, rl, pi, pl
                    )
                    for seconds, r, p in zip(
                        np.diff(intervals, axis=1).ravel(), truth_labels, predicted
                    ):
                        total["buckets"][bucket(r, p)] += float(seconds)
                    song_rows.append(
                        dict(
                            arm=arm,
                            teacher=teacher,
                            recording=rid,
                            duration=reference["duration"],
                            tetrads=measured["metrics"]["tetrads"]["score"],
                            reference_internal_boundaries=len(ri) - 1,
                            predicted_internal_boundaries=len(pi) - 1,
                            boundary_f1_0_2=boundary["0.2"]["f1"],
                            predicted_X_seconds=sum(
                                b - a for (a, b), label in zip(pi, pl) if label == "X"
                            ),
                            predicted_N_seconds=sum(
                                b - a for (a, b), label in zip(pi, pl) if label == "N"
                            ),
                        )
                    )
                if number % 25 == 0 or number == len(validation_ids):
                    print(f"Audited {arm}: {number}/{len(validation_ids)}", flush=True)

            for (scope, head, policy), values in metrics.items():
                metric_rows.append(
                    dict(
                        arm=arm,
                        scope=scope,
                        component=head,
                        policy=policy,
                        **dict(values),
                        **rates(values),
                    )
                )
            cell_rows.extend(
                cell_row(arm, scope, head, values) for (scope, head), values in cells.items()
            )
            combined = {key: np.concatenate(values) for key, values in joined.items()}
            for teacher in ("F", "E"):
                qualities.extend(quality_rows(arm, teacher, combined, support_counts))
            for (head, value), seconds in sorted(label_seconds.items()):
                label = (
                    (TRIADS[value] if head == "triad" else EXTENSIONS[value])
                    if head in ("triad", "extension")
                    else str(value)
                )
                distributions.append(
                    dict(
                        arm=arm, component=head, value=value, label=label, selected_seconds=seconds
                    )
                )
            for head in HEADS:
                a, b = (
                    metrics[("ALL", head, "whole_agreement")],
                    metrics[("ALL", head, "component_agreement")],
                )
                if b["selected_seconds"] + 1e-7 < a["selected_seconds"] or (
                    head == "complete" and any(abs(a[k] - b[k]) > 1e-7 for k in FIELDS)
                ):
                    raise ValueError("Agreement policy violated coverage/complete-label invariants")

    teacher_rows = []
    for (arm, teacher), total in totals.items():
        measured = {
            m: dict(**dict(v), score=ratio(v["correct_seconds"], v["eligible_seconds"]))
            for m, v in total["metrics"].items()
        }
        for metric in METRICS:
            for key, value in measured[metric].items():
                if not np.isclose(
                    value,
                    identities[(arm, teacher)]["expected_metrics"][metric][key],
                    atol=1e-6,
                    rtol=0,
                ):
                    raise ValueError("Full-timeline rescore differs from original export")
        teacher_rows.append(
            dict(
                arm=arm,
                teacher=teacher,
                recordings=len(validation_ids),
                seconds=total["seconds"],
                metrics=measured,
                boundary={k: boundary_rates(v) for k, v in total["boundaries"].items()},
                segmentation={k: v / total["seconds"] for k, v in total["segmentation"].items()},
                buckets_seconds=dict(total["buckets"]),
            )
        )
    output.mkdir(parents=True)
    write_rows(output / "metrics.csv", metric_rows)
    write_rows(output / "complementarity.csv", cell_rows)
    write_rows(output / "quality_metrics.csv", qualities)
    write_rows(output / "quality_support.csv", support)
    write_rows(output / "agreement_values.csv", distributions)
    write_rows(output / "recordings.csv", song_rows)
    summary = dict(
        protocol=plan["protocol"],
        plan=plan,
        teachers=teacher_rows,
        agreement=[r for r in metric_rows if r["scope"] in ("ALL", "CHORD", "RARE")],
        complementarity=[r for r in cell_rows if r["scope"] in ("ALL", "CHORD", "RARE")],
        rare_qualities=[q for q, kind in rarity.items() if kind == "rare"],
        limitations=[
            "Exposed development; descriptive durations, not independent-song confidence intervals or final teacher qualification.",
            "Hard-label agreement operating points, not calibrated confidence curves; no full-logit replay.",
            "Complete component identity masks OOV and ignores bass; raw-reference Tetrads is a separate metric.",
            "Boundary matching ignores chord identity, includes raw X/gap transitions, excludes track endpoints and uses maximum-cardinality chronological matching, not minimum-distance matching.",
            "Billboard timing includes provider-interpolated boundaries; fine timing is reference-relative.",
            "Oracle union is only a selector diagnostic using ground truth, not deployable policy or a bound on trained student performance.",
        ],
    )
    write_json(output / "summary.json", summary)
    sources = [
        Path(__file__),
        Path("src/acr/evaluation/agreement.py"),
        Path("src/acr/data/guitarset/labels.py"),
        Path("src/acr/vocabulary.py"),
        Path("src/acr/evaluation/guitarset.py"),
        Path("src/acr/evaluation/ted.py"),
        Path("src/acr/evaluation/intervals.py"),
        Path("tools/analyze_eos_errors.py"),
        Path("tools/verify_frontends.py"),
    ]
    write_json(
        output / "run.json",
        dict(
            status="complete",
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            plan_sha256=sha(plan_path),
            results_sha256=verified["results_sha256"],
            checkpoints_sha256=verified["checkpoints_sha256"],
            evidence_sha256=sha(plan["teacher_evidence"]),
            verification_sha256=sha(plan["verification"]),
            teachers=[dict(arm=a, teacher=t, **v) for (a, t), v in identities.items()],
            consumed_artifact_sha256=consumed,
            source_sha256_lf={
                p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for p in sources
            },
            artifact_sha256={p.name: sha(p) for p in output.iterdir() if p.is_file()},
            decision_path=decision_path.as_posix(),
            decisions=decision_count,
            decisions_sha256=sha(decision_path),
            runtime=dict(numpy=np.__version__, mir_eval=mir_eval.__version__),
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--decisions", type=Path, default=DECISIONS)
    args = parser.parse_args()
    audit(args.plan, args.output, args.decisions)
