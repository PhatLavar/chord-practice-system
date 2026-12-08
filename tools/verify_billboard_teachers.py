"""Independently intersect saved B13 decisions with references and verify audit tables."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import mir_eval
import numpy as np

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.agreement import HEADS, POLICIES, sha, write_json
from acr.evaluation.guitarset import timeline
from acr.evaluation.ted import merge_timeline
from analyze_billboard_teachers import OUTPUT


def verify(folder):
    record = json.loads((folder / "run.json").read_text())
    assert record["status"] == "complete"
    for name, expected in record["artifact_sha256"].items():
        assert sha(folder / name) == expected, name
    for name, expected in record["source_sha256_lf"].items():
        assert (
            hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
        ), name
    decision_path = Path(record["decision_path"])
    assert sha(decision_path) == record["decisions_sha256"]
    summary = json.loads((folder / "summary.json").read_text())
    plan = summary["plan"]
    assert sha(plan["results"]) == record["results_sha256"]
    assert sha(plan["checkpoints"]) == record["checkpoints_sha256"]
    assert sha(plan["teacher_evidence"]) == record["evidence_sha256"]
    assert sha(plan["verification"]) == record["verification_sha256"]
    support = list(csv.DictReader((folder / "quality_support.csv").open()))
    rarity = {row["quality"]: row["rarity"] for row in support if row["partition"] == "train"}
    by_song = defaultdict(list)
    for row in csv.DictReader(decision_path.open()):
        assert set(row) == {
            "arm",
            "recording",
            "start",
            "end",
            "F_label",
            "E_label",
            *[h + "_agreement" for h in HEADS],
        }
        by_song[(row["arm"], row["recording"])].append(row)
    assert sum(map(len, by_song.values())) == record["decisions"]

    totals, cells = defaultdict(Counter), defaultdict(Counter)
    distributions, quality_predictions = Counter(), defaultdict(Counter)
    timing = defaultdict(Counter)
    with zipfile.ZipFile(plan["results"]) as archive:
        root = archive.namelist()[0].split("/")[0] + "/"
        manifest = json.loads(archive.read(root + "export_manifest.json"))
        for name, expected in record["consumed_artifact_sha256"].items():
            content = archive.read(root + name)
            assert manifest[name] == hashlib.sha256(content).hexdigest() == expected, name
        get = lambda name: json.loads(archive.read(root + name))
        base = f"inputs/data/processed/whole-record-nnls1/full/{plan['corpus']}/"
        refs = get(base + "references.json")
        roles = get(base + "metadata.json")["identity"]["roles"]
        ids = {rid for rid, role in roles.items() if role == "validation"}
        assert set(by_song) == {(arm, rid) for arm in plan["arms"] for rid in ids}
        for (arm, rid), rows in by_song.items():
            starts = np.asarray([float(row["start"]) for row in rows])
            ends = np.asarray([float(row["end"]) for row in rows])
            assert np.all(ends > starts) and np.array_equal(starts[1:], ends[:-1])
            assert starts[0] == 0 and abs(ends[-1] - refs[rid]["duration"]) < 1e-8
            source_edges = []
            predicted = {}
            pi_by_teacher = {}
            for teacher, family in (("F", "btc"), ("E", "ted")):
                text = archive.read(
                    root + f"full/{arm}/{family}/train/selected/billboard/{rid}.lab"
                ).decode()
                lab = [line.split(maxsplit=2) for line in text.splitlines() if line.strip()]
                pi, labels = merge_timeline(
                    [[float(a), float(b)] for a, b, _ in lab], [r[2] for r in lab]
                )
                source_edges.extend(pi.ravel())
                indices = np.searchsorted(pi[:, 0], (starts + ends) / 2, side="right") - 1
                assert [row[teacher + "_label"] for row in rows] == [labels[i] for i in indices]
                mappings = {label: map_symbol(label) for label in set(labels)}
                predicted[teacher] = np.asarray(
                    [[mappings[row[teacher + "_label"]][head] for head in HEADS] for row in rows]
                )
                pi_by_teacher[teacher] = pi
                for row, duration in zip(rows, ends - starts):
                    quality_predictions[
                        (arm, teacher, mappings[row[teacher + "_label"]]["quality"])
                    ]["predicted_seconds"] += duration
            np.testing.assert_array_equal(np.unique(source_edges), np.r_[starts, ends[-1]])
            f, e = predicted["F"], predicted["E"]
            whole = (f[:, 4] >= 0) & (f[:, 4] == e[:, 4])
            accepted = {
                "F_only": f >= 0,
                "E_only": e >= 0,
                "whole_agreement": (f >= 0) & whole[:, None],
                "component_agreement": (f >= 0) & (f == e),
            }
            for j, head in enumerate(HEADS):
                assert [row[head + "_agreement"] for row in rows] == [
                    str(bool(v)) for v in accepted["component_agreement"][:, j]
                ]
                for value in np.unique(f[:, j]):
                    mask = accepted["component_agreement"][:, j] & (f[:, j] == value)
                    if mask.any():
                        distributions[(arm, head, int(value))] += float((ends - starts)[mask].sum())

            ri, labels = timeline(
                refs[rid]["events"],
                refs[rid]["duration"],
                [r["value"] for r in refs[rid]["events"]],
                "X",
            )
            ri, labels = merge_timeline(ri, labels)
            assert abs(sum(b - a for a, b in ri) - refs[rid]["duration"]) < 1e-7
            for teacher, pi in pi_by_teacher.items():
                for tolerance in plan["boundary_tolerances_seconds"]:
                    matches = mir_eval.util.match_events(ri[1:, 0], pi[1:, 0], tolerance)
                    timing[(arm, teacher, str(tolerance))].update(
                        reference=len(ri) - 1, predicted=len(pi) - 1, matched=len(matches)
                    )

            # Intersect each original reference interval with prediction-derived rows.
            # This does not reuse the audit's common-edge scoring_slices or tally.
            for (start, end), label in zip(ri, labels):
                first = np.searchsorted(ends, start, side="right")
                last = np.searchsorted(starts, end, side="left")
                seconds = np.minimum(end, ends[first:last]) - np.maximum(start, starts[first:last])
                assert (seconds > 0).all()
                target = map_symbol(label)
                quality = target["quality"]
                scope_names = ["ALL", quality]
                if quality not in ("N", "X"):
                    scope_names.append("CHORD")
                if rarity.get(quality) in ("rare", "unseen"):
                    scope_names.append(rarity[quality].upper())
                for j, head in enumerate(HEADS):
                    truth = target[head]
                    pf, pe = f[first:last, j], e[first:last, j]
                    eligible = truth >= 0
                    fc, ec = (pf == truth) & eligible, (pe == truth) & eligible
                    known = (pf >= 0) & (pe >= 0) & eligible
                    absent = quality == "N" and head in ("root", "triad", "extension")
                    cell_values = dict(
                        eligible_seconds=float(seconds.sum()) if eligible else 0.0,
                        both_correct_seconds=float(seconds[fc & ec].sum()),
                        F_only_correct_seconds=float(seconds[fc & ~ec].sum()),
                        E_only_correct_seconds=float(seconds[~fc & ec].sum()),
                        both_wrong_seconds=float(seconds[~fc & ~ec].sum()) if eligible else 0.0,
                        both_known_seconds=float(seconds[known].sum()),
                        known_agreement_seconds=float(seconds[known & (pf == pe)].sum()),
                        known_disagreement_seconds=float(seconds[known & (pf != pe)].sum()),
                    )
                    for scope in scope_names:
                        cells[(arm, scope, head)].update(cell_values)
                    for policy in POLICIES:
                        selected = accepted[policy][first:last, j]
                        prediction = pe if policy == "E_only" else pf
                        selected_seconds = float(seconds[selected].sum())
                        values = dict(
                            audio_seconds=float(seconds.sum()),
                            eligible_seconds=float(seconds.sum()) if eligible else 0.0,
                            selected_seconds=selected_seconds,
                            selected_eligible_seconds=selected_seconds if eligible else 0.0,
                            selected_known_absence_seconds=selected_seconds if absent else 0.0,
                            selected_unscorable_seconds=(
                                selected_seconds if not eligible and not absent else 0.0
                            ),
                            scored_selected_seconds=selected_seconds if eligible or absent else 0.0,
                            correct_seconds=(
                                float(seconds[selected & (prediction == truth)].sum())
                                if eligible
                                else 0.0
                            ),
                        )
                        for scope in scope_names:
                            totals[(arm, scope, head, policy)].update(values)
                if target["complete"] >= 0:
                    for teacher in ("F", "E"):
                        for row, seconds_one in zip(rows[first:last], seconds):
                            pq = map_symbol(row[teacher + "_label"])["quality"]
                            quality_predictions[(arm, teacher, pq)][
                                "scored_prediction_seconds"
                            ] += seconds_one

    def same(actual, expected, name):
        assert abs(float(actual) - float(expected)) < 1e-6, (name, actual, expected)

    metric_rows = list(csv.DictReader((folder / "metrics.csv").open()))
    for row in metric_rows:
        key = tuple(row[k] for k in ("arm", "scope", "component", "policy"))
        for field, value in totals[key].items():
            same(row[field], value, (key, field))
    cell_rows = list(csv.DictReader((folder / "complementarity.csv").open()))
    for row in cell_rows:
        key = tuple(row[k] for k in ("arm", "scope", "component"))
        for field, value in cells[key].items():
            same(row[field], value, (key, field))
    for row in csv.DictReader((folder / "quality_metrics.csv").open()):
        arm, teacher, quality = (row[k] for k in ("arm", "teacher", "quality"))
        counts = totals[(arm, quality, "complete", teacher + "_only")]
        for field, original in (
            ("reference_seconds", "audio_seconds"),
            ("eligible_complete_seconds", "eligible_seconds"),
            ("correct_complete_seconds", "correct_seconds"),
        ):
            same(row[field], counts[original], (arm, teacher, quality, field))
        for field in ("predicted_seconds", "scored_prediction_seconds"):
            same(
                row[field],
                quality_predictions[(arm, teacher, quality)][field],
                (arm, teacher, quality, field),
            )
    for row in csv.DictReader((folder / "agreement_values.csv").open()):
        same(
            row["selected_seconds"],
            distributions[(row["arm"], row["component"], int(row["value"]))],
            "agreement distribution",
        )
    for teacher in summary["teachers"]:
        for tolerance, row in teacher["boundary"].items():
            for field, value in timing[(teacher["arm"], teacher["teacher"], tolerance)].items():
                same(row[field], value, (teacher["arm"], teacher["teacher"], tolerance, field))
    return dict(
        status="passed",
        metric_rows=len(metric_rows),
        complementarity_rows=len(cell_rows),
        recording_pairs=len(by_song),
        decisions=record["decisions"],
        all_policy_masks_and_prediction_only_boundaries_verified=True,
        independent_reference_intersections=True,
        boundary_cardinality_independently_matched=True,
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = verify(args.folder)
    path = args.folder / "verification.json"
    if path.exists():
        raise FileExistsError("Preserve existing verification")
    write_json(path, result)
    print(json.dumps(result, indent=2))
