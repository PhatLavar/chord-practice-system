"""Independently score saved B3 decisions by interval intersection, without model inference."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.agreement import HEADS, POLICIES, sha, write_json
from acr.evaluation.guitarset import timeline
from acr.evaluation.ted import merge_timeline


def verify(folder, decision_path):
    record = json.loads((folder / "run.json").read_text())
    assert record["status"] == "complete"
    for name, expected in record["artifact_sha256"].items():
        assert sha(folder / name) == expected
    assert sha(decision_path) == record["operational_decisions_sha256"]
    assert (
        hashlib.sha256(
            Path("src/acr/evaluation/agreement.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == record["source_sha256_lf"]
    )
    summary = json.loads((folder / "summary.json").read_text())
    plan = summary["plan"]
    rows = list(csv.DictReader(decision_path.open()))
    assert len(rows) == record["operational_decisions"]
    by_song = defaultdict(list)
    for row in rows:
        assert set(row) == {
            "corpus",
            "recording",
            "start",
            "end",
            "F_label",
            "E_label",
            *[h + "_agreement" for h in HEADS],
        }
        by_song[(row["corpus"], row["recording"])].append(row)

    totals = defaultdict(lambda: defaultdict(float))
    distributions, teacher_output = defaultdict(float), defaultdict(float)
    support = list(csv.DictReader((folder / "quality_support.csv").open()))
    rarity = {
        (r["corpus"], r["quality"]): r["rarity"] for r in support if r["partition"] == "train"
    }
    with zipfile.ZipFile(plan["archive"]) as z:
        root = plan["root"] + "/"
        refs = json.loads(z.read(root + plan["models"]["F"]["run"] + "/inputs.json"))[
            "validation_references"
        ]
        assert set(by_song) == {(c, rid) for c, songs in refs.items() for rid in songs}
        for (corpus, rid), predicted in by_song.items():
            bounds = []
            originals = {}
            for teacher, spec in plan["models"].items():
                lines = [
                    line.split(maxsplit=2)
                    for line in z.read(
                        root + spec["run"] + "/selected/" + corpus + "/" + rid + ".lab"
                    )
                    .decode()
                    .splitlines()
                ]
                original, labels = merge_timeline(
                    [[float(a), float(b)] for a, b, _ in lines], [r[2] for r in lines]
                )
                bounds.extend(original.ravel())
                originals[teacher] = (original, labels)
            expected_edges = np.unique(bounds)
            actual_edges = np.asarray(
                [float(r["start"]) for r in predicted] + [float(predicted[-1]["end"])]
            )
            np.testing.assert_array_equal(actual_edges, expected_edges)

            reference = refs[corpus][rid]
            intervals, symbols = timeline(
                reference["events"],
                reference["duration"],
                [r["value"] for r in reference["events"]],
                "X",
            )
            intervals, symbols = merge_timeline(intervals, symbols)
            truth = [map_symbol(s) for s in symbols]
            for row in predicted:
                start, end = float(row["start"]), float(row["end"])
                values = {t: map_symbol(row[t + "_label"]) for t in ("F", "E")}
                for teacher, (original, labels) in originals.items():
                    i = np.searchsorted(original[:, 0], start, side="right") - 1
                    assert row[teacher + "_label"] == labels[i]
                    label = row[teacher + "_label"]
                    teacher_output[
                        (
                            corpus,
                            teacher,
                            "X" if label == "X" else ("N" if label == "N" else "chord"),
                        )
                    ] += (
                        end - start
                    )
                whole = (
                    values["F"]["complete"] >= 0
                    and values["F"]["complete"] == values["E"]["complete"]
                )
                for head in HEADS:
                    f, e = values["F"][head], values["E"][head]
                    agree = f >= 0 and f == e
                    assert (row[head + "_agreement"] == "True") == agree
                    if agree:
                        distributions[(corpus, head, str(f))] += end - start

                for (a, b), target in zip(intervals, truth):
                    seconds = min(end, b) - max(start, a)
                    if seconds <= 0:
                        continue
                    q = target["quality"]
                    scopes = ["ALL", q]
                    if rarity.get((corpus, q)) == "rare":
                        scopes.append("RARE")
                    elif rarity.get((corpus, q)) == "unseen":
                        scopes.append("UNSEEN")
                    for head in HEADS:
                        target_value = target[head]
                        eligible = target_value >= 0
                        absent = target["quality"] == "N" and head in ("root", "triad", "extension")
                        f, e = values["F"][head], values["E"][head]
                        masks = dict(
                            F_only=f >= 0,
                            E_only=e >= 0,
                            whole_agreement=whole and f >= 0,
                            component_agreement=f >= 0 and f == e,
                        )
                        for policy, accepted in masks.items():
                            prediction = e if policy == "E_only" else f
                            increments = dict(
                                audio_seconds=seconds,
                                eligible_seconds=seconds if eligible else 0,
                                selected_seconds=seconds if accepted else 0,
                                selected_eligible_seconds=seconds if accepted and eligible else 0,
                                selected_known_absence_seconds=(
                                    seconds if accepted and absent else 0
                                ),
                                selected_unscorable_seconds=(
                                    seconds if accepted and not eligible and not absent else 0
                                ),
                                scored_selected_seconds=(
                                    seconds if accepted and (eligible or absent) else 0
                                ),
                                correct_seconds=(
                                    seconds
                                    if accepted and eligible and prediction == target_value
                                    else 0
                                ),
                            )
                            for scope in scopes:
                                for key, value in increments.items():
                                    totals[(corpus, scope, head, policy)][key] += value

    metric_rows = []
    for name in ("metrics.csv", "quality_metrics.csv"):
        metric_rows.extend(csv.DictReader((folder / name).open()))
    for row in metric_rows:
        key = tuple(row[k] for k in ("corpus", "scope", "component", "policy"))
        for field, value in totals[key].items():
            assert abs(float(row[field]) - value) < 1e-8, (key, field, row[field], value)
    return dict(
        status="verified",
        metrics_checked=len(metric_rows),
        recordings=len(by_song),
        operational_decisions=len(rows),
        every_decision_boundary_is_prediction_derived=True,
        no_reference_columns_in_operational_decisions=True,
        selection_and_duration_counts_independently_recomputed=True,
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        model_output_seconds=[
            dict(corpus=c, teacher=t, label_group=label, seconds=s)
            for (c, t, label), s in teacher_output.items()
        ],
        component_agreement_label_seconds=[
            dict(corpus=c, component=h, value=value, seconds=s)
            for (c, h, value), s in distributions.items()
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    args = parser.parse_args()
    report = args.report / "verification.json"
    if report.exists():
        raise FileExistsError("Preserve earlier verification reports")
    result = verify(args.report, args.decisions)
    write_json(report, result)
    print(
        "Independent interval-intersection audit passed", result["metrics_checked"], "metric rows."
    )
