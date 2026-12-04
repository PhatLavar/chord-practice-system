"""Duration-based partial-label agreement on frozen free-running F/E timelines."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import mir_eval
import numpy as np

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import validate
from acr.evaluation.ted import merge_timeline
from acr.vocabulary import QUALITIES

HEADS = ("gate", "root", "triad", "extension", "complete")
POLICIES = ("F_only", "E_only", "whole_agreement", "component_agreement")
FIELDS = (
    "audio_seconds",
    "eligible_seconds",
    "selected_seconds",
    "selected_eligible_seconds",
    "selected_known_absence_seconds",
    "selected_unscorable_seconds",
    "scored_selected_seconds",
    "correct_seconds",
)
CELLS = (
    "eligible_seconds",
    "both_correct_seconds",
    "F_only_correct_seconds",
    "E_only_correct_seconds",
    "both_wrong_seconds",
    "both_known_seconds",
    "known_agreement_seconds",
    "known_disagreement_seconds",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=None)
def decomposition(symbol):
    mapped = map_symbol(symbol)
    return tuple(mapped[h] for h in HEADS), mapped["quality"]


def components(symbols, prediction=False):
    values, qualities = zip(*(decomposition(symbol) for symbol in symbols))
    array = np.asarray(values, dtype=np.int64)
    if prediction and any(value[4] < 0 and symbol != "X" for value, symbol in zip(values, symbols)):
        raise ValueError(
            "Teacher emitted a label outside its fixed N/X/14-quality output vocabulary"
        )
    return array, np.asarray(qualities)


def continuous(intervals, symbols, duration):
    intervals = validate(intervals, symbols)
    if abs(intervals[0, 0]) > 1e-8 or abs(intervals[-1, 1] - duration) > 1e-8:
        raise ValueError("Timeline does not cover the complete recording")
    intervals, symbols = merge_timeline(intervals, symbols)
    intervals[0, 0], intervals[-1, 1] = 0.0, duration
    return intervals, symbols


def policy_masks(f, e):
    if f.shape != e.shape or f.ndim != 2 or f.shape[1] != len(HEADS):
        raise ValueError("Expected matched complete-chord component arrays")
    whole = (f[:, 4] >= 0) & (f[:, 4] == e[:, 4])
    masks = dict(
        F_only=f >= 0,
        E_only=e >= 0,
        whole_agreement=(f >= 0) & whole[:, None],
        component_agreement=(f >= 0) & (f == e),
    )
    assert np.array_equal(masks["whole_agreement"][:, 4], masks["component_agreement"][:, 4])
    return masks


def decisions(f_intervals, f_labels, e_intervals, e_labels, duration):
    """The operational selection function deliberately has no reference argument."""
    f_intervals, f_labels = continuous(f_intervals, f_labels, duration)
    e_intervals, e_labels = continuous(e_intervals, e_labels, duration)
    intervals, f_labels, e_labels = mir_eval.util.merge_labeled_intervals(
        f_intervals, f_labels, e_intervals, e_labels
    )
    f, _ = components(f_labels, prediction=True)
    e, _ = components(e_labels, prediction=True)
    return dict(
        intervals=intervals,
        F=f,
        E=e,
        F_labels=f_labels,
        E_labels=e_labels,
        masks=policy_masks(f, e),
    )


def scoring_slices(decision, reference):
    ref, labels = timeline(
        reference["events"], reference["duration"], [r["value"] for r in reference["events"]], "X"
    )
    ref, labels = continuous(ref, labels, reference["duration"])
    truth, quality = components(labels)
    edges = np.unique(np.r_[decision["intervals"].ravel(), ref.ravel()])
    duration = np.diff(edges)
    di = np.searchsorted(decision["intervals"][:, 0], edges[:-1], side="right") - 1
    ri = np.searchsorted(ref[:, 0], edges[:-1], side="right") - 1
    if (duration <= 0).any() or (di < 0).any() or (ri < 0).any():
        raise ValueError("Invalid scoring partition")
    return dict(
        seconds=duration,
        truth=truth[ri],
        quality=quality[ri],
        F=decision["F"][di],
        E=decision["E"][di],
        masks={k: v[di] for k, v in decision["masks"].items()},
    )


def tally(target, prediction, selected, seconds, absence):
    """Known N is a false positive for selected chord components; X/OOV stay unscored."""
    eligible = target >= 0
    selected_eligible = selected & eligible
    selected_absence = selected & absence
    scored = selected & (eligible | absence)
    correct = selected_eligible & (prediction == target)
    masks = (
        np.ones(len(target), dtype=bool),
        eligible,
        selected,
        selected_eligible,
        selected_absence,
        selected & ~eligible & ~absence,
        scored,
        correct,
    )
    return {key: float(seconds[mask].sum()) for key, mask in zip(FIELDS, masks)}


def complementarity(target, f, e, seconds):
    eligible = target >= 0
    fc, ec = (f == target) & eligible, (e == target) & eligible
    known = (f >= 0) & (e >= 0) & eligible
    masks = (
        eligible,
        fc & ec,
        fc & ~ec,
        ~fc & ec,
        eligible & ~fc & ~ec,
        known,
        known & (f == e),
        known & (f != e),
    )
    return {key: float(seconds[mask].sum()) for key, mask in zip(CELLS, masks)}


def rates(row):
    ratio = lambda a, b: row[a] / row[b] if row[b] else None
    return dict(
        precision=ratio("correct_seconds", "scored_selected_seconds"),
        coverage=ratio("selected_eligible_seconds", "eligible_seconds"),
        correct_coverage=ratio("correct_seconds", "eligible_seconds"),
        audio_coverage=ratio("selected_seconds", "audio_seconds"),
        selected_scorable_fraction=ratio("scored_selected_seconds", "selected_seconds"),
    )


def quality_support(references, roles, fraction):
    counts = defaultdict(lambda: dict(seconds=0.0, events=0, recordings=set(), groups=set()))
    for rid, reference in references.items():
        for event in reference["events"]:
            duration = min(reference["duration"], event["time"] + event["duration"]) - max(
                0.0, event["time"]
            )
            if duration <= 0:
                continue
            quality = decomposition(event["value"])[1]
            counts[(roles[rid], quality)]["events"] += 1

        intervals, labels = timeline(
            reference["events"],
            reference["duration"],
            [e["value"] for e in reference["events"]],
            "X",
        )
        intervals, labels = continuous(intervals, labels, reference["duration"])
        for (start, end), label in zip(intervals, labels):
            quality = decomposition(label)[1]
            item = counts[(roles[rid], quality)]
            item["seconds"] += end - start
            item["recordings"].add(rid)
            item["groups"].add(rid.rsplit("_", 1)[0])

    total = sum(counts[("train", q)]["seconds"] for q in QUALITIES)
    if total <= 0:
        raise ValueError("No supported training chord duration for rarity definition")
    rarity = {
        q: (
            "unseen"
            if counts[("train", q)]["seconds"] == 0
            else ("rare" if counts[("train", q)]["seconds"] / total < fraction else "common")
        )
        for q in QUALITIES
    }
    rows = []
    for partition in ("train", "validation"):
        for quality in [*QUALITIES, "N", "X", "OOV"]:
            item = counts[(partition, quality)]
            rows.append(
                dict(
                    partition=partition,
                    quality=quality,
                    rarity=rarity.get(quality, "outside_rarity_scope"),
                    seconds=item["seconds"],
                    events=item["events"],
                    recordings=len(item["recordings"]),
                    recording_pair_groups=len(item["groups"]),
                    train_supported_chord_fraction=(
                        counts[("train", quality)]["seconds"] / total
                        if quality in QUALITIES
                        else None
                    ),
                )
            )
    return rarity, rows


def read_lab(raw):
    rows = [line.split(maxsplit=2) for line in raw.decode().splitlines() if line.strip()]
    return np.asarray([[float(a), float(b)] for a, b, _ in rows]), [row[2] for row in rows]


def analyze(plan_path, output, decision_path=None):
    if output.exists() or (decision_path is not None and decision_path.exists()):
        raise FileExistsError("Preserve old analyses; use fresh output paths")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (
        plan["protocol"] != "b3-hard-component-agreement-v1"
        or tuple(plan["components"]) != HEADS
        or tuple(plan["policies"]) != POLICIES
        or plan["rare_fraction"] != 0.01
    ):
        raise ValueError("Expected the frozen B3 agreement protocol")
    archive = Path(plan["archive"])
    if sha(archive) != plan["archive_sha256"]:
        raise ValueError("Verified source archive changed")

    metrics, cells = defaultdict(lambda: defaultdict(float)), defaultdict(
        lambda: defaultdict(float)
    )
    supports, selected_songs, selected_groups = [], defaultdict(set), defaultdict(set)
    source_hashes, proposed = {}, []
    with zipfile.ZipFile(archive) as z:
        root = plan["root"] + "/"
        manifest = json.loads(z.read(root + "export_manifest.json"))

        def raw(name):
            data = z.read(root + name)
            checksum = hashlib.sha256(data).hexdigest()
            if checksum != manifest[name]:
                raise ValueError("Consumed archive artifact changed: " + name)
            source_hashes[name] = checksum
            return data

        def get(name):
            return json.loads(raw(name))

        inputs = {}
        for teacher, spec in plan["models"].items():
            prefix = spec["run"] + "/"
            run, measured = get(prefix + "run.json"), get(prefix + "metrics.json")
            if (
                run["status"] != "complete"
                or run["identity"]["plan"]["seed"] != plan["seed"]
                or run["identity"]["arm"] != "mixture"
                or measured["selected_update"] != spec["selected_update"]
                or measured["selected_state_sha256"] != spec["state_sha256"]
                or manifest[prefix + "best.pt"] != spec["checkpoint_sha256"]
            ):
                raise ValueError("Teacher differs from the frozen selected pair")
            inputs[teacher] = get(prefix + "inputs.json")

        if inputs["F"]["validation_references"] != inputs["E"]["validation_references"]:
            raise ValueError("Teacher raw-reference pools differ")

        for corpus in plan["corpora"]:
            refs = inputs["F"]["validation_references"][corpus]
            all_refs = get(f"inputs/sources/{corpus}/btc/references.json")
            meta = get(f"inputs/sources/{corpus}/btc/metadata.json")
            roles = meta["recordings"]
            if set(refs) != {rid for rid, part in roles.items() if part == "validation"} or any(
                all_refs[rid] != ref for rid, ref in refs.items()
            ):
                raise ValueError("Unexpected validation cohort")
            rarity, support = quality_support(all_refs, roles, plan["rare_fraction"])
            supports.extend(dict(corpus=corpus, **row) for row in support)

            for rid, reference in sorted(refs.items()):
                labs = {
                    t: read_lab(raw(spec["run"] + "/selected/" + corpus + "/" + rid + ".lab"))
                    for t, spec in plan["models"].items()
                }
                decision = decisions(*labs["F"], *labs["E"], reference["duration"])
                if decision_path is not None:
                    for i, (start, end) in enumerate(decision["intervals"]):
                        proposed.append(
                            dict(
                                corpus=corpus,
                                recording=rid,
                                start=start,
                                end=end,
                                F_label=decision["F_labels"][i],
                                E_label=decision["E_labels"][i],
                                **{
                                    h
                                    + "_agreement": bool(
                                        decision["masks"]["component_agreement"][i, j]
                                    )
                                    for j, h in enumerate(HEADS)
                                },
                            )
                        )
                sliced = scoring_slices(decision, reference)
                quality = sliced["quality"]
                subsets = {
                    "ALL": np.ones(len(quality), dtype=bool),
                    **{q: quality == q for q in [*QUALITIES, "N", "X", "OOV"]},
                    "RARE": np.isin(quality, [q for q in QUALITIES if rarity[q] == "rare"]),
                    "UNSEEN": np.isin(quality, [q for q in QUALITIES if rarity[q] == "unseen"]),
                }

                for scope, subset in subsets.items():
                    for j, head in enumerate(HEADS):
                        truth, f, e = (sliced[key][subset, j] for key in ("truth", "F", "E"))
                        seconds = sliced["seconds"][subset]
                        absence = (
                            (sliced["truth"][subset, 4] == 0)
                            if head in ("root", "triad", "extension")
                            else np.zeros(len(truth), dtype=bool)
                        )
                        key = (corpus, scope, head)
                        for name, value in complementarity(truth, f, e, seconds).items():
                            cells[key][name] += value

                        for policy in POLICIES:
                            selected = sliced["masks"][policy][subset, j]
                            prediction = e if policy == "E_only" else f
                            key = (corpus, scope, head, policy)
                            for name, value in tally(
                                truth, prediction, selected, seconds, absence
                            ).items():
                                metrics[key][name] += value
                            if np.any(selected):
                                selected_songs[key].add(rid)
                                selected_groups[key].add(rid.rsplit("_", 1)[0])
                print("Aligned", corpus, rid, flush=True)

    rows = [
        dict(
            corpus=c,
            scope=s,
            component=h,
            policy=p,
            **dict(values),
            **rates(values),
            selected_recordings=len(selected_songs[(c, s, h, p)]),
            selected_recording_pair_groups=len(selected_groups[(c, s, h, p)]),
        )
        for (c, s, h, p), values in metrics.items()
    ]
    complement = []
    for (corpus, scope, head), values in cells.items():
        eligible = values["eligible_seconds"]
        if (
            abs(
                sum(
                    values[k]
                    for k in (
                        "both_correct_seconds",
                        "F_only_correct_seconds",
                        "E_only_correct_seconds",
                        "both_wrong_seconds",
                    )
                )
                - eligible
            )
            > 1e-8
        ):
            raise ValueError("Complementarity cells do not sum to eligible duration")
        correct = lambda *names: (
            sum(values[name] for name in names) / eligible if eligible else None
        )
        complement.append(
            dict(
                corpus=corpus,
                scope=scope,
                component=head,
                **dict(values),
                F_accuracy=correct("both_correct_seconds", "F_only_correct_seconds"),
                E_accuracy=correct("both_correct_seconds", "E_only_correct_seconds"),
                oracle_union_accuracy=correct(
                    "both_correct_seconds", "F_only_correct_seconds", "E_only_correct_seconds"
                ),
                oracle_gain_over_F=correct("E_only_correct_seconds"),
            )
        )

    for corpus in plan["corpora"]:
        for scope in {r["scope"] for r in rows}:
            for head in HEADS:
                whole = metrics[(corpus, scope, head, "whole_agreement")]
                partial = metrics[(corpus, scope, head, "component_agreement")]
                if partial["selected_eligible_seconds"] + 1e-8 < whole["selected_eligible_seconds"]:
                    raise ValueError("Component agreement lost whole-agreement coverage")
                if head == "complete" and any(abs(partial[k] - whole[k]) > 1e-8 for k in FIELDS):
                    raise ValueError("Partial agreement invented a complete chord")

    output.mkdir(parents=True)
    write_rows(output / "metrics.csv", [r for r in rows if r["scope"] == "ALL"])
    write_rows(output / "quality_metrics.csv", [r for r in rows if r["scope"] != "ALL"])
    write_rows(output / "complementarity.csv", complement)
    write_rows(output / "quality_support.csv", supports)
    summary = dict(
        protocol=plan["protocol"],
        plan=plan,
        metrics=[r for r in rows if r["scope"] == "ALL"],
        complementarity=[r for r in complement if r["scope"] == "ALL"],
        rare_qualities={
            c: [
                r["quality"]
                for r in supports
                if r["corpus"] == c and r["partition"] == "train" and r["rarity"] == "rare"
            ]
            for c in plan["corpora"]
        },
        scope=plan["scope"],
    )
    write_json(output / "summary.json", summary)
    if decision_path is not None:
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(decision_path, proposed)

    record = dict(
        status="complete",
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        plan_sha256=sha(plan_path),
        archive_sha256=plan["archive_sha256"],
        consumed_artifact_sha256=source_hashes,
        artifact_sha256={p.name: sha(p) for p in output.iterdir() if p.is_file()},
        operational_decisions_sha256=sha(decision_path) if decision_path is not None else None,
        operational_decisions=len(proposed) if decision_path is not None else None,
        runtime=dict(numpy=np.__version__, mir_eval=mir_eval.__version__),
    )
    write_json(output / "run.json", record)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("configs/baselines/component-agreement.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    analyze(args.plan, args.output, args.decisions)
