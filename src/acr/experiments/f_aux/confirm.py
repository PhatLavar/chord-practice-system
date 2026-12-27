"""F-AUX-v2 section 6: does arm P beat the matched control S and today's recipe C0?

    python -m acr.experiments.f_aux.confirm --root runs/f-aux-v2/full --output <fresh json>

Run once, after all 18 runs. A partial matrix is INVALID and no score is computed for it.
"""

import argparse
from pathlib import Path

import mir_eval
import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json
from acr.data.chroma import CORPORA
from acr.evaluation.metrics import read_lab, reference_timeline
from acr.evaluation.student import quality_of
from acr.experiments.f_aux.protocol import PLAN_V2, load_plan
from acr.experiments.f_aux.score import (
    SCORERS,
    WORKERS,
    flat,
    percent,
    run_report,
    run_scores,
    score_folders,
    seed_summary,
    song_bootstrap,
    validity_problems,
)
from acr.vocabulary import QUALITIES

CONTROLS = ("S", "C0")
CONTRASTS = (("P", "S"), ("P", "C0"), ("S", "C0"))
# Guard: (metric, sign of a loss, limit)
GUARDS = dict(
    G1=[("guitarset", -1, "transfer_guard")],
    G2=[("swd", -1, "transfer_guard")],
    G3=[("maj", -1, "triad_recall_guard"), ("min", -1, "triad_recall_guard")],
    G4=[("dominant", -1, "seventh_guard"), ("sevenths_time", -1, "seventh_guard")],
    G5a=[("N", -1, "no_chord_guard")],
    G5b=[("N_last", -1, "last_no_chord_guard")],
    G5c=[("false_N", 1, "false_no_chord_guard")],
)
SECONDS = ("reference_N", "correct_N", "reference_chord", "false_N", "predicted_N", "total")


# No-chord metrics ----------------------------------------------------------------------------


def no_chord_seconds(reference, folder, rid):
    """Seconds of one song. `reference_chord` is chord time inside the vocabulary (no N, X, OOV)."""
    ri, rl = reference_timeline(reference)
    pi, pl = read_lab((folder / (rid + ".lab")).read_bytes())
    intervals, truth, prediction = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
    row = dict.fromkeys(SECONDS, 0.0)
    for length, symbol, answer in zip(np.diff(intervals).ravel(), truth, prediction):
        length, quality, called = float(length), quality_of(symbol), quality_of(answer) == "N"
        row["total"] += length
        row["predicted_N"] += length * called
        if quality == "N":
            row["reference_N"] += length
            row["correct_N"] += length * called
        elif quality in QUALITIES:
            row["reference_chord"] += length
            row["false_N"] += length * called
    return row


def no_chord_scores(folder, references):
    """Pooled N metrics in percent, plus each song's reference and correct N seconds."""
    rows = {rid: no_chord_seconds(ref, folder, rid) for rid, ref in sorted(references.items())}
    total = {key: sum(row[key] for row in rows.values()) for key in SECONDS}
    recall = percent(total["correct_N"], total["reference_N"])
    # Precision counts predicted N only where the reference is N or a vocabulary chord.
    precision = percent(total["correct_N"], total["correct_N"] + total["false_N"])
    f1 = None
    if recall is not None and precision is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(
        false_N=percent(total["false_N"], total["reference_chord"]),
        recall=recall,
        precision=precision,
        f1=f1,
        predicted_share=percent(total["predicted_N"], total["total"]),
        seconds=total,
        songs={rid: [row["correct_N"], row["reference_N"]] for rid, row in rows.items()},
    )


def confirm_scores(folder, kinds=("selected", "last")):
    """Stage 1's metrics and the N metrics of one run."""
    references = read_json(folder / "references.json")
    return dict(
        scores=run_scores(folder, kinds),
        no_chord={
            kind: {c: no_chord_scores(folder / kind / c, references[c]) for c in CORPORA}
            for kind in kinds
        },
    )


def numbers(result):
    """The numbers the verdict uses. Only G5b looks at the last checkpoint."""
    values = dict(
        flat(result["scores"]["selected"]),
        N_last=result["scores"]["last"]["billboard"]["recall"]["N"],
        false_N=result["no_chord"]["selected"]["billboard"]["false_N"],
    )
    if any(v is None or not np.isfinite(v) for v in values.values()):
        raise ValueError("A verdict metric is missing or non-finite")
    return values


# Decision ------------------------------------------------------------------------------------


def paired_contrast(rows):
    """contrast(a, b, key): paired differences a - b over seeds. rows[seed][arm] = numbers."""

    def contrast(a, b, key="tetrads"):
        return seed_summary([rows[s][a][key] - rows[s][b][key] for s in sorted(rows)])

    return contrast


def guard_table(contrast, arm, controls, rule, base="C0", names=tuple(GUARDS)):
    """G1 to G4 of `arm` against `base`, and the no-chord guards G5a to G5c against each control."""
    guards = {}
    for name in names:
        changes, holds = {}, True
        for key, sign, limit in GUARDS[name]:
            for control in controls if name.startswith("G5") else (base,):
                change = contrast(arm, control, key)
                changes[f"{key} {arm}-{control}"] = change
                holds = holds and sign * change["mean"] <= rule[limit]
        guards[name] = dict(holds=holds, change=changes)
    return guards


def decide(rows, interval, rule):
    """Verdict of section 6. rows[seed][arm] = `numbers`; interval = song interval of P - S."""
    contrast = paired_contrast(rows)
    contrasts = {f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS}
    first, effect = contrasts["P-S"], rule["effect"]
    checks = dict(
        E1=first["mean"] >= effect and all(v > 0 for v in first["per_seed"]),
        E2=contrasts["P-C0"]["mean"] >= effect,
        E3=interval[0] > 0,
    )
    guards = guard_table(contrast, "P", CONTROLS, rule)
    safe = all(g["holds"] for g in guards.values())
    if first["mean"] <= -rule["harm"] or not safe:
        verdict = "HARM"
    elif all(checks.values()):
        verdict = "CONFIRMED ON DEV"
    elif checks["E2"] and contrasts["S-C0"]["mean"] >= effect:
        verdict = "SCHEDULE"  # E2 holds, so E1 or E3 has failed
    else:
        verdict = "NOT CONFIRMED"
    return dict(
        verdict=verdict,
        checks=checks,
        guards=guards,
        contrasts=contrasts,
        song_interval_95=interval,
    )


# Report only ---------------------------------------------------------------------------------


def influence(songs, effect, primary=("P", "S"), pairs=CONTRASTS):
    """Contrasts without one song. songs[arm] = one {song: [correct, eligible]} per seed.

    The song is chosen by its weight in the `primary` contrast.
    """
    first, second = primary
    names = sorted(songs[first][0])
    if any(sorted(s) != names for runs in songs.values() for s in runs):
        raise ValueError("Every run needs the same songs")
    values = {arm: np.array([[s[n] for n in names] for s in runs]) for arm, runs in songs.items()}
    without = {}
    for arm, seconds in values.items():
        rest = seconds.sum(axis=1, keepdims=True) - seconds  # seeds x songs x 2
        without[arm] = 100 * rest[..., 0] / rest[..., 1]
    full = {arm: 100 * v[..., 0].sum(axis=1) / v[..., 1].sum(axis=1) for arm, v in values.items()}
    gain = (without[first] - without[second]).mean(axis=0)
    mean = (full[first] - full[second]).mean()

    def entry(index):
        return dict(
            song=names[index],
            thin=bool(mean >= effect > gain[index]),
            contrasts={
                f"{a}-{b}": seed_summary(without[a][:, index] - without[b][:, index])
                for a, b in pairs
            },
        )

    return dict(
        most_influential=entry(int(np.abs(gain - mean).argmax())),
        lowest_gain_without=entry(int(gain.argmin())),
    )


def songs_losing_no_chord(songs, arm="P", controls=CONTROLS):
    """Songs whose correct N seconds, averaged over seeds, are lower in `arm` than in a control."""
    names = [n for n in sorted(songs[arm][0]) if songs[arm][0][n][1] > 0]
    mean = {
        name: {n: float(np.mean([s[n][0] for s in runs])) for n in names}
        for name, runs in songs.items()
    }
    result = {}
    for control in controls:
        change = {n: mean[arm][n] - mean[control][n] for n in names}
        lost = {n: v for n, v in sorted(change.items(), key=lambda item: item[1]) if v < 0}
        result[f"{arm}-{control}"] = dict(
            songs_with_N=len(names), songs_losing_N=len(lost), seconds_lost=lost
        )
    return result


def verdict_rows(results, plan, smoke, read=numbers):
    """rows[seed][arm] = the verdict's numbers; a ValueError makes the matrix INVALID."""
    count = {len(r["scores"]["selected"]["billboard"]["songs"]) for r in results.values()}
    if not smoke and count != {plan["decision"]["billboard_dev_songs"]}:
        raise ValueError(f"{sorted(count)} Billboard development songs")
    return {s: {a: read(results[s, a]) for a in plan["order"]} for s in plan["seeds"]}


def billboard_songs(results, plan, part, kind="selected"):
    """{arm: one {song: [correct, eligible]} per seed} on Billboard dev at one checkpoint."""
    return {
        a: [results[s, a][part][kind]["billboard"]["songs"] for s in plan["seeds"]]
        for a in plan["order"]
    }


def full_report(results, folders):
    """Every run's stage 1 report fields and no-chord metrics."""
    runs = {}
    for (seed, arm), result in results.items():
        no_chord = {
            kind: {c: {k: v for k, v in r.items() if k != "songs"} for c, r in part.items()}
            for kind, part in result["no_chord"].items()
        }
        runs[f"{seed}/{arm}"] = dict(
            run_report(folders[seed, arm], result["scores"]), no_chord=no_chord
        )
    return runs


def evaluate_matrix(root, plan_path=PLAN_V2, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-aux-v2":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons)

    problems, folders = validity_problems(root, plan, plan_path, smoke)
    if folders and not smoke:
        pin = plan["inputs"]["cache_metadata_sha256"]
        for (seed, arm), folder in folders.items():
            used = read_json(folder / "run.json")["identity"]["inputs"]
            if used.get("auxiliary_metadata_sha256") != pin:
                problems.append(f"{seed}/{arm}: auxiliary cache differs from its pin")
    if problems:
        return invalid(problems)
    results = score_folders(folders, confirm_scores, workers)
    try:
        rows = verdict_rows(results, plan, smoke)
    except ValueError as error:
        return invalid([str(error)])
    rule, tetrads = plan["decision"], billboard_songs(results, plan, "scores")
    interval = song_bootstrap(tetrads["P"], tetrads["S"], rule["bootstrap"])
    decision = decide(rows, interval, rule)
    confirmed = decision["verdict"] == "CONFIRMED ON DEV"
    chosen = rule["representative_seed"]
    summary = read_json(folders[chosen, "P"] / "summary.json")
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        decision=decision,
        candidate="P" if confirmed and not smoke else "none; keep the current F",
        representative_of_P=dict(
            seed=chosen,
            selected_state_sha256=summary["selected_state_sha256"],
            note="fixed before training; it matters only if P is confirmed",
        ),
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=dict(
            influence=influence(tetrads, rule["effect"]),
            songs_losing_N=songs_losing_no_chord(billboard_songs(results, plan, "no_chord")),
            runs=full_report(results, folders),
        ),
        scope="These 110 exposed development songs only; needs an independent rescoring first.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_V2)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing verdict; choose a fresh output")
    result = evaluate_matrix(args.root, args.plan, args.smoke, args.workers)
    write_json(args.output, result)
    print("scorer:", result["verdict"], "; ".join(result.get("reasons", [])[:5]))


if __name__ == "__main__":
    main()
