"""F-LEN-v1 section 6: does training F for longer on the same songs help, and where does it stop?

    python -m acr.experiments.f_aux.length --root runs/f-len-v1/full --output <fresh json>

Run once, after all 18 runs. A partial matrix is INVALID and no score is computed for it. The order
is fixed: L4 against C0 first; L8 counts only after that. The best score is never simply picked.
"""

import argparse
from itertools import combinations
from pathlib import Path

import mir_eval
import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json
from acr.experiments.f_aux.confirm import (
    billboard_songs,
    confirm_scores,
    full_report,
    guard_table,
    influence,
    numbers,
    paired_contrast,
    songs_losing_no_chord,
    verdict_rows,
)
from acr.experiments.f_aux.protocol import PLAN_LEN, load_plan
from acr.experiments.f_aux.run import saved_draws, settings_for
from acr.experiments.f_aux.score import (
    SCORERS,
    WORKERS,
    score_folders,
    seed_summary,
    song_bootstrap,
    validity_problems,
)

CONTRASTS = (("L4", "C0"), ("L8", "L4"), ("L8", "C0"))
# Verdict: (base recipe for later data comparisons, what may be said about it)
BASE = {
    "HARM": ("C0", "the longer run is worse or fails a guard"),
    "LONGER HELPS, FLAT": ("L4", "doubling 4,000 updates added less than the step 2 limit"),
    "LONGER HELPS, STILL IMPROVING": ("L8", "not shown to have converged"),
    "LONGER HELPS, L8 UNSAFE": ("L4", "8,000 updates gain more but fail a guard"),
    "LATE GAIN": ("C0", "a lead only, put to PhatLavar"),
    "NO USEFUL GAIN": ("C0", "4,000 updates do not show a useful gain"),
}


# Validity ------------------------------------------------------------------------------------


def length_problems(folders, plan, smoke):
    """Each arm has its own length and checks; arms of a seed share the draws both have trained."""
    problems, draws = [], {}
    for (seed, arm), folder in folders.items():
        settings = settings_for(plan, smoke, arm)
        if read_json(folder / "run.json")["identity"]["effective"] != settings:
            problems.append(f"{seed}/{arm}: trained with other settings")
        draws[seed, arm] = saved_draws(folder)
        every, updates = settings["check_every"], settings["updates"]
        if list(draws[seed, arm]) != list(range(every, updates + 1, every)):
            problems.append(f"{seed}/{arm}: other checks than planned")
    for seed in plan["seeds"]:
        for a, b in combinations(plan["order"], 2):
            update = min(settings_for(plan, smoke, x)["updates"] for x in (a, b))
            pair = [draws[seed, x].get(update) for x in (a, b)]
            if None in pair or pair[0] != pair[1]:
                problems.append(f"{seed}: draws of {a} and {b} differ at update {update}")
    return problems


def length_numbers(result):
    """v2's numbers and Billboard dev Tetrads of the last checkpoint."""
    last = result["scores"]["last"]["billboard"]["metrics"]["tetrads"]
    if last is None or not np.isfinite(last):
        raise ValueError("A verdict metric is missing or non-finite")
    return dict(numbers(result), last_tetrads=last)


# Decision ------------------------------------------------------------------------------------


def decide(rows, intervals, rule):
    """rows[seed][arm] = `length_numbers`; intervals["L4-C0"] = 95% song interval."""
    contrast = paired_contrast(rows)

    def against_c0(arm):
        gain, last = contrast(arm, "C0"), contrast(arm, "C0", "last_tetrads")
        guards = guard_table(contrast, arm, ("C0",), rule)
        checks = dict(
            E1=gain["mean"] >= rule["effect"] and all(v > 0 for v in gain["per_seed"]),
            E2=intervals[f"{arm}-C0"][0] > 0,
            E3=last["mean"] >= rule["last_effect"],
        )
        safe = all(g["holds"] for g in guards.values())
        return dict(
            passes=safe and all(checks.values()),
            guards_hold=safe,
            checks=checks,
            guards=guards,
            gain=gain,
            gain_last_checkpoint=last,
            song_interval_95=intervals[f"{arm}-C0"],
        )

    first = against_c0("L4")
    result = dict(step_1=first)
    if first["gain"]["mean"] <= -rule["harm"] or not first["guards_hold"]:
        verdict = "HARM"
    elif first["passes"]:
        gain, longer = contrast("L8", "L4"), against_c0("L8")
        reached = gain["mean"] >= rule["longer_effect"]
        result["step_2"] = dict(
            gain=gain,
            reaches_limit=reached,
            guards_hold=longer["guards_hold"],
            guards=longer["guards"],
        )
        if not reached:
            verdict = "LONGER HELPS, FLAT"
        elif longer["guards_hold"]:
            verdict = "LONGER HELPS, STILL IMPROVING"
        else:
            verdict = "LONGER HELPS, L8 UNSAFE"
    else:
        result["late_gain"] = against_c0("L8")
        verdict = "LATE GAIN" if result["late_gain"]["passes"] else "NO USEFUL GAIN"
    base, note = BASE[verdict]
    if verdict == "NO USEFUL GAIN" and first["song_interval_95"][1] >= rule["effect"]:
        note += "; the interval still reaches the margin, so do not call F converged"
    return dict(result, verdict=verdict, base_recipe=base, note=note)


# Report only ---------------------------------------------------------------------------------


def curves(folders):
    """{(seed, arm): one row per check}. `selection` is the GuitarSet/SWD dev mean in points."""
    return {
        key: [
            dict(
                update=row["update"],
                learning_rate=row["learning_rate"],
                training_loss=row["loss"],
                selection=100 * row["selection"],
                state_sha256=row["state_sha256"],
            )
            for row in read_json(folder / "history.json")
            if row["phase"] == "training"
        ]
        for key, folder in folders.items()
    }


def overfitting(rows, history, chosen, plan):
    """Per length: is the last checkpoint well below the selected one while loss still falls?"""
    result = {}
    for arm in plan["order"]:
        drop, change = [], []
        for seed in plan["seeds"]:
            drop.append(rows[seed][arm]["tetrads"] - rows[seed][arm]["last_tetrads"])
            loss = {row["update"]: row["training_loss"] for row in history[seed, arm]}
            change.append(loss[max(loss)] - loss[chosen[seed, arm]])
        drop, change = seed_summary(drop), seed_summary(change)
        raised = drop["mean"] >= plan["decision"]["overfitting_drop"] and change["mean"] < 0
        result[arm] = dict(
            raised=raised, selected_minus_last=drop, loss_change_after_selection=change
        )
    return result


def early_noise(history, plan, update):
    """The arms at an update where their weights should still be nearly identical."""
    seeds = {}
    for seed in plan["seeds"]:
        at = {
            arm: {row["update"]: row for row in history[seed, arm]}[update] for arm in plan["order"]
        }
        values = {arm: row["selection"] for arm, row in at.items()}
        seeds[str(seed)] = dict(
            selection=values,
            spread=max(values.values()) - min(values.values()),
            identical_weights=len({row["state_sha256"] for row in at.values()}) == 1,
        )
    return dict(
        update=update,
        measure="GuitarSet/SWD dev Tetrads mean (the selection score), in points",
        largest_spread=max(row["spread"] for row in seeds.values()),
        seeds=seeds,
        not_available="Billboard dev Tetrads: no checkpoint or timeline of this update is saved",
    )


def scored_matrix(root, plan, plan_path, smoke, workers):
    """(reasons for INVALID, folders, results, rows) of a study whose arms differ only in length."""
    problems, folders = validity_problems(root, plan, plan_path, smoke)
    problems = problems or length_problems(folders, plan, smoke)
    if problems:
        return problems, folders, None, None
    results = score_folders(folders, confirm_scores, workers)
    try:
        return [], folders, results, verdict_rows(results, plan, smoke, length_numbers)
    except ValueError as error:
        return [str(error)], folders, None, None


def song_intervals(results, plan, pairs):
    tetrads = billboard_songs(results, plan, "scores")
    spec = plan["decision"]["bootstrap"]
    return {f"{a}-{b}": song_bootstrap(tetrads[a], tetrads[b], spec) for a, b in pairs}


def shared_report(plan, folders, results, rows, intervals, pairs, noise):
    """Report-only fields of every length study. The shortest arm comes first in `plan["order"]`."""
    contrast, history = paired_contrast(rows), curves(folders)
    chosen = {
        key: read_json(folder / "summary.json")["selected_update"]
        for key, folder in folders.items()
    }
    base, *longer = plan["order"]
    no_chord, losing = billboard_songs(results, plan, "no_chord"), {}
    for arm in longer:
        losing.update(songs_losing_no_chord(no_chord, arm, (base,)))
    tetrads = billboard_songs(results, plan, "scores")
    return dict(
        contrasts={
            f"{a}-{b}": dict(
                selected=contrast(a, b),
                last=contrast(a, b, "last_tetrads"),
                song_interval_95=intervals[f"{a}-{b}"],
            )
            for a, b in pairs
        },
        overfitting=overfitting(rows, history, chosen, plan),
        selected_updates={f"{s}/{a}": update for (s, a), update in chosen.items()},
        early_noise=noise(history),
        influence=influence(tetrads, plan["decision"]["effect"], pairs[0], pairs),
        songs_losing_N=losing,
        curves={f"{s}/{a}": history_rows for (s, a), history_rows in history.items()},
        runs=full_report(results, folders),
    )


def evaluate_matrix(root, plan_path=PLAN_LEN, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-len-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__
    problems, folders, results, rows = scored_matrix(root, plan, plan_path, smoke, workers)
    if problems:
        return dict(header, verdict="INVALID", reasons=problems)

    rule, intervals = plan["decision"], song_intervals(results, plan, CONTRASTS)
    decision = decide(rows, intervals, rule)
    base, seed = decision["base_recipe"], rule["representative_seed"]
    selected = read_json(folders[seed, base] / "summary.json")["selected_state_sha256"]
    # The smoke has no such check: use the first one that every arm shares.
    early = settings_for(plan, smoke, "C0")["updates"] if smoke else rule["noise_check_update"]
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        decision=decision,
        representative_of_base_recipe=dict(
            arm=base,
            seed=seed,
            selected_state_sha256=selected,
            note="seed fixed before training; the frozen F + HMM teacher does not change",
        ),
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=shared_report(
            plan,
            folders,
            results,
            rows,
            intervals,
            CONTRASTS,
            lambda history: early_noise(history, plan, early),
        ),
        scope="These 110 exposed development songs only; needs an independent rescoring first.",
    )


def main(description=__doc__, plan=PLAN_LEN, evaluate=evaluate_matrix):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--plan", type=Path, default=plan)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing verdict; choose a fresh output")
    result = evaluate(args.root, args.plan, args.smoke, args.workers)
    write_json(args.output, result)
    print("scorer:", result["verdict"], "; ".join(result.get("reasons", [])[:5]))
    for note in result.get("notes", []):
        print("note:", note)


if __name__ == "__main__":
    main()
