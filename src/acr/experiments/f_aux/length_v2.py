"""F-LEN-v2: does F gain from 16,000 instead of 8,000 updates, and what would early stopping cost?

    python -m acr.experiments.f_aux.length_v2 --root runs/f-len-v2/full --output <fresh json>

Run once, after all 12 runs. A partial matrix is INVALID and no score is computed for it. Section 4
of the note decides the base recipe. Section 5 is a report: it never changes that decision, and a
stop record that `history.json` does not reproduce voids only that report.
"""

from functools import partial

import mir_eval

from acr.common.hashing import lf_sha256
from acr.common.io import read_json
from acr.experiments.f_aux import length
from acr.experiments.f_aux.confirm import (
    GUARDS,
    confirm_scores,
    guard_table,
    numbers,
    paired_contrast,
)
from acr.experiments.f_aux.protocol import PLAN_LEN_V2, load_plan
from acr.experiments.f_aux.run import early_stop, settings_for
from acr.experiments.f_aux.score import SCORERS, WORKERS, score_folders, seed_summary

CONTRASTS = (("L16", "L8"),)
# Verdict: (base recipe for later data comparisons, what may be said about it)
BASE = {
    "LONGER IS WORSE": ("L8", "16,000 updates score lower than 8,000"),
    "LONGER HELPS": ("L16", "not shown to have converged"),
    "NOT ADOPTED: GUARD": ("L8", "16,000 updates gain enough but fail a guard"),
    "NO USEFUL GAIN": ("L8", "16,000 updates do not show a useful gain"),
}


# Length, section 4 ---------------------------------------------------------------------------


def failed_guards(guards, rule):
    """The metrics beyond their limit, each with its false-alarm rate in percent."""
    failed = {}
    for name, parts in GUARDS.items():
        for key, sign, limit in parts:
            mean = guards[name]["change"][f"{key} L16-L8"]["mean"]
            if sign * mean > rule[limit]:
                alarm = rule["guard_false_alarm_percent"].get(key, 0)
                failed[key] = dict(change=mean, limit=sign * rule[limit], false_alarm=alarm)
    return failed


def decide(rows, interval, rule):
    """rows[seed][arm] = `length.length_numbers`; interval = 95% song interval of L16 - L8."""
    contrast = paired_contrast(rows)
    gain, last = contrast("L16", "L8"), contrast("L16", "L8", "last_tetrads")
    guards = guard_table(contrast, "L16", ("L8",), rule, base="L8")
    failed = failed_guards(guards, rule)
    checks = dict(
        E1=gain["mean"] >= rule["effect"],
        E2=interval[0] > 0,
        E3=last["mean"] >= rule["last_effect"],
    )
    if gain["mean"] <= -rule["worse"]:
        verdict = "LONGER IS WORSE"
    elif not all(checks.values()):
        verdict = "NO USEFUL GAIN"
    elif failed:
        verdict = "NOT ADOPTED: GUARD"
    else:
        verdict = "LONGER HELPS"
    base, note = BASE[verdict]
    if verdict == "NOT ADOPTED: GUARD":
        alarms = (f"{k} (false alarm about {v['false_alarm']}%)" for k, v in failed.items())
        note += ": " + ", ".join(alarms)
        if set(failed) <= set(rule["guard_false_alarm_percent"]):
            note += "; do not call L16 harmful"
    if verdict == "NO USEFUL GAIN" and interval[1] >= rule["effect"]:
        note += "; the interval still reaches the margin, so do not call F converged"
    return dict(
        verdict=verdict,
        base_recipe=base,
        note=note,
        checks=checks,
        failed_guards=failed,
        guards=guards,
        gain=gain,
        gain_last_checkpoint=last,
        song_interval_95=interval,
    )


# Early stopping, section 5: report only ------------------------------------------------------


def replay(folder, patience):
    """The stop record of one run and what is wrong with it, if anything."""
    history, summary = read_json(folder / "history.json"), read_json(folder / "summary.json")
    stop = early_stop(history, patience)
    states = {row["update"]: row["state_sha256"] for row in history}
    expected = dict(stop, returned_state_sha256=states[stop["returned_update"]])
    problems = []
    if summary.get("early_stopping") != expected:
        problems.append("stop record differs from its history")
    differs = expected["returned_state_sha256"] != summary["selected_state_sha256"]
    if (folder / "stopped").is_dir() != differs:
        problems.append("stopped timelines are missing or unexpected")
    return dict(expected, same_as_selected=not differs), problems


def stopped_numbers(result, stopped):
    """`numbers` at the stopped checkpoint. N at the last checkpoint has no meaning here."""
    values = numbers(
        dict(
            scores=dict(selected=stopped["scores"]["stopped"], last=result["scores"]["last"]),
            no_chord=dict(selected=stopped["no_chord"]["stopped"]),
        )
    )
    del values["N_last"]
    return values


def early_stopping(rows, stopped, records, plan, smoke):
    """Saving, loss and guards per arm. stopped/records[(seed, arm)] = numbers, stop record."""
    limits, rule, arms = plan["early_stopping"], plan["decision"], {}
    checkpoint_guards = tuple(name for name in GUARDS if name != "G5b")
    for arm in plan["order"]:
        updates = settings_for(plan, smoke, arm)["updates"]
        used = [records[seed, arm]["stop_update"] for seed in plan["seeds"]]
        pairs = {s: dict(stopped=stopped[s, arm], selected=rows[s][arm]) for s in plan["seeds"]}
        contrast = paired_contrast(pairs)
        loss = contrast("selected", "stopped")
        guards = guard_table(
            contrast, "stopped", ("selected",), rule, base="selected", names=checkpoint_guards
        )
        # One division of whole updates, so that exactly 10% is not rounded below the limit.
        saved = (updates * len(used) - sum(used)) / (updates * len(used))
        arms[arm] = dict(
            costs_points=loss["mean"] > limits["mean_loss_limit"]
            or max(loss["per_seed"]) > limits["seed_loss_limit"]
            or not all(g["holds"] for g in guards.values()),
            saves_little=saved < limits["minimum_saving"],
            updates=updates,
            updates_used=used,
            mean_share_saved=saved,
            loss=loss,
            hidden_cost=seed_summary(
                [rows[s][arm]["last_tetrads"] - stopped[s, arm]["tetrads"] for s in plan["seeds"]]
            ),
            guards=guards,
        )
    if any(a["costs_points"] for a in arms.values()):
        outcome = "COSTS POINTS"
    elif any(a["saves_little"] for a in arms.values()):
        outcome = "SAFE, SAVES LITTLE"
    else:
        outcome = "USABLE"
    return dict(
        outcome=outcome,
        arms=arms,
        scope="Single long trainings with the base length as maximum; never data comparisons.",
    )


def stopping_report(results, folders, rows, plan, smoke, workers):
    """Section 5 from the saved runs, or VOID with its reasons."""
    records, problems = {}, []
    for (seed, arm), folder in folders.items():
        patience = settings_for(plan, smoke, arm)["stop_patience"]
        records[seed, arm], found = replay(folder, patience)
        problems += [f"{seed}/{arm}: {p}" for p in found]
    if problems:
        return dict(outcome="VOID", reasons=problems)
    # The same checkpoint has the same numbers, so its loss is exactly 0.
    stopped = {(s, a): rows[s][a] for s, a in folders}
    extra = {k: folder for k, folder in folders.items() if not records[k]["same_as_selected"]}
    if extra:
        try:
            scored = score_folders(extra, partial(confirm_scores, kinds=("stopped",)), workers)
            stopped.update({k: stopped_numbers(results[k], s) for k, s in scored.items()})
        except ValueError as error:
            return dict(outcome="VOID", reasons=[str(error)])
    report = early_stopping(rows, stopped, records, plan, smoke)
    if smoke:
        report["outcome"] = "SMOKE_ONLY"
    return dict(
        report,
        runs={f"{s}/{a}": record for (s, a), record in records.items()},
        stopped_numbers={f"{s}/{a}": stopped[s, a] for s, a in extra},
    )


# Report --------------------------------------------------------------------------------------


def representative(plan, folders, base):
    """The model that stands for the base recipe: L16's fixed seed, or F-LEN-v1's L8 as before."""
    rule = plan["decision"]
    chosen = dict(rule["if_not_adopted"])
    if base == "L16":
        seed = rule["representative_seed"]
        state = read_json(folders[seed, base] / "summary.json")["selected_state_sha256"]
        chosen = dict(protocol=plan["protocol"], arm=base, seed=seed, selected_state_sha256=state)
    return dict(
        chosen, note="seed fixed before training; the frozen F + HMM teacher does not change"
    )


def evaluate_matrix(root, plan_path=PLAN_LEN_V2, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-len-v2":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__
    problems, folders, results, rows = length.scored_matrix(root, plan, plan_path, smoke, workers)
    if problems:
        note = "no verdict; the L8 recipe of F-LEN-v1 stays"
        return dict(header, verdict="INVALID", reasons=problems, note=note)

    rule, intervals = plan["decision"], length.song_intervals(results, plan, CONTRASTS)
    decision = decide(rows, intervals["L16-L8"], rule)
    noise = rule["noise_check_updates"]
    if smoke:  # its only check that both arms reach at the full learning rate
        noise = [settings_for(plan, smoke, "L8")["updates"] // 2]
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        decision=decision,
        representative_of_base_recipe=representative(plan, folders, decision["base_recipe"]),
        verdict_numbers={str(s): r for s, r in rows.items()},
        early_stopping=stopping_report(results, folders, rows, plan, smoke, workers),
        report_only=length.shared_report(
            plan,
            folders,
            results,
            rows,
            intervals,
            CONTRASTS,
            lambda history: [length.early_noise(history, plan, update) for update in noise],
        ),
        scope="These 110 exposed development songs only; needs an independent rescoring first.",
    )


if __name__ == "__main__":
    length.main(__doc__, PLAN_LEN_V2, evaluate_matrix)
