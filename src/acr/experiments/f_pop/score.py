"""F-POP-v1 sections 8 and 9: does a first phase on POP909-CL earn a place in F's recipe?

    python -m acr.experiments.f_pop.score --root <results>/full --output <fresh json>

Run once, on this PC, after all 18 runs: it replays both checkpoints of every run on Billboard dev
(CPU, no training). The last checkpoint decides; the selected one only answers Q5. P - S is the
primary contrast, P - R asks whether the recipe should change, S - R is reported. If the GPU cap is
used up before all six seeds are complete, the outcome is NOT ADOPTED, "not finished". Any other
partial matrix is INVALID: a crash is not an outcome.
"""

from functools import partial

import mir_eval

from acr.common.hashing import lf_sha256
from acr.common.io import read_json
from acr.experiments.f_aam.score import (
    SEVENTH_LIMITS,
    input_problems,
    limit_table,
    next_model,
    numbers,
)
from acr.experiments.f_aux import length
from acr.experiments.f_aux.confirm import confirm_scores, paired_contrast, verdict_rows
from acr.experiments.f_aux.protocol import PLAN_POP, load_plan, pinned
from acr.experiments.f_aux.run import rights_text, settings_for, spent_seconds
from acr.experiments.f_aux.score import (
    SCORERS,
    WORKERS,
    missing_runs,
    score_folders,
    validity_problems,
)
from acr.experiments.f_pop import rare
from acr.experiments.f_rwc import score as rwc_score
from acr.experiments.f_rwc.score import KINDS, agreement_problems, equal_counts, equal_summary

# (a, b): b is moved to a's count of sevenths.
CONTRASTS = (("P", "S"), ("P", "R"), ("S", "R"))
ADOPT, NOT = "ADOPT POP909-CL", "NOT ADOPTED"
LAST = "; the frozen F + HMM teacher does not change, and no further data run follows for F"
ACTIONS = {
    ADOPT: "recipe: songs + RWC-Pop with POP909-CL first; the teacher steps go on with P" + LAST,
    NOT: "recipe: songs + RWC-Pop, as in F-MIX-v1's arm R; the teacher steps go on with R. This "
    "means that no clear gain was shown, not that POP909-CL is useless" + LAST,
}


# Decision ------------------------------------------------------------------------------------


def why_not(checks, limits, gain, over_recipe, rule):
    """The reason named for NOT ADOPTED, first match of section 9."""
    failed = [name for name, holds in checks.items() if not holds]
    if gain <= -rule["hurts"]:
        return f"POP909-CL hurts: P - S {gain:+.2f}"
    if not (checks["Q1"] and checks["Q2"]):
        names = ", ".join(name for name in ("Q1", "Q2") if name in failed)
        return f"no clear gain: failed {names}; P - S {gain:+.2f}"
    if not checks["Q3"]:
        return f"only longer training or no gain over R: failed Q3; P - R {over_recipe:+.2f}"
    if names := [name for name in ("Q4", "Q5") if name in failed]:
        return "checks disagree: failed " + ", ".join(names)
    if not checks["Q6"]:
        parts = [
            f"{key} beyond its limit against R, by luck in {row['luck_percent']:g}% of cases"
            for key, row in limits.items()
            if not row["holds"]
        ]
        text = f" (any of the ten: {rule['luck_of_any_limit_percent']:g}%; F-MIX-v1's figures, "
        return "limit: failed Q6: " + "; ".join(parts) + text + "not measured for P)"
    return ""


def decide(rows, equal, equal_selected, rule):
    """Q1 to Q6. rows[seed][arm]: raw numbers at the last checkpoint. equal, equal_selected:
    `equal_summary` at the last and the selected checkpoint."""
    contrast = paired_contrast(rows)
    gain, interval = equal["P-S"]["sevenths"]["mean"], equal["P-S"]["song_interval_95"]
    over_recipe = equal["P-R"]["sevenths"]["mean"]
    overall = {f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS}
    limits = limit_table(contrast, rule, "P", "R")
    checks = dict(
        Q1=gain >= rule["effect"],
        Q2=interval[0] > 0,
        Q3=over_recipe >= rule["effect_over_recipe"],
        Q4=all(overall[n]["mean"] >= rule["overall_minimum"] for n in ("P-S", "P-R")),
        Q5=equal_selected["P-S"]["sevenths"]["mean"] >= rule["selected_minimum"],
        Q6=all(row["holds"] for row in limits.values()),
    )
    notes, longer = [], equal["S-R"]
    if longer["sevenths"]["mean"] >= rule["effect"] and longer["song_interval_95"][0] > 0:
        notes.append("S beats R: longer training alone helps; reported and not followed up")
    said = contrast("P", "R", "predicted_sevenths")
    broken = {key for key, row in limits.items() if not row["holds"]}
    if broken & SEVENTH_LIMITS and said["mean"] < 0:
        notes.append("P speaks up less than R; do not call it harmful for that")
    verdict = ADOPT if all(checks.values()) else NOT
    return dict(
        verdict=verdict,
        action=ACTIONS[verdict],
        reason=why_not(checks, limits, gain, over_recipe, rule),
        notes=notes,
        checks=checks,
        limits=limits,
        sevenths_at_equal_count={name: row["sevenths"] for name, row in equal.items()},
        song_interval_95={name: row["song_interval_95"] for name, row in equal.items()},
        sevenths_at_equal_count_selected=equal_selected["P-S"]["sevenths"],
        overall_tetrads=overall,
        predicted_sevenths={f"{a}-{b}": contrast(a, b, "predicted_sevenths") for a, b in CONTRASTS},
    )


def not_finished(root, plan, header):
    """Section 9: six seeds are not complete and the GPU cap is used up. None otherwise."""
    missing, spent = missing_runs(root, plan), spent_seconds(root)
    if not missing or spent < plan["caps"]["total_seconds"]:
        return None
    reason = f"not finished: {len(missing)} runs missing after {spent / 3600:.2f} GPU-hours"
    return dict(
        header,
        verdict=NOT,
        reason=reason,
        reasons=[reason],
        missing_runs=missing,
        action=ACTIONS[NOT],
        next_model=dict(plan["decision"]["if_not_adopted"]),
        rights=plan["rights"]["text"],
        scope="No score was computed.",
    )


# Report --------------------------------------------------------------------------------------


def earlier(plan):
    """F-MIX-v1's committed numbers for R, to stand beside this study's."""
    old = read_json(pinned(plan["earlier_results"]))
    return dict(
        protocol=old["protocol"],
        verdict=old["verdict"],
        verdict_numbers_R={seed: row["R"] for seed, row in old["verdict_numbers"].items()},
    )


def report(plan, results, folders, rows, found, equal, workers):
    runs = score_folders(folders, rare.run_seconds, workers)
    losses = {
        f"{seed}/{arm}": [
            {k: row[k] for k in ("update", "loss", "extra_loss")}
            for row in read_json(folder / "history.json")
            if row["phase"] == "pretraining"
        ]
        for (seed, arm), folder in folders.items()
        if arm != "R"
    }
    return dict(
        rwc_score.report(plan, results, folders, rows, found, equal, CONTRASTS),
        rare_types=rare.report(plan, runs),
        first_phase_training_loss=losses,
        earlier_study=earlier(plan),
    )


def evaluate_matrix(root, plan_path=PLAN_POP, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-pop-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons, action="no decision; fix the cause")

    if not smoke and (outcome := not_finished(root, plan, header)):
        return outcome
    problems, folders = validity_problems(root, plan, plan_path, smoke)
    for (seed, arm), folder in folders.items():
        if read_json(folder / "run.json")["identity"]["effective"] != settings_for(plan, smoke):
            problems.append(f"{seed}/{arm}: trained with other settings")
    problems += rwc_score.rights_problems(plan, folders)
    if folders and not smoke:
        problems += input_problems(root, folders, plan)
    if problems:
        return invalid(problems)
    rule = plan["decision"]
    results = score_folders(folders, confirm_scores, workers)
    try:
        rows = verdict_rows(results, plan, smoke, numbers)
        count = partial(equal_counts, plan, folders, rule["equal_count"], CONTRASTS)
        found = count(smoke=smoke, workers=workers)
    except ValueError as error:  # `Invalid` is one of them
        return invalid([str(error)])
    if problems := agreement_problems(rows, found):
        return invalid(problems)
    rwc_score.add_minor_chord(rows, found)
    equal = {kind: equal_summary(found, kind, CONTRASTS, rule["bootstrap"]) for kind in KINDS}
    decision = decide(rows, equal["last"], equal["selected"], rule)
    adopted = decision["verdict"] == ADOPT and not smoke
    model = next_model(plan, folders, adopted, "P", True)
    model["rights"] = rights_text(plan, "P" if adopted else "R").strip()
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        reason=decision["reason"],
        notes=decision["notes"],
        decision=decision,
        next_model=model,
        rights=plan["rights"]["text"],
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=report(plan, results, folders, rows, found, equal, workers),
        scope="These 110 exposed development songs only, for the eighth time; needs an "
        "independent rescoring first.",
    )


if __name__ == "__main__":
    length.main(__doc__, PLAN_POP, evaluate_matrix)
