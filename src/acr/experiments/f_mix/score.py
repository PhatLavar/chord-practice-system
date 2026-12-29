"""F-MIX-v1 section 7: songs only, songs + RWC, or songs + RWC + BPSD as F's training set?

    python -m acr.experiments.f_mix.score --root <results>/full --output <fresh json>

Run once, on this PC, after all 18 runs: it replays both checkpoints of every run on Billboard dev
(CPU, no training). A partial matrix is INVALID and no score is computed for it. Step 1 compares R,
and separately RB, with C0; step 2 compares RB with R. The last checkpoint decides everything; the
selected one only answers check P4 and is reported beside it.
"""

from functools import partial

import mir_eval
import numpy as np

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
from acr.experiments.f_aux.protocol import PLAN_MIX, load_plan, pinned
from acr.experiments.f_aux.run import rights_text, settings_for
from acr.experiments.f_aux.score import (
    SCORERS,
    WORKERS,
    score_folders,
    seed_summary,
    song_bootstrap,
    validity_problems,
)
from acr.experiments.f_rwc import score as rwc_score
from acr.experiments.f_rwc.score import KINDS, agreement_problems, equal_counts, equal_summary
from acr.vocabulary import QUALITIES

# (a, b): b is moved to a's count of sevenths.
CONTRASTS = (("R", "C0"), ("RB", "C0"), ("RB", "R"))
NOTHING, RWC, BOTH = "NOTHING ADOPTED", "SONGS + RWC", "SONGS + RWC + BPSD"
ARM = {RWC: "R", BOTH: "RB"}
LAST = "; the frozen F + HMM teacher does not change, and no further training run follows"
ACTIONS = {
    NOTHING: "official training set: songs only (L8); RWC and BPSD are closed for it" + LAST,
    RWC: "official training set: songs + RWC, as in arm R; BPSD is closed for F" + LAST,
    BOTH: "official training set: songs + RWC + BPSD, as in arm RB" + LAST,
}
DIMINISHED = ("dim", "dim7", "hdim7")


# Decision ------------------------------------------------------------------------------------


def limits_against(contrast, rule, arm, base):
    """The ten limits of `arm` against `base`, with the luck rates of that comparison."""
    return limit_table(contrast, dict(rule, luck_percent=rule["luck_percent"][base]), arm, base)


def broken(limits):
    return [key for key, row in limits.items() if not row["holds"]]


def luck(limits, base, rule):
    """Which limits failed, how often luck alone does that, and how often any of the ten."""
    parts = [
        f"{key} beyond its limit against {base}, by luck in {limits[key]['luck_percent']:g}%"
        for key in broken(limits)
    ]
    any_limit = rule["luck_of_any_limit_percent"][base]
    return "; ".join(parts) + f" of cases (any of the ten: {any_limit:g}%)"


def failed(checks):
    return [name for name, holds in checks.items() if not holds]


def against_base(contrast, equal, rule, arm):
    """Step 1, B1 to B4: one recipe against songs only."""
    row, limits = equal[f"{arm}-C0"], limits_against(contrast, rule, arm, "C0")
    checks = dict(
        B1=row["sevenths"]["mean"] >= rule["base"]["effect"],
        B2=row["song_interval_95"][0] > 0,
        B3=contrast(arm, "C0")["mean"] >= rule["base"]["overall_minimum"],
        B4=not broken(limits),
    )
    return dict(checks=checks, limits=limits)


def why_not_bpsd(checks, second, limits, gain, overall, interval, rule):
    """The reason in SONGS + RWC, first match."""
    effect = rule["added"]["effect"]
    if min(gain, overall) <= -rule["hurts"]:
        return f"BPSD hurts: RB - R {gain:+.2f} at equal count, {overall:+.2f} overall"
    if not checks["P1"]:
        reach = "still reaches" if interval[1] >= effect else "does not reach"
        return f"no useful gain: {gain:+.2f}; the song interval {reach} +{effect:g}"
    names = [name for name in ("P2", "P3", "P4") if not checks[name]]
    names += ["P6 (" + name + ")" for name in failed(second["checks"]) if name != "B4"]
    if names:
        return "checks disagree: failed " + ", ".join(names)
    parts = [(limits, "R"), (second["limits"], "C0")]
    return "limit: " + "; ".join(luck(t, base, rule) for t, base in parts if broken(t))


def decide(rows, equal, equal_selected, few, rule):
    """The verdict table of section 7, first match.

    rows[seed][arm]: raw numbers at the last checkpoint. equal, equal_selected: `equal_summary` at
    the last and the selected checkpoint. few: `without_top_songs` of RB - R.
    """
    contrast, added = paired_contrast(rows), rule["added"]
    steps = {arm: against_base(contrast, equal, rule, arm) for arm in ("R", "RB")}
    limits = limits_against(contrast, rule, "RB", "R")
    gain, interval = equal["RB-R"]["sevenths"]["mean"], equal["RB-R"]["song_interval_95"]
    overall = contrast("RB", "R")["mean"]
    checks = dict(
        P1=gain >= added["effect"],
        P2=interval[0] > 0,
        P3=overall >= added["overall_minimum"],
        P4=equal_selected["RB-R"]["sevenths"]["mean"] >= added["selected_minimum"],
        P5=not broken(limits),
        P6=all(steps["RB"]["checks"].values()),
    )
    notes, reason = [], ""
    if missed := failed(steps["R"]["checks"]):
        verdict, reason = NOTHING, "R failed " + ", ".join(missed)
        if "B4" in missed:
            reason += ": " + luck(steps["R"]["limits"], "C0", rule)
        notes.append("This study and F-RWC-v1 disagree about RWC; both verdicts stay on record")
        if checks["P6"]:
            notes.append("RB passes B1 to B4, but it cannot rescue a verdict without R")
    elif all(checks.values()):
        verdict = BOTH
        notes.append(f"A small gain: {overall:+.2f} points of overall Tetrads over songs + RWC")
    else:
        verdict = RWC
        reason = why_not_bpsd(checks, steps["RB"], limits, gain, overall, interval, rule)
    if checks["P1"] and few["change"]["mean"] < added["effect"]:
        notes.append("Few songs")
    tables = (("R", "C0", steps["R"]["limits"]), ("RB", "C0", steps["RB"]["limits"]))
    wording = [
        f"{arm} speaks up less than {base}; do not call it harmful for that"
        for arm, base, table in (*tables, ("RB", "R", limits))
        if set(broken(table)) & SEVENTH_LIMITS
        and contrast(arm, base, "predicted_sevenths")["mean"] < 0
    ]
    return dict(
        verdict=verdict,
        action=ACTIONS[verdict],
        reason=reason,
        wording=wording,
        notes=notes,
        step_1=steps,
        step_2=dict(checks=checks, limits=limits),
        sevenths_at_equal_count={name: row["sevenths"] for name, row in equal.items()},
        song_interval_95={name: row["song_interval_95"] for name, row in equal.items()},
        sevenths_at_equal_count_selected=equal_selected["RB-R"]["sevenths"],
        overall_tetrads={f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS},
        predicted_sevenths={f"{a}-{b}": contrast(a, b, "predicted_sevenths") for a, b in CONTRASTS},
        without_the_top_songs=few,
    )


# Report --------------------------------------------------------------------------------------


def dominant_summary(found, contrasts, bootstrap):
    """`7` alone after a constant on `7` alone has made both arms say as much of it (M3)."""
    seeds = sorted(seed for seed, kind in found if kind == "last")
    parts, table = [found[seed, "last"]["dominant"] for seed in seeds], {}

    def score(songs):
        correct, eligible = np.sum(list(songs.values()), axis=0)
        return 100 * float(correct / eligible)

    for a, b in contrasts:
        name = f"{a}-{b}"
        first, second = ([p["raw"][a] for p in parts], [p["pairs"][name]["songs"] for p in parts])
        table[name] = dict(
            recall_of_7=seed_summary([score(x) - score(y) for x, y in zip(first, second)]),
            song_interval_95=song_bootstrap(first, second, bootstrap),
            moved_arm=b,
            per_seed={
                str(seed): {k: p["pairs"][name][k] for k in ("constant", "target_time", "gap")}
                for seed, p in zip(seeds, parts)
            },
        )
    return table


def by_type(results, plan, field, names):
    """{checkpoint: {type: mean of every arm and every contrast}} of one Billboard dev table."""

    def values(arm, kind, name):
        tables = (results[s, arm]["scores"][kind]["billboard"][field] for s in plan["seeds"])
        return [table[name] for table in tables]

    def entry(kind, name):
        arms = {arm: values(arm, kind, name) for arm in plan["order"]}
        if any(v is None for part in arms.values() for v in part):  # not in the references
            return None
        change = {f"{a}-{b}": seed_summary(np.subtract(arms[a], arms[b])) for a, b in CONTRASTS}
        return dict({arm: float(np.mean(part)) for arm, part in arms.items()}, **change)

    return {kind: {name: entry(kind, name) for name in names} for kind in KINDS}


def earlier(plan):
    """F-RWC-v1's committed numbers, to stand beside this study's."""
    old = read_json(pinned(plan["earlier_results"]))
    equal = old["report_only"]["equal_count"]["last"]
    return dict(
        protocol=old["protocol"],
        verdict=old["verdict"],
        sevenths_at_equal_count={
            name: dict(row["sevenths"], song_interval_95=row["song_interval_95"])
            for name, row in equal.items()
        },
        overall_tetrads=old["decision"]["overall_tetrads"],
    )


def report(plan, results, folders, rows, found, equal):
    """F-RWC-v1's report with this study's contrasts, and what section 7 adds to it."""
    diminished = by_type(results, plan, "predicted_share", DIMINISHED)
    return dict(
        rwc_score.report(plan, results, folders, rows, found, equal, CONTRASTS),
        dominant_at_its_own_equal_count=dominant_summary(
            found, CONTRASTS, plan["decision"]["bootstrap"]
        ),
        recall_per_type=by_type(results, plan, "recall", ("N", *QUALITIES)),
        time_called_diminished_percent=diminished,
        earlier_study=earlier(plan),
    )


def evaluate_matrix(root, plan_path=PLAN_MIX, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-mix-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons, action="no decision; fix the cause")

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
        found = count(smoke=smoke, workers=workers, dominant=True)
    except ValueError as error:  # `Invalid` is one of them
        return invalid([str(error)])
    if problems := agreement_problems(rows, found):
        return invalid(problems)
    rwc_score.add_minor_chord(rows, found)
    equal = {kind: equal_summary(found, kind, CONTRASTS, rule["bootstrap"]) for kind in KINDS}
    few = rwc_score.without_top_songs(found, ("RB", "R"), rule["few_songs"])
    decision = decide(rows, equal["last"], equal["selected"], few, rule)
    adopted = None if smoke else decision["verdict"]
    arm = ARM.get(adopted)
    model = next_model(plan, folders, arm is not None, arm, True)
    if arm:
        model["rights"] = rights_text(plan, arm).strip()
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        notes=decision["notes"],
        decision=decision,
        next_model=model,
        rights=plan["rights"]["text"],
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=report(plan, results, folders, rows, found, equal),
        scope="These 110 exposed development songs only, for the seventh time; needs an "
        "independent rescoring first.",
    )


if __name__ == "__main__":
    length.main(__doc__, PLAN_MIX, evaluate_matrix)
