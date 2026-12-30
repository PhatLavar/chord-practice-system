"""F-RWC-v1 section 5: do RWC-Pop windows help F to hear sevenths, and may they be adopted?

    python -m acr.experiments.f_rwc.score --root <results>/full --output <fresh json>

Run once, on this PC, after all 18 runs: it replays both checkpoints of every run on Billboard dev
(CPU, no training). A partial matrix is INVALID and no score is computed for it. The last checkpoint
decides everything; the selected one only answers check E5 and is reported beside it.
"""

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
from acr.experiments.f_aux.confirm import (
    billboard_songs,
    confirm_scores,
    full_report,
    paired_contrast,
    verdict_rows,
)
from acr.experiments.f_aux.protocol import PLAN_RWC, load_plan
from acr.experiments.f_aux.run import rights_text, settings_for
from acr.experiments.f_aux.score import (
    SCORERS,
    WORKERS,
    score_folders,
    seed_summary,
    song_bootstrap,
    validity_problems,
)
from acr.experiments.f_rwc.equal_count import seed_scores

# (a, b): b is moved to a's count of sevenths.
CONTRASTS = (("R", "C1"), ("R", "C0"), ("C1", "C0"))
KINDS = ("last", "selected")
AGREEMENT = 1e-6  # points; two ways to add up the same seconds
HELPS = "RWC HELPS"
CLOSE = "close: RWC is closed for F and L8 on songs stays the base recipe"
ACTIONS = {
    "RWC HURTS": CLOSE,
    HELPS: "arm R is a candidate only, non-commercial; the frozen F + HMM teacher does not change",
    "NOT ADOPTED: LIMIT": CLOSE,
    "NOT ADOPTED: CHECKS DISAGREE": CLOSE,
    "NO USEFUL GAIN": CLOSE,
}


# Equal count over all seeds ------------------------------------------------------------------


def equal_counts(
    plan, folders, rule, contrasts=CONTRASTS, kinds=KINDS, smoke=False, workers=1, dominant=False
):
    """{(seed, checkpoint): `seed_scores`}. Curve and `dominant`: at the last checkpoint only."""
    seeds = sorted({seed for seed, _ in folders})
    tasks = {
        (seed, kind): dict(
            plan=plan,
            folders={arm: str(path) for (s, arm), path in folders.items() if s == seed},
            kind=kind,
            pairs=contrasts,
            rule=rule,
            curve=rule["curve_points"] if kind == "last" else (),
            smoke=smoke,
            dominant=dominant and kind == "last",
        )
        for kind in kinds
        for seed in seeds
    }
    return score_folders(tasks, seed_scores, workers)


def equal_summary(found, kind, contrasts, bootstrap):
    """{a-b: sevenths score and overall Tetrads at a's count, song interval, constants}."""
    seeds, table = sorted(s for s, k in found if k == kind), {}
    for a, b in contrasts:
        name = f"{a}-{b}"
        rows = {seed: found[seed, kind] for seed in seeds}

        def change(key):
            return seed_summary(
                [
                    row["raw"][a]["scores"][key] - row["pairs"][name]["scores"][key]
                    for row in rows.values()
                ]
            )

        songs = (
            [row["raw"][a]["songs"] for row in rows.values()],
            [row["pairs"][name]["songs"] for row in rows.values()],
        )
        keys = ("constant", "target_seventh_time", "seventh_time")
        table[name] = dict(
            sevenths=change("sevenths"),
            tetrads=change("tetrads"),
            minor_chord=change("minor_chord"),
            song_interval_95=song_bootstrap(*songs, bootstrap),
            moved_arm=b,
            per_seed={str(s): {k: row["pairs"][name][k] for k in keys} for s, row in rows.items()},
        )
    return table


def without_top_songs(found, contrast, count):
    """The mean gain at equal count without the `count` songs that hold most seventh time."""
    a, b = contrast
    rows = [value for (_, kind), value in found.items() if kind == "last"]
    first = rows[0]["raw"][a]["songs"]
    count = min(count, len(first) - 1)  # the smoke has only four songs
    top = sorted(first, key=lambda song: (-first[song][1], song))[:count]

    def score(songs):
        left = np.sum([v for song, v in songs.items() if song not in top], axis=0)
        return 100 * float(left[0] / left[1])

    gains = [
        score(row["raw"][a]["songs"]) - score(row["pairs"][f"{a}-{b}"]["songs"]) for row in rows
    ]
    return dict(songs=top, change=seed_summary(gains))


def agreement_problems(rows, found):
    """The replay's own seconds and the usual scorer must give the same raw numbers."""
    problems = []
    for (seed, kind), value in found.items():
        for arm, part in value["raw"].items():
            if kind == "last":
                pairs = (("sevenths", "sevenths_time"), ("tetrads", "tetrads"))
            else:
                pairs = (("tetrads", "selected_tetrads"),)
            for own, usual in pairs:
                if not abs(part["scores"][own] - rows[seed][arm][usual]) <= AGREEMENT:
                    problems.append(f"{seed}/{arm} {kind}: two scorers disagree on {own}")
    return problems


def add_minor_chord(rows, found):
    for seed, arms in rows.items():
        for arm, row in arms.items():
            row["minor_chord"] = found[seed, "last"]["raw"][arm]["scores"]["minor_chord"]


# Decision ------------------------------------------------------------------------------------


def decide(rows, equal, equal_selected, few, rule):
    """The verdict table of section 5, in its order.

    rows[seed][arm]: raw numbers at the last checkpoint. equal, equal_selected: `equal_summary` at
    the last and the selected checkpoint. few: `without_top_songs` of R - C1.
    """
    contrast, notes = paired_contrast(rows), []
    raw = {f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS}
    first = equal["R-C1"]
    gain, interval = first["sevenths"]["mean"], first["song_interval_95"]
    overall = {name: raw[name]["mean"] for name in ("R-C1", "R-C0")}
    checks = dict(
        E1=gain >= rule["effect"],
        E2=interval[0] > 0,
        E3=equal["R-C0"]["sevenths"]["mean"] >= rule["effect_over_base"],
        E4=all(value >= rule["overall_minimum"] for value in overall.values()),
        E5=equal_selected["R-C1"]["sevenths"]["mean"] >= rule["selected_minimum"],
    )
    limits = limit_table(contrast, rule, "R")
    broken = [key for key, row in limits.items() if not row["holds"]]
    said = contrast("R", "C0", "predicted_sevenths")
    quieter = said["mean"] < 0 and bool(set(broken) & SEVENTH_LIMITS)
    hurts, reason = rule["hurts"], ""
    if overall["R-C1"] <= -hurts["tetrads"] or gain <= -hurts["sevenths_at_equal_count"]:
        verdict = "RWC HURTS"
        reason = f"R - C1: overall {overall['R-C1']:+.2f}, sevenths at equal count {gain:+.2f}"
    elif all(checks.values()) and not broken:
        verdict = HELPS
    elif all(checks.values()):
        verdict = "NOT ADOPTED: LIMIT"
        reason = "; ".join(
            f"{key} beyond its limit; by luck in {limits[key]['luck_percent']:g}% of cases"
            for key in broken
        )
    elif checks["E1"]:
        verdict = "NOT ADOPTED: CHECKS DISAGREE"
        reason = "failed: " + ", ".join(name for name, holds in checks.items() if not holds)
    else:
        verdict = "NO USEFUL GAIN"
        reach = "still reaches" if interval[1] >= rule["effect"] else "does not reach"
        reason = f"the song interval {reach} +{rule['effect']:g}"
    marks = rule["notes"]
    if contrast("R", "C1", "sevenths_time")["mean"] >= marks["raw_sevenths"] and not checks["E1"]:
        notes.append("More sevenths, not better ones")
    if equal["C1-C0"]["sevenths"]["mean"] >= marks["extra_training"]:
        notes.append("Extra training, not RWC")
    if all(value >= marks["overall"] for value in overall.values()):
        notes.append("Overall gain too")
    if checks["E1"] and few["change"]["mean"] < rule["effect"]:
        notes.append("Few songs")
    return dict(
        verdict=verdict,
        action=ACTIONS[verdict],
        reason=reason,
        wording="R speaks up less than C0; do not call RWC harmful for that" if quieter else None,
        notes=notes,
        checks=checks,
        limits=limits,
        limits_beyond=broken,
        sevenths_at_equal_count={name: row["sevenths"] for name, row in equal.items()},
        sevenths_at_equal_count_selected=equal_selected["R-C1"]["sevenths"],
        overall_tetrads=raw,
        predicted_sevenths_R_minus_C0=said,
        song_interval_95=interval,
        without_the_top_songs=few,
    )


# Report --------------------------------------------------------------------------------------


def report(plan, results, folders, rows, found, equal, contrasts=CONTRASTS):
    """Report only: equal counts, curves, confusions, raw contrasts, training loss, every run."""
    contrast, bootstrap = paired_contrast(rows), plan["decision"]["bootstrap"]
    keys = [k for k in next(iter(rows.values()))["R"] if k not in ("tetrads", "selected_tetrads")]
    raw = {}
    songs = {kind: billboard_songs(results, plan, "scores", kind) for kind in KINDS}
    for a, b in contrasts:
        raw[f"{a}-{b}"] = dict(
            last=contrast(a, b),
            selected=contrast(a, b, "selected_tetrads"),
            song_interval_95={
                kind: song_bootstrap(part[a], part[b], bootstrap) for kind, part in songs.items()
            },
            other_numbers_last={key: contrast(a, b, key) for key in keys},
        )
    points = [str(point) for point in plan["decision"]["equal_count"]["curve_points"]]
    curve = {
        arm: {
            point: {
                key: seed_summary([found[s, "last"]["curve"][arm][point][key] for s in rows])
                for key in ("sevenths", "tetrads", "constant", "seventh_time")
            }
            for point in points
        }
        for arm in plan["order"]
    }
    history = length.curves(folders)
    return dict(
        equal_count=equal,
        same_seventh_time_curve=curve,
        same_root_confusions={
            kind: {
                f"{seed}/{arm}": found[seed, kind]["raw"][arm]["scores"]["same_root_confusions"]
                for seed in rows
                for arm in plan["order"]
            }
            for kind in KINDS
        },
        minor_chord={
            f"{seed}/{arm}": {k: found[seed, k]["raw"][arm]["scores"]["minor_chord"] for k in KINDS}
            for seed in rows
            for arm in plan["order"]
        },
        replay={f"{seed}/{kind}": value["replay"] for (seed, kind), value in found.items()},
        overall_tetrads=raw,
        training_loss_on_the_extra_windows={
            f"{seed}/{arm}": [
                dict(update=row["update"], loss=row["extra_loss"])
                for row in read_json(folder / "history.json")
                if row["phase"] == "training"
            ]
            for (seed, arm), folder in folders.items()
            if arm != "C0"
        },
        selected_updates={
            f"{seed}/{arm}": read_json(folder / "summary.json")["selected_update"]
            for (seed, arm), folder in folders.items()
        },
        curves={f"{seed}/{arm}": rows_ for (seed, arm), rows_ in history.items()},
        runs=full_report(results, folders),
    )


def rights_problems(plan, folders):
    """Every run of an arm trained on restricted data must carry its note, and no other run."""
    problems = []
    for (seed, arm), folder in folders.items():
        path = folder / plan["rights"]["file"]
        found = path.read_text(encoding="utf-8") if path.is_file() else None
        if found != rights_text(plan, arm):
            problems.append(f"{seed}/{arm}: wrong non-commercial mark")
    return problems


def evaluate_matrix(root, plan_path=PLAN_RWC, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-rwc-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons)

    problems, folders = validity_problems(root, plan, plan_path, smoke)
    for (seed, arm), folder in folders.items():
        if read_json(folder / "run.json")["identity"]["effective"] != settings_for(plan, smoke):
            problems.append(f"{seed}/{arm}: trained with other settings")
    problems += rights_problems(plan, folders)
    if folders and not smoke:
        problems += input_problems(root, folders, plan)
    if problems:
        return invalid(problems)
    rule = plan["decision"]
    results = score_folders(folders, confirm_scores, workers)
    try:
        rows = verdict_rows(results, plan, smoke, numbers)
        found = equal_counts(plan, folders, rule["equal_count"], smoke=smoke, workers=workers)
    except ValueError as error:  # `Invalid` is one of them
        return invalid([str(error)])
    if problems := agreement_problems(rows, found):
        return invalid(problems)
    add_minor_chord(rows, found)
    equal = {kind: equal_summary(found, kind, CONTRASTS, rule["bootstrap"]) for kind in KINDS}
    few = without_top_songs(found, CONTRASTS[0], rule["notes"]["few_songs"])
    decision = decide(rows, equal["last"], equal["selected"], few, rule)
    adopted = None if smoke else decision["verdict"]
    model = next_model(plan, folders, adopted, "R", HELPS)
    if model["protocol"] == plan["protocol"]:
        model["rights"] = plan["rights"]["text"]
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        notes=decision["notes"],
        decision=decision,
        next_model=model,
        rights=plan["rights"]["text"],
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=report(plan, results, folders, rows, found, equal),
        scope="These 110 exposed development songs only; needs an independent rescoring first.",
    )


if __name__ == "__main__":
    length.main(__doc__, PLAN_RWC, evaluate_matrix)
