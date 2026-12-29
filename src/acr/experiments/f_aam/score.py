"""F-AAM-v1 section 5: do AAM windows help F on Billboard, and may they be adopted?

    python -m acr.experiments.f_aam.score --root runs/f-aam-v1/full --output <fresh json>

Run once, after all 18 runs. A partial matrix is INVALID and no score is computed for it. The last
checkpoint decides everything; the selected one only answers check E4 and is reported beside it.
"""

from pathlib import Path

import mir_eval
import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import read_json
from acr.experiments.f_aux import length
from acr.experiments.f_aux.confirm import (
    billboard_songs,
    confirm_scores,
    full_report,
    influence,
    paired_contrast,
    songs_losing_no_chord,
    verdict_rows,
)
from acr.experiments.f_aux.protocol import PLAN_AAM, load_plan, source_inputs
from acr.experiments.f_aux.run import settings_for
from acr.experiments.f_aux.score import (
    SCORERS,
    SEVENTHS,
    WORKERS,
    flat,
    score_folders,
    song_bootstrap,
    validity_problems,
)

CONTRASTS = (("A", "C1"), ("A", "C0"), ("C1", "C0"))
SEVENTH_LIMITS = {"sevenths_time", "dominant", "min7"}
RISES = {"false_N"}  # the only limited metric that is worse when it is higher
ACTIONS = {
    "AAM HURTS": "close: L8 on songs stays the base recipe",
    "AAM HELPS": "arm A is a candidate only; the frozen F + HMM teacher does not change",
    "NOT ADOPTED: LIMIT": "close: L8 on songs stays the base recipe",
    "NOT ADOPTED: CHECKS DISAGREE": "close: L8 on songs stays the base recipe",
    "NO USEFUL GAIN": "close: L8 on songs stays the base recipe",
}


def numbers(result):
    """The verdict's numbers at the last checkpoint, and Tetrads at the selected one for E4."""
    last = result["scores"]["last"]
    billboard = last["billboard"]
    values = dict(
        flat(last),
        min7=billboard["recall"]["min7"],
        false_N=result["no_chord"]["last"]["billboard"]["false_N"],
        selected_tetrads=result["scores"]["selected"]["billboard"]["metrics"]["tetrads"],
        predicted_sevenths=sum(billboard["predicted_share"][q] for q in SEVENTHS),
    )
    if any(v is None or not np.isfinite(v) for v in values.values()):
        raise ValueError("A verdict metric is missing or non-finite")
    return values


def input_problems(root, folders, plan):
    """The own input of every run, and the parity and input checks of the notebook."""
    problems = []
    pins = {
        source: view["inputs"]["cache_metadata_sha256"]
        for source, (view, _) in source_inputs(plan).items()
    }
    for (seed, arm), folder in folders.items():
        used = read_json(folder / "run.json")["identity"]["inputs"]
        for source, pin in pins.items():
            if pin is None or used.get(f"{source}_metadata_sha256") != pin:
                problems.append(f"{seed}/{arm}: {source.upper()} input differs from its pin")
    for name in ("parity.json", "input-check.json"):
        path = Path(root).parent / "checks" / name
        if not path.is_file() or read_json(path)["status"] != "pass":
            problems.append(f"checks/{name} is missing or did not pass")
    return problems


def limit_table(contrast, rule, arm="A", base="C0"):
    """`arm` against `base` for every limited metric. A change of exactly the limit passes."""
    table = {}
    for key, limit in rule["limits"].items():
        change = contrast(arm, base, key)
        loss = change["mean"] if key in RISES else -change["mean"]
        table[key] = dict(
            holds=loss <= limit, limit=limit, change=change, luck_percent=rule["luck_percent"][key]
        )
    return table


def decide(rows, interval, rule):
    """rows[seed][arm] = `numbers`; interval = 95% song interval of A - C1, last checkpoint."""
    contrast = paired_contrast(rows)
    contrasts = {f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS}
    gain, selected = contrasts["A-C1"]["mean"], contrast("A", "C1", "selected_tetrads")
    checks = dict(
        E1=gain >= rule["effect"],
        E2=interval[0] > 0,
        E3=contrasts["A-C0"]["mean"] >= rule["effect"],
        E4=selected["mean"] >= rule["selected_minimum"],
    )
    limits = limit_table(contrast, rule)
    broken = [key for key, row in limits.items() if not row["holds"]]
    reason = ""
    if gain <= -rule["hurts"]:
        verdict = "AAM HURTS"
    elif all(checks.values()) and not broken:
        verdict = "AAM HELPS"
    elif all(checks.values()):
        verdict = "NOT ADOPTED: LIMIT"
        reason = "; ".join(
            f"{key} beyond its limit; by luck in {limits[key]['luck_percent']:g}% of cases"
            for key in broken
        )
        if set(broken) <= SEVENTH_LIMITS:
            reason += "; only sevenths limits failed, so do not call AAM harmful"
    elif checks["E1"]:
        verdict = "NOT ADOPTED: CHECKS DISAGREE"
        reason = "failed: " + ", ".join(name for name, holds in checks.items() if not holds)
    else:
        verdict = "NO USEFUL GAIN"
        reach = "still reaches" if interval[1] >= rule["effect"] else "does not reach"
        reason = f"the song interval {reach} +{rule['effect']:g}"
    notes = []
    if contrasts["C1-C0"]["mean"] >= rule["effect"]:
        notes.append("Extra training, not AAM")
    if all(
        row["A"]["predicted_sevenths"] < row["C0"]["predicted_sevenths"] for row in rows.values()
    ):
        notes.append("Drift to plain chords")
    return dict(
        verdict=verdict,
        action=ACTIONS[verdict],
        reason=reason,
        notes=notes,
        checks=checks,
        limits=limits,
        limits_beyond=broken,
        contrasts=contrasts,
        selected_checkpoint_A_minus_C1=selected,
        predicted_sevenths_A_minus_C0=contrast("A", "C0", "predicted_sevenths"),
        song_interval_95=interval,
    )


def next_model(plan, folders, verdict, arm="A", helps="AAM HELPS"):
    """The F that goes into the HMM comparison: the arm's fixed seed, or F-LEN-v1's L8 as before."""
    rule = plan["decision"]
    if verdict != helps:
        return dict(rule["if_not_adopted"])
    seed = rule["candidate_seed"]
    state = read_json(folders[seed, arm] / "summary.json")["last_state_sha256"]
    return dict(
        protocol=plan["protocol"],
        arm=arm,
        seed=seed,
        checkpoint="last.pt, update 8,000",
        last_state_sha256=state,
        note="a candidate only; the frozen F + HMM teacher does not change",
    )


def report(plan, results, folders, rows):
    """Report only: both checkpoints of every contrast, single songs, curves and every run."""
    contrast, intervals = paired_contrast(rows), {}
    for kind in ("last", "selected"):
        songs = billboard_songs(results, plan, "scores", kind)
        intervals[kind] = {
            f"{a}-{b}": song_bootstrap(songs[a], songs[b], plan["decision"]["bootstrap"])
            for a, b in CONTRASTS
        }
    last = billboard_songs(results, plan, "scores", "last")
    no_chord = billboard_songs(results, plan, "no_chord", "last")
    summaries = {key: read_json(folder / "summary.json") for key, folder in folders.items()}
    return dict(
        contrasts={
            f"{a}-{b}": dict(
                last=contrast(a, b),
                selected=contrast(a, b, "selected_tetrads"),
                song_interval_95={kind: found[f"{a}-{b}"] for kind, found in intervals.items()},
            )
            for a, b in CONTRASTS
        },
        selected_updates={f"{s}/{a}": v["selected_update"] for (s, a), v in summaries.items()},
        influence=influence(last, plan["decision"]["effect"], CONTRASTS[0], CONTRASTS),
        songs_losing_N=songs_losing_no_chord(no_chord, "A", ("C1", "C0")),
        curves={f"{s}/{a}": history for (s, a), history in length.curves(folders).items()},
        runs=full_report(results, folders),
    )


def evaluate_matrix(root, plan_path=PLAN_AAM, smoke=False, workers=WORKERS):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-aam-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons)

    problems, folders = validity_problems(root, plan, plan_path, smoke)
    for (seed, arm), folder in folders.items():
        if read_json(folder / "run.json")["identity"]["effective"] != settings_for(plan, smoke):
            problems.append(f"{seed}/{arm}: trained with other settings")
    if folders and not smoke:
        problems += input_problems(root, folders, plan)
    if problems:
        return invalid(problems)
    results = score_folders(folders, confirm_scores, workers)
    try:
        rows = verdict_rows(results, plan, smoke, numbers)
    except ValueError as error:
        return invalid([str(error)])
    songs = billboard_songs(results, plan, "scores", "last")
    interval = song_bootstrap(songs["A"], songs["C1"], plan["decision"]["bootstrap"])
    decision = decide(rows, interval, plan["decision"])
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        notes=decision["notes"],
        decision=decision,
        next_model=next_model(plan, folders, None if smoke else decision["verdict"]),
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=report(plan, results, folders, rows),
        scope="These 110 exposed development songs only; needs an independent rescoring first.",
    )


if __name__ == "__main__":
    length.main(__doc__, PLAN_AAM, evaluate_matrix)
