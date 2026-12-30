"""F-AUX-v1 section 7: metrics from the saved timelines and the mechanical verdict.

The later studies reuse the validity checks and metrics below; their decisions live in
`confirm.py`, `length.py`, `length_v2.py`, `f_aam/score.py`, `f_rwc/score.py` and `f_mix/score.py`.

    python -m acr.experiments.f_aux.score --root runs/f-aux-v1/full --output <fresh json>

Run once, after all 12 runs. A partial matrix is INVALID and no score is computed for it.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mir_eval
import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json
from acr.data.chroma import CORPORA
from acr.evaluation.metrics import METRICS, add_quality_tetrads, read_lab, reference_timeline, score
from acr.evaluation.student import quality_of
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.protocol import ARMS, PLAN, load_plan
from acr.training import loop
from acr.verification.gates import bootstrap_weights, percentile_interval
from acr.vocabulary import QUALITIES

NAMES = (*METRICS, "sevenths")
SEVENTHS = ("7", "maj7", "min7")
# Student t, 97.5%, by number of seeds (two and five degrees of freedom).
T_975 = {3: 4.302652729911275, 6: 2.5705818356363146}
WORKERS = 6
SCORERS = {
    "f-aux-v1": "acr.experiments.f_aux.score",
    "f-aux-v2": "acr.experiments.f_aux.confirm",
    "f-len-v1": "acr.experiments.f_aux.length",
    "f-len-v2": "acr.experiments.f_aux.length_v2",
    "f-aam-v1": "acr.experiments.f_aam.score",
    "f-rwc-v1": "acr.experiments.f_rwc.score",
    "f-mix-v1": "acr.experiments.f_mix.score",
    "f-pop-v1": "acr.experiments.f_pop.score",
}
SHARED = ("protocol", "plan_sha256_lf", "smoke", "effective", "inputs", "source_sha256_lf")
SHARED += ("torch", "numpy", "mir_eval", "python", "revision", "device")


# Metrics of one checkpoint -------------------------------------------------------------------


def percent(correct, eligible):
    return 100 * correct / eligible if eligible else None


def corpus_scores(folder, references):
    """Pooled metrics, time-weighted quality recall, predicted share and per-song Tetrads."""
    totals = defaultdict(lambda: [0.0, 0.0])
    quality, predicted, songs, seconds = {}, defaultdict(float), {}, 0.0
    if {p.stem for p in folder.glob("*.lab")} != set(references):
        raise ValueError("Timelines and references differ: " + str(folder))
    for rid, reference in sorted(references.items()):
        ri, rl = reference_timeline(reference)
        pi, pl = read_lab((folder / (rid + ".lab")).read_bytes())
        result = score(ri, rl, pi, pl, NAMES)["metrics"]
        for name in NAMES:
            totals[name][0] += result[name]["correct_seconds"]
            totals[name][1] += result[name]["eligible_seconds"]
        songs[rid] = [result["tetrads"][k] for k in ("correct_seconds", "eligible_seconds")]
        add_quality_tetrads(quality, quality_of, ri, rl, pi, pl)
        for length, label in zip(np.diff(pi, axis=1).ravel(), pl):
            predicted[quality_of(label)] += float(length)
            seconds += float(length)
    known = {q: quality.get(q, {}) for q in ("N", *QUALITIES)}
    pooled = [
        sum(known[q].get(k, 0.0) for q in SEVENTHS) for k in ("correct_seconds", "eligible_seconds")
    ]
    return dict(
        metrics={name: percent(*totals[name]) for name in NAMES},
        recall={
            q: percent(v.get("correct_seconds", 0.0), v.get("eligible_seconds", 0.0))
            for q, v in known.items()
        },
        reference_seconds={q: v.get("reference_seconds", 0.0) for q, v in known.items()},
        predicted_share={q: percent(predicted[q], seconds) for q in ("N", *QUALITIES, "X")},
        seventh_chords_tetrads=percent(*pooled),
        songs=songs,
    )


def run_scores(folder, kinds=("selected", "last")):
    references = read_json(folder / "references.json")
    return {
        kind: {c: corpus_scores(folder / kind / c, references[c]) for c in CORPORA}
        for kind in kinds
    }


def score_folders(folders, worker=run_scores, workers=WORKERS):
    """{key: worker(folder)}; the processes only share the work, never a number."""
    if workers <= 1:
        return {key: worker(folder) for key, folder in folders.items()}
    size = min(workers, len(folders))
    with single_threaded(), ProcessPoolExecutor(size, mp_context=get_context("spawn")) as pool:
        return dict(zip(folders, pool.map(worker, folders.values())))


# Validity ------------------------------------------------------------------------------------


def missing_runs(root, plan):
    missing = []
    for seed in plan["seeds"]:
        for arm in plan["order"]:
            path = Path(root) / str(seed) / arm / "run.json"
            if not path.is_file() or read_json(path)["status"] != "complete":
                missing.append(f"{seed}/{arm}")
    return missing


def shared_draws(runs):
    """{source: {arm: draw hash}} of arms that join several sources. runs: {arm: run.json}."""
    result = defaultdict(dict)
    for arm, record in runs.items():
        extra = record["streams"]["extra"]
        if isinstance(extra, dict):
            for source, digest in extra.items():
                result[source][arm] = digest
    return result


def pairing_problems(records, prefix=False):
    """records[(seed, arm)] = run.json. Pins, environment, weights and draws.

    With `prefix`, arms differ in length; `length.py` compares their settings and shared draws.
    """
    shared = [k for k in SHARED if not (prefix and k == "effective")]
    problems, first = [], next(iter(records.values()))["identity"]
    for (seed, arm), record in records.items():
        identity = record["identity"]
        if (identity["seed"], identity["arm"]) != (seed, arm):
            problems.append(f"{seed}/{arm}: identity belongs to another run")
        problems += [f"{seed}/{arm}: {k} differs" for k in shared if identity[k] != first[k]]
    for seed in sorted({seed for seed, _ in records}):
        runs = {arm: record for (s, arm), record in records.items() if s == seed}
        if len({r["initial_state_sha256"] for r in runs.values()}) != 1:
            problems.append(f"{seed}: initial weights differ")
        if not prefix and len({r["streams"]["songs"] for r in runs.values()}) != 1:
            problems.append(f"{seed}: song draws differ")
        if {"M", "P"} <= set(runs):
            if runs["M"]["streams"]["extra"] != runs["P"]["streams"]["extra"]:
                problems.append(f"{seed}: M and P auxiliary draws differ")
        for source, draws in shared_draws(runs).items():
            if len(set(draws.values())) != 1:
                problems.append(f"{seed}: {source} draws differ between {' and '.join(draws)}")
    return problems


def validity_problems(root, plan, plan_path, smoke):
    """Reasons that make the matrix INVALID, and the run folders by (seed, arm)."""
    root = Path(root)
    if missing := missing_runs(root, plan):
        return ["missing or unfinished run: " + m for m in missing], {}
    keys = [(seed, arm) for seed in plan["seeds"] for arm in plan["order"]]
    folders = {key: root / str(key[0]) / key[1] for key in keys}
    records = {key: read_json(folders[key] / "run.json") for key in keys}
    problems = pairing_problems(records, plan.get("pairing") == "prefix")
    first = records[keys[0]]["identity"]
    if first["plan_sha256_lf"] != lf_sha256(plan_path) or first["smoke"] != smoke:
        problems.append("runs belong to another config or mode")
    for key in keys:
        try:
            loop.complete(folders[key], records[key]["identity"], "train")
        except (ValueError, OSError) as error:
            problems.append(f"{key[0]}/{key[1]}: {error}")
    return problems, folders


# Decision ------------------------------------------------------------------------------------


def seed_summary(values):
    values = np.asarray(values, dtype=float)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    factor = T_975.get(len(values))
    half = factor * sd / np.sqrt(len(values)) if factor else None
    return dict(
        per_seed=values.tolist(),
        mean=mean,
        sd=sd,
        t_interval=[mean - half, mean + half] if half is not None else None,
    )


def song_bootstrap(first, second, spec):
    """95% interval of the pooled Tetrads difference; songs resampled in pairs.

    first/second: one {song: [correct, eligible]} per seed; seconds are averaged over seeds first.
    """
    names = sorted(first[0])
    if any(sorted(s) != names for s in (*first, *second)):
        raise ValueError("Bootstrap needs the same songs in every run")
    means = [np.mean([[s[n] for n in names] for s in arm], axis=0) for arm in (first, second)]
    weights = bootstrap_weights(len(names), spec["resamples"], spec["seed"])
    a, b = (weights @ m for m in means)
    difference = 100 * (a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1])
    return percentile_interval(difference, spec["interval"])


def decide(arm, rows, interval, rule):
    """Verdict table for one treatment. rows[seed][arm] = flat numbers from `flat`."""
    seeds = sorted(rows)

    def contrast(a, b, key):
        return seed_summary([rows[s][a][key] - rows[s][b][key] for s in seeds])

    first, second = contrast(arm, "C1", "tetrads"), contrast(arm, "C0", "tetrads")
    compute = contrast("C1", "C0", "tetrads")
    effect = rule["effect"]
    checks = dict(
        E1=first["mean"] >= effect and all(v > 0 for v in first["per_seed"]),
        E2=second["mean"] >= effect,
        E3=interval[0] > 0,
    )
    limits = dict(
        G1=[("guitarset", rule["transfer_guard"])],
        G2=[("swd", rule["transfer_guard"])],
        G3=[("maj", rule["triad_recall_guard"]), ("min", rule["triad_recall_guard"])],
        G4=[("dominant", rule["seventh_guard"]), ("sevenths_time", rule["seventh_guard"])],
        G5=[("N", rule["no_chord_guard"])],
    )
    guards = {}
    for name, parts in limits.items():
        changes = {key: contrast(arm, "C0", key)["mean"] for key, _ in parts}
        guards[name] = dict(
            holds=all(changes[key] >= -limit for key, limit in parts), change=changes
        )
    safe = all(g["holds"] for g in guards.values())
    if first["mean"] <= -rule["harm"] or not safe:
        verdict = "HARM"
    elif all(checks.values()):
        verdict = "PASS"
    elif checks["E2"] and first["mean"] < effect and compute["mean"] >= effect:
        verdict = "COMPUTE-ONLY"
    else:
        verdict = "NO USEFUL GAIN"
    return dict(
        verdict=verdict,
        checks=checks,
        guards=guards,
        contrasts={f"{arm}-C1": first, f"{arm}-C0": second, "C1-C0": compute},
        song_interval_95=interval,
    )


def flat(scores):
    """The numbers the verdict uses, from one checkpoint's scores."""
    billboard = scores["billboard"]
    values = dict(
        tetrads=billboard["metrics"]["tetrads"],
        guitarset=scores["guitarset"]["metrics"]["tetrads"],
        swd=scores["swd"]["metrics"]["tetrads"],
        maj=billboard["recall"]["maj"],
        min=billboard["recall"]["min"],
        dominant=billboard["recall"]["7"],
        sevenths_time=billboard["seventh_chords_tetrads"],
        N=billboard["recall"]["N"],
    )
    if any(v is None or not np.isfinite(v) for v in values.values()):
        raise ValueError("A verdict metric is missing or non-finite")
    return values


def candidate(main, secondary, p_minus_m, margin):
    """Section 7: if both pass, keep M unless P - M reaches the margin."""
    if main == "PASS":
        return "P" if secondary == "PASS" and p_minus_m >= margin else "M"
    return "none (P is an exploratory lead)" if secondary == "PASS" else "none"


def run_report(folder, value):
    """Stage 1's report fields of one run: selected update, exposure and pooled metrics."""
    summary = read_json(folder / "summary.json")
    return dict(
        selected_update=summary["selected_update"],
        exposure=summary["exposure"],
        **{
            kind: {c: {k: v for k, v in r.items() if k != "songs"} for c, r in part.items()}
            for kind, part in value.items()
        },
    )


def evaluate_matrix(root, plan_path=PLAN, smoke=False, workers=1):
    plan = load_plan(plan_path)
    if plan["protocol"] != "f-aux-v1":
        raise ValueError(f"{plan['protocol']} is scored by {SCORERS[plan['protocol']]}")
    header = dict(protocol=plan["protocol"], plan_sha256_lf=lf_sha256(plan_path), smoke=smoke)
    header["mir_eval"] = mir_eval.__version__

    def invalid(reasons):
        return dict(header, verdict="INVALID", reasons=reasons)

    problems, folders = validity_problems(root, plan, plan_path, smoke)
    if problems:
        return invalid(problems)
    scores = score_folders(folders, workers=workers)
    songs = len(next(iter(scores.values()))["selected"]["billboard"]["songs"])
    if not smoke and songs != plan["decision"]["billboard_dev_songs"]:
        return invalid([f"{songs} Billboard development songs"])
    try:
        rows = {s: {a: flat(scores[s, a]["selected"]) for a in ARMS} for s in plan["seeds"]}
    except ValueError as error:
        return invalid([str(error)])
    rule = plan["decision"]

    def interval(a, b):
        per_song = [
            [scores[s, arm]["selected"]["billboard"]["songs"] for s in plan["seeds"]]
            for arm in (a, b)
        ]
        return song_bootstrap(*per_song, rule["bootstrap"])

    main = decide("M", rows, interval("M", "C1"), rule)
    secondary = decide("P", rows, interval("P", "C1"), rule)
    p_minus_m = seed_summary([rows[s]["P"]["tetrads"] - rows[s]["M"]["tetrads"] for s in rows])
    flag, replication = rule["replication"], rows[rule["replication"]["seed"]]["C0"]["tetrads"]
    report = {
        f"{seed}/{arm}": run_report(folders[seed, arm], value)
        for (seed, arm), value in scores.items()
    }
    return dict(
        header,
        verdict="SMOKE_ONLY" if smoke else main["verdict"],
        primary=main,
        secondary_P=secondary,
        p_minus_m=p_minus_m,
        candidate=candidate(
            main["verdict"], secondary["verdict"], p_minus_m["mean"], rule["prefer_p_over_m"]
        ),
        control_replication=dict(
            tetrads=replication,
            earlier=flag["tetrads"],
            flagged=abs(replication - flag["tetrads"]) > flag["flag_points"],
            note="flag, not a gate",
        ),
        verdict_numbers={str(s): r for s, r in rows.items()},
        report_only=report,
        scope="Development claim on exposed dev sets; needs an independent rescoring first.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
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
