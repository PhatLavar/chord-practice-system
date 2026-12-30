"""F-POP-v1 section 6: a dry run of every window draw. No model, no training, no score.

    python -m acr.experiments.f_pop.draws --cache <input>/cache --output <json>

Uses the runner's own samplers on the pinned training inputs and gives, for each arm and phase, the
hours of every chord type that training will see, and for each source how many different windows are
drawn and how often it is passed. `--arms R S` works before POP909-CL's input exists.
"""

import argparse
from pathlib import Path

import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import write_json
from acr.data import chroma
from acr.data.clip_cache import FRAME_SECONDS
from acr.data.windows import Windows
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux.check import load_songs
from acr.experiments.f_aux.protocol import PLAN_POP, load_plan, source_inputs
from acr.experiments.f_aux.run import joined_samplers, settings_for, song_sampler
from acr.vocabulary import QUALITIES

COLUMNS = ("N", *QUALITIES, "ignored")


def hours_of(pool):
    """[windows, columns] hours of every label in every window."""
    y = np.stack([np.asarray(pool[i][1]) for i in range(len(pool))])
    column = np.where(y > 0, 1 + (y - 1) % len(QUALITIES), np.where(y == 0, 0, len(COLUMNS) - 1))
    counts = np.stack([(column == k).sum(axis=1) for k in range(len(COLUMNS))], axis=1)
    return counts * FRAME_SECONDS / 3600


def phases(plan, arm, seed, songs, clips):
    """{phase: {source: (sampler, windows per update, updates)}}, made as the runner does."""
    settings = settings_for(plan, False)
    updates = dict(first=settings["pretraining_updates"], main=settings["updates"])

    def joined(phase, section):
        parts = joined_samplers(plan, arm, seed, songs, clips, updates[phase], section)
        return {name: (sampler, n, updates[phase]) for name, (sampler, _, n) in parts.items()}

    base = song_sampler(plan, seed, songs), settings["global_batch"], updates["main"]
    return dict(
        first=joined("first", "pretraining"), main=dict(songs=base, **joined("main", "extra"))
    )


def one_run(plan, arm, seed, songs, clips, tables):
    """{phase: {"hours": {source: per column}, "draws": {corpus: times each window is drawn}}}."""
    result = {}
    for phase, parts in phases(plan, arm, seed, songs, clips).items():
        hours, draws = {}, {}
        for name, (sampler, size, updates) in parts.items():
            total = np.zeros(len(COLUMNS))
            picks = [item for _ in range(updates) for item in sampler.draw(size)]
            for corpus in sampler.allowed:
                numbers = [index for c, index in picks if c == corpus]
                times = np.bincount(numbers, minlength=len(tables[corpus]))
                total += times @ tables[corpus]
                draws[corpus] = draws.get(corpus, 0) + times
            hours[name] = total
        result[phase] = dict(hours=hours, draws=draws)
    return result


def named(values):
    table = {name: round(float(v), 4) for name, v in zip(COLUMNS, values) if v}
    return dict(table, labelled=round(float(np.sum(values[:-1])), 4))


def summary(runs):
    """Means over the seeds of one arm. runs: one `one_run` per seed."""
    result = {}
    for phase in ("first", "main"):
        if not runs[0][phase]["hours"]:
            continue
        parts = [run[phase] for run in runs]
        sources = {
            name: named(np.mean([p["hours"][name] for p in parts], axis=0))
            for name in parts[0]["hours"]
        }
        whole = [sum(p["hours"].values()) for p in parts]
        windows = {}
        for corpus in parts[0]["draws"]:
            times = [p["draws"][corpus] for p in parts]
            windows[corpus] = dict(
                available=len(times[0]),
                drawn=int(times[0].sum()),
                passes=round(float(times[0].sum() / len(times[0])), 3),
                different_per_seed=[int((t > 0).sum()) for t in times],
                most_often_per_seed=[int(t.max()) for t in times],
            )
        result[phase] = dict(
            hours=named(np.mean(whole, axis=0)), by_source=sources, windows=windows
        )
    both = [sum(sum(p["hours"].values()) for p in run.values() if p["hours"]) for run in runs]
    result["whole_run"] = named(np.mean(both, axis=0))
    return result


def dry_run(plan, songs, clips, arms):
    tables = {name: hours_of(pool) for name, pool in (songs | clips).items()}
    return {
        arm: summary([one_run(plan, arm, s, songs, clips, tables) for s in plan["seeds"]])
        for arm in arms
    }


def sources_of(plan, arm):
    parts = [plan[s]["streams"].get(arm, ()) for s in ("extra", "pretraining")]
    return {part["source"] for group in parts for part in group}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_POP)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("R", "S", "P"), default=["R", "S", "P"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing dry run; choose a fresh output")
    plan = load_plan(args.plan)
    needed, clips, hashes = set().union(*(sources_of(plan, a) for a in args.arms)), {}, {}
    for name, (view, folder) in source_inputs(plan, args.cache).items():
        if name in needed:
            found, hashes[name] = inputs.load(folder, view)
            clips |= found
    data, _ = load_songs(plan)
    songs = {c: Windows(data["train"][c], 108, 0) for c in chroma.CORPORA}
    result = dict(
        protocol=plan["protocol"],
        scope="draws only: no model, no training, no score",
        plan_sha256_lf=lf_sha256(args.plan),
        inputs=dict(hashes, songs=data["cache_metadata_sha256"]),
        seeds=plan["seeds"],
        hours="mean over the seeds; a window counts as often as it is drawn",
        arms=dry_run(plan, songs, clips, args.arms),
    )
    write_json(args.output, result)
    for arm, found in result["arms"].items():
        print(arm, found["whole_run"])


if __name__ == "__main__":
    main()
