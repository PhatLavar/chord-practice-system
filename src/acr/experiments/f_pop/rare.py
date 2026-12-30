"""F-POP-v1 section 8: `maj7`, `sus4`, `sus2` and `dim` on Billboard dev. Reported only.

Nothing here can change the verdict, and the sentences that may be written are fixed in advance.
"""

from pathlib import Path

import mir_eval
import numpy as np

from acr.common.io import read_json
from acr.evaluation.metrics import merge_timeline, read_lab, reference_timeline
from acr.evaluation.student import quality_of
from acr.experiments.f_aux.score import percent, seed_summary, song_bootstrap

TYPES = ("maj7", "sus4", "sus2", "dim")
RIGHT, TRUE, SAID = range(3)


def song_seconds(reference, intervals, labels):
    """{type: [right, in the reference, said]} seconds of one song, where Tetrads counts."""
    ri, rl = reference_timeline(reference)
    pi, pl = merge_timeline(intervals, labels)
    cuts, truth, answer = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
    result = {name: [0.0, 0.0, 0.0] for name in TYPES}
    for length, told, said, value in zip(
        np.diff(cuts).ravel(), truth, answer, mir_eval.chord.tetrads(truth, answer)
    ):
        if value < 0:
            continue
        if (name := quality_of(told)) in result:
            result[name][TRUE] += float(length)
            result[name][RIGHT] += float(length) * float(value)
        if (name := quality_of(said)) in result:
            result[name][SAID] += float(length)
    return result


def run_seconds(folder):
    """{song: `song_seconds`} of one run's last checkpoint."""
    folder = Path(folder)
    references = read_json(folder / "references.json")["billboard"]
    return {
        rid: song_seconds(
            reference, *read_lab((folder / "last/billboard" / (rid + ".lab")).read_bytes())
        )
        for rid, reference in sorted(references.items())
    }


def arm_numbers(runs, name):
    """One type in one arm. runs: one `run_seconds` per seed."""
    songs = np.array([[song[name] for song in run.values()] for run in runs])  # seed, song, 3
    right, true, said = np.moveaxis(songs.sum(axis=1), -1, 0)
    recall = [percent(float(a), float(b)) for a, b in zip(right, true)]
    hits = (songs[:, :, RIGHT] > 0).sum(axis=1)
    return dict(
        recall_per_seed=recall,
        mean_recall=None if None in recall else float(np.mean(recall)),
        seconds_said=float(said.mean()),
        share_of_said_that_is_right=percent(float(right.sum()), float(said.sum())),
        songs_right_per_seed=hits.tolist(),
        mean_songs_right=float(hits.mean()),
        songs_right_in_any_seed=int((songs[:, :, RIGHT] > 0).any(axis=0).sum()),
        seeds_above_0=int((right > 0).sum()),
    )


def compared(first, second, name, spec):
    """Recall of `first` minus `second`: per seed, over redrawn songs, and song by song."""

    def pairs(runs):
        return [{rid: song[name][: TRUE + 1] for rid, song in run.items()} for run in runs]

    a, b = pairs(first), pairs(second)
    totals = [np.sum(list(run.values()), axis=0) for run in (*a, *b)]
    if not all(total[TRUE] for total in totals):
        return None
    recall = [100 * total[RIGHT] / total[TRUE] for total in totals]
    mean = [{r: np.mean([run[r][RIGHT] for run in runs]) for r in a[0]} for runs in (a, b)]
    return dict(
        change=seed_summary(np.subtract(recall[: len(a)], recall[len(a) :])),
        song_interval_95=song_bootstrap(a, b, spec),
        songs_better=sum(mean[0][r] > mean[1][r] for r in mean[0]),
        songs_worse=sum(mean[0][r] < mean[1][r] for r in mean[0]),
    )


def wording(numbers, against_r, rule):
    """The only sentences that section 8 allows. numbers: {type: {arm: `arm_numbers`}}."""
    text = dict.fromkeys(TYPES, "numbers only; no statement")
    found, need = against_r["maj7"], rule["maj7"]["minimum_songs_better"]
    better = found and found["song_interval_95"][0] > 0 and found["songs_better"] >= need
    text["maj7"] = "P is better than R on maj7" if better else "no statement that P is better"
    row, need = numbers["sus4"]["P"], rule["sus4"]
    sign = (
        (row["mean_recall"] or 0) >= need["minimum_recall"]
        and row["mean_songs_right"] >= need["minimum_songs_right"]
        and (row["share_of_said_that_is_right"] or 0) >= need["minimum_share_right"]
    )
    text["sus4"] = "a sign, no proof" if sign else "no sign"
    return text


def report(plan, runs):
    """runs: {(seed, arm): `run_seconds`}."""
    rule, spec = plan["decision"]["rare_types"], plan["decision"]["bootstrap"]
    arms = {arm: [runs[seed, arm] for seed in plan["seeds"]] for arm in plan["order"]}
    numbers = {n: {arm: arm_numbers(rows, n) for arm, rows in arms.items()} for n in TYPES}
    against = {
        pair: {n: compared(arms[pair[0]], arms[pair[-1]], n, spec) for n in TYPES}
        for pair in ("P-R", "P-S")
    }
    return dict(
        note="reported only; none of this changes the verdict or proves that F learned sus or dim",
        wording=wording(numbers, against["P-R"], rule),
        numbers=numbers,
        recall_change=against,
    )
