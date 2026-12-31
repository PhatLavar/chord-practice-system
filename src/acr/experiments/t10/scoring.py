"""T10's numbers: T1's evaluator plus chord-type seconds, and the paired song bootstrap."""

import numpy as np

from acr.experiments.f_aux.score import SEVENTHS
from acr.experiments.f_rwc.equal_count import MINOR
from acr.experiments.t01.scoring import pool
from acr.experiments.t10.protocol import Invalid
from acr.vocabulary import QUALITIES
from acr.verification.gates import bootstrap_weights, percentile_interval

EXACT = dict(sevenths=SEVENTHS, maj=("maj",), min=("min",), dominant=("7",), N=("N",))
SAME_ROOT = dict(major_chord=("maj", "7", "maj7"), minor_chord=MINOR)
# metric -> (numerator, denominator) columns of one song, in seconds.
RATIOS = ("tetrads", "sevenths", "maj", "major_chord", "min", "minor_chord", "dominant", "N")
RATIOS += ("false_N",)
COUNTS = ("matched", "reference", "predicted")
COLUMNS = [f"{name}_{part}" for name in RATIOS for part in ("right", "all")]
COLUMNS += [*COUNTS, "over", "under", "duration"]
METRICS = (*RATIOS, "boundary_f1", "seg")


def type_seconds(sliced):
    """{metric: [right, all]} seconds of one song, from T1's own scoring slices.

    T1 compares the chord without its bass: `C:maj/2` answered `C:maj` is right. The F studies used
    mir_eval's comparison here, which calls that wrong.
    """
    truth, answer = sliced["truth"][:, 4], sliced["F"][:, 4]  # 0 is N, below 0 is not scored
    told = sliced["quality"]
    said = np.array(["" if c < 1 else QUALITIES[(c - 1) % len(QUALITIES)] for c in answer])
    root = (answer >= 1) & ((answer - 1) // len(QUALITIES) == (truth - 1) // len(QUALITIES))

    def seconds(right, scored):
        length, scored = sliced["seconds"], scored & (truth >= 0)
        return [float(length[scored & right].sum()), float(length[scored].sum())]

    exact = answer == truth
    result = {name: seconds(exact, np.isin(told, types)) for name, types in EXACT.items()}
    for name, types in SAME_ROOT.items():
        result[name] = seconds(root & np.isin(said, types), np.isin(told, types))
    result["false_N"] = seconds(answer == 0, truth >= 1)
    return result


def song_columns(row, sliced, tolerance):
    pairs = dict(type_seconds(sliced), tetrads=[row["tetrads_correct"], row["tetrads_eligible"]])
    values = [value for name in RATIOS for value in pairs[name]]
    values += [row[f"boundary_{tolerance}_{name}"] for name in COUNTS]
    return values + [row["over_weighted"], row["under_weighted"], row["duration"]]


def views(totals):
    """{metric: points} of rows of summed columns. An empty denominator gives nan."""
    column = dict(zip(COLUMNS, np.asarray(totals, dtype=float).T))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = {n: 100 * column[n + "_right"] / column[n + "_all"] for n in RATIOS}
        found = column["reference"] + column["predicted"]
        result["boundary_f1"] = 100 * 2 * column["matched"] / found
        result["seg"] = 100 * np.minimum(column["over"], column["under"]) / column["duration"]
    return result


def measure(scorer, timelines, tolerance):
    """One system on one set of songs: T1's pooled result, every metric, columns per song."""
    songs = sorted(timelines)
    scored = [scorer(rid, *timelines[rid]) for rid in songs]
    columns = np.array([song_columns(row, sliced, tolerance) for row, sliced in scored])
    pooled = pool([row for row, _ in scored], [sliced for _, sliced in scored], scorer)
    points = {name: float(value[0]) for name, value in views(columns.sum(0, keepdims=True)).items()}
    return dict(points=points, pooled=pooled, columns=columns, songs=songs)


def compare(first, second, spec, metrics=METRICS):
    """{metric: dict(mean, interval)} of first - second, the same redrawn songs for both."""
    if first["songs"] != second["songs"]:
        raise Invalid("Both systems need the same songs")
    weights = bootstrap_weights(len(first["songs"]), spec["resamples"], spec["seed"])
    redrawn = [views(weights @ part["columns"]) for part in (first, second)]
    result = {}
    for name in metrics:
        mean = first["points"][name] - second["points"][name]
        values = redrawn[0][name] - redrawn[1][name]
        if not np.isfinite(mean) or not np.isfinite(values).all():
            raise Invalid(f"{name} is not defined on these songs")
        result[name] = dict(mean=mean, interval=percentile_interval(values, spec["interval"]))
    return result
