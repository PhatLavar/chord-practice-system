"""Paired bootstrap intervals for pooled per-song statistics (descriptive, never re-tuned)."""

import numpy as np


def bootstrap_weights(count, resamples, seed):
    """Multiplicity of each of `count` paired units in every resample (float matrix)."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, count))
    for i, draw in enumerate(rng.integers(0, count, size=(resamples, count))):
        weights[i] = np.bincount(draw, minlength=count)
    return weights


def unit_totals(values, units):
    """Sum per-song statistic rows into resampling units (cluster bootstrap).

    values: songs x statistics. units: one unit name per song. Returns (sorted unit names,
    units x statistics matrix).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) != len(units) or not len(units):
        raise ValueError("Expected one unit name per statistic row")
    names = sorted(set(units))
    index = {name: i for i, name in enumerate(names)}
    totals = np.zeros((len(names), values.shape[1]))
    for row, unit in zip(values, units):
        totals[index[unit]] += row
    return names, totals


def percentile_interval(values, interval):
    low, high = interval
    return [float(np.percentile(values, low)), float(np.percentile(values, high))]


def paired_intervals(views, pairs, interval):
    """Intervals of a - b for every statistic of two resampled views.

    `views[name][key]` is one value per resample; resamples must share the same weights.
    """
    return {
        f"{a}-{b}": {
            key: percentile_interval(views[a][key] - views[b][key], interval) for key in views[a]
        }
        for a, b in pairs
    }
