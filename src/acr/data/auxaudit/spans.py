"""AUX-AUDIT-v2 labelled spans inside one-chord clips (S1-S3) and per-clip tuning (S5).

Frames follow the v1 A5 mask: frame i covers [i, i + 1) hops of 512 samples and is kept when its
RMS is at least -40 dB re clip maximum. Everything outside the kept frames is X, never N.
"""

import warnings

import librosa
import numpy as np

from acr.data.auxaudit.pitch import SILENCE_DB
from acr.data.auxaudit.signal import HOP, level_db, onsets

MIN_SPAN_SECONDS = 0.372
MAX_CENTS = 33
NNLS_WINDOW_SECONDS = 16384 / 44100


def runs(keep):
    """[(first, last + 1)] of consecutive kept frames."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def find_span(samples, rate, latest=None):
    """Labelled span of one clip, or None when no frame is kept.

    `latest` (S1): seconds from the clip start after which a note may have stopped; a frame must
    end by then. Without it (S2, v2.1) the span runs over every kept frame from the first onset.
    """
    db = level_db(samples)
    starts = np.arange(len(db)) * HOP / rate
    ends = np.minimum(starts + HOP / rate, len(samples) / rate)
    detected = onsets(samples, rate)
    onset = float(detected[0]) if len(detected) else 0.0
    keep = (db >= SILENCE_DB) & (starts >= onset - 1e-9) & (ends > starts)
    if latest is not None:
        keep &= ends <= latest + 1e-9
    if not keep.any():
        return None
    kept = np.flatnonzero(keep)
    lengths = [ends[b - 1] - starts[a] for a, b in runs(keep)]
    windows = sum(max(0.0, length - NNLS_WINDOW_SECONDS) for length in lengths)
    return dict(
        start=float(starts[kept[0]]),
        end=float(ends[kept[-1]]),
        seconds=float((ends - starts)[keep].sum()),
        longest_run=float(max(lengths)),
        window_inside_seconds=float(windows),
    )


def tuning_cents(samples, rate, start, end):
    """S5: one offset from A440 in whole cents (-50..49) on the span."""
    part = samples[int(round(start * rate)) : int(round(end * rate))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        offset = librosa.estimate_tuning(y=part, sr=rate, resolution=0.01, bins_per_octave=12)
    return int(round(float(offset) * 100))


def span_rule(span, cents):
    """'S3', 'S5' or '' for a clip whose span and tuning are known."""
    if span is None or span["seconds"] < MIN_SPAN_SECONDS - 1e-9:
        return "S3"
    return "S5" if abs(cents) > MAX_CENTS else ""


def halves(start, end):
    """P4: the whole span, its first half and its second half."""
    middle = (start + end) / 2
    return [(start, end), (start, middle), (middle, end)]


def cents_moved(before, after, applied, tolerance=10):
    """K4: the estimate moved by `applied` cents within `tolerance`, on the 100-cent circle."""
    return abs((after - before - applied + 50) % 100 - 50) <= tolerance
