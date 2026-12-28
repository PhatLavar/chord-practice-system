"""AUX-AUDIT-v3 meters: label timing against sound, against beats, and whether sevenths sound.

The two sound meters repeat the coordinator's trial (note section 10) step by step. Input is NNLS
bass-treble chroma as cached for F: 24 bins, bass then treble, each starting at A. Label frames are
project ids: 0 = N, 1..168 = root x 14 + quality, -100 = ignored.
"""

import numpy as np

from acr.data.auxaudit.labels import TONES
from acr.vocabulary import QUALITIES

FROM_A_TO_C = 9  # roll that puts C first
LAG_STEP = 0.0464399
LAGS = np.arange(-65, 66) * LAG_STEP
LAST_CHORD = 168
# Seventh type -> plain triad of the comparison, and the added note above the root.
SEVENTHS = {"min7": ("min", 10), "7": ("maj", 10), "maj7": ("maj", 11)}
REPORTED = {"maj6": ("maj", 9)}


def templates():
    """[169, 12] per label id: mean over the chord's notes minus mean over all other notes."""
    weights = np.zeros((LAST_CHORD + 1, 12))
    for label in range(1, LAST_CHORD + 1):
        root, quality = divmod(label - 1, len(QUALITIES))
        tones = np.zeros(12)
        tones[[(root + t) % 12 for t in TONES[QUALITIES[quality]]]] = 1
        weights[label] = tones / tones.sum() - (1 - tones) / (12 - tones.sum())
    return weights


WEIGHTS = templates()


def is_chord(y):
    return (y > 0) & (y <= LAST_CHORD)


def energy(x):
    """[frames, 12] from C: bass plus treble above the recording's smallest value."""
    x = np.asarray(x, dtype=np.float64)
    low = x.min()
    return np.roll(np.maximum(x[:, :12] - low, 0) + np.maximum(x[:, 12:] - low, 0), FROM_A_TO_C, 1)


def shape(x):
    """[frames, 12] from C: bass plus treble, frame minimum removed, unit length."""
    x = np.asarray(x, dtype=np.float64)
    c = np.roll(x[:, :12] + x[:, 12:], FROM_A_TO_C, axis=1)
    c = c - c.min(axis=1, keepdims=True)
    norm = np.linalg.norm(c, axis=1, keepdims=True)
    return np.where(norm > 0, c / np.maximum(norm, 1e-9), 0)


# Sound meter for timing ----------------------------------------------------------------------


def offset(times, chroma, y, keep):
    """Seconds by which the labels must move to fit the sound best, or None without a chord.

    A positive value means that the labels are early. The best step of the grid is refined by a
    parabola through its neighbours.
    """
    if not keep.any():
        return None
    at, weights, scores = times[keep], WEIGHTS[y[keep]], []
    for lag in LAGS:
        q = np.clip(at + lag, times[0], times[-1])
        j = np.clip(np.searchsorted(times, q) - 1, 0, len(times) - 2)
        part = ((q - times[j]) / (times[j + 1] - times[j]))[:, None]
        sound = chroma[j] * (1 - part) + chroma[j + 1] * part
        scores.append((sound * weights).sum(axis=1).mean())
    best, step = int(np.argmax(scores)), 0.0
    if 0 < best < len(LAGS) - 1:
        before, top, after = scores[best - 1 : best + 2]
        bend = before - 2 * top + after
        step = 0.5 * (before - after) / bend if bend else 0.0
    return float(LAGS[best] + step * LAG_STEP)


def changes(y):
    """Chord changes: a chord that differs from the chord before it. N and gaps do not count."""
    chords = y[is_chord(y)]
    return int((np.diff(chords) != 0).sum())


def thirds(times, y, by_clock=False):
    """Masks of the chord frames in the first and the last third.

    The locked rule takes thirds of the chord-labelled time; the trial took thirds of the clock.
    """
    chord = is_chord(y)
    if by_clock:
        length = times[-1] - times[0]
        first = times <= times[0] + 1 / 3 * length
        last = times >= times[0] + 2 / 3 * length
        return chord & first, chord & last
    places = np.flatnonzero(chord)
    third = len(places) // 3
    first, last = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
    if third:
        first[places[:third]] = True
        last[places[-third:]] = True
    return first, last


def timing(times, chroma, y, minimum_changes, by_clock=False):
    """Offset and drift (last minus first third) of one song.

    Drift is None when either third has fewer than `minimum_changes` chord changes.
    """
    first, last = thirds(times, y, by_clock)
    counts = changes(y[first]), changes(y[last])
    parts = offset(times, chroma, y, first), offset(times, chroma, y, last)
    known = None not in parts and min(counts) >= minimum_changes
    return dict(
        offset=offset(times, chroma, y, is_chord(y)),
        first=parts[0],
        last=parts[1],
        drift=parts[1] - parts[0] if known else None,
        changes=list(counts),
    )


def within(found, centre, limits):
    """(offset holds, drift holds) for one song against the median `centre` of its set."""
    near = found["offset"] is not None and abs(found["offset"] - centre) <= limits["offset"]
    steady = found["drift"] is not None and abs(found["drift"]) <= limits["drift"]
    return near, steady


def errors(times, y):
    """The put-in timing errors of part B as moved label frames."""

    def relabel(source):
        return y[np.clip(np.searchsorted(times, source), 0, len(times) - 1)]

    middle = times[len(times) // 2]
    return {
        "stretch 0.2%": relabel(times / 1.002),
        "jump 0.5 s": relabel(np.where(times > middle, times - 0.5, times)),
        "shift 0.2 s": relabel(times - 0.2),
        "shift 1 s": relabel(times - 1.0),
    }


# Beat meter ----------------------------------------------------------------------------------


def change_times(segments):
    """segments: [(start, end, id)]. Start of every chord that differs from the chord before it."""
    result, previous = [], None
    for start, _, label in segments:
        if 0 < label <= LAST_CHORD:
            if previous is not None and label != previous:
                result.append(start)
            previous = label
    return result


def beat_distance(changed, beats):
    """Median distance in seconds from each chord change to its nearest beat, or None."""
    if not len(changed) or not len(beats):
        return None
    gaps = np.abs(np.asarray(changed, dtype=float)[:, None] - np.asarray(beats, dtype=float))
    return float(np.median(gaps.min(axis=1)))


# Seventh meters ------------------------------------------------------------------------------


def runs(y):
    """[(first frame, end frame, id)] of equal neighbours."""
    edges = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)] if len(y) else []
    return [(int(a), int(b), int(y[a])) for a, b in zip(edges[:-1], edges[1:])]


def profiles(sound, y, frame_seconds, minimum_seconds):
    """{(root, quality): [mean energy, root first]} of the chord segments that are long enough."""
    result = {}
    for a, b, label in runs(y):
        if 0 < label <= LAST_CHORD and (b - a) * frame_seconds >= minimum_seconds:
            root, quality = divmod(label - 1, len(QUALITIES))
            vector = np.roll(sound[a:b].mean(axis=0), -root)
            result.setdefault((root, QUALITIES[quality]), []).append(vector)
    return result


def pairs(found, quality, minimum):
    """{root: (ratios of the seventh chords, ratios of the plain triads)} with enough of both."""
    triad, note = (SEVENTHS | REPORTED)[quality]

    def ratio(vector):
        return float(vector[note] / (vector[list(TONES[triad])].sum() + 1e-9))

    result = {}
    for root in range(12):
        rich, plain = found.get((root, quality), []), found.get((root, triad), [])
        if len(rich) >= minimum and len(plain) >= minimum:
            result[root] = [ratio(v) for v in rich], [ratio(v) for v in plain]
    return result


def chance(rich, plain):
    """Chance that a member of `rich` lies above one of `plain`; a tie counts one half."""
    p, q = np.asarray(rich, dtype=float)[:, None], np.asarray(plain, dtype=float)[None]
    return float(((p > q) + 0.5 * (p == q)).mean())


def separation(compared):
    """Mean over the roots of one song; None without a comparable root."""
    return float(np.mean([chance(*both) for both in compared.values()])) if compared else None


def shuffled(compared, rng):
    """Deal the seventh and plain labels out again at random inside each root."""
    result = {}
    for root, (rich, plain) in compared.items():
        mixed = rng.permutation(np.array([*rich, *plain]))
        result[root] = mixed[: len(rich)], mixed[len(rich) :]
    return result


def interval(values, draws, seed):
    """Mean over songs and its 95% interval from `draws` draws of whole songs."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(songs=0, separation=None, interval=None)
    drawn = np.random.default_rng(seed).choice(values, (draws, len(values))).mean(axis=1)
    low, high = (float(v) for v in np.percentile(drawn, [2.5, 97.5]))
    return dict(songs=len(values), separation=float(values.mean()), interval=[low, high])


def sound_verdict(found, rule, blind):
    """pass, fail or inconclusive for one seventh type (note, part F)."""
    if blind or found["songs"] < rule["minimum_songs"]:
        return "inconclusive"
    low, high = found["interval"]
    if found["separation"] >= rule["pass_separation"] and low > rule["pass_interval_above"]:
        return "pass"
    return "fail" if high < rule["fail_interval_below"] else "inconclusive"


def midi_verdict(share, rule):
    """pass, fail or inconclusive from the share of labelled time with a sounding seventh."""
    if share is None:
        return "inconclusive"
    if share >= rule["pass_share"]:
        return "pass"
    return "fail" if share <= rule["fail_share"] else "inconclusive"


def kept(verdicts):
    """A type stays if at least one meter passes and none fails."""
    return "pass" in verdicts and "fail" not in verdicts
