"""AUX-AUDIT-v4 meters that work on played or written notes, and the pitch of a whole recording.

A note grid is [frames, 12], True where a pitch class sounds, on the frame times of F's chroma. The
rules for third and seventh were fixed on RWC-Pop before a candidate was opened (note, part F).
"""

import librosa
import numpy as np

from acr.data.auxaudit import meters, pitch
from acr.data.auxaudit.labels import TONES
from acr.vocabulary import QUALITIES

STEP = meters.LAG_STEP
# Semitones above the root: the labelled note, then the one that would contradict the label.
THIRD = {"maj": (4, 3), "7": (4, 3), "maj7": (4, 3), "min": (3, 4), "min7": (3, 4)}
SEVENTH = {"7": (10, 11), "min7": (10, 11), "maj7": (11, 10)}
FALSE = {"maj": ("7", "maj7"), "min": ("min7",), "7": ("maj7",), "maj7": ("7",)}
EXTRA = {"maj6": (4, 9), "hdim7": (3, 10), "dim7": (3, 9)}  # third and fourth note, reported only
JUDGED = 3  # different notes that a segment needs


def split(label):
    """(root, chord type) of a project id."""
    root, quality = divmod(label - 1, len(QUALITIES))
    return root, QUALITIES[quality]


def chord_set(label):
    root, quality = split(label)
    return frozenset((root + tone) % 12 for tone in TONES[quality])


# Notes ---------------------------------------------------------------------------------------


def note_grid(notes, frames):
    """[frames, 12] pitch classes that sound; a very short note keeps the frame it falls on."""
    times = np.arange(frames) * STEP
    grid = np.zeros((frames, 12), dtype=bool)
    for start, end, midi_pitch, *_ in notes:
        a, b = np.searchsorted(times, [start, max(end, start + 1e-3)])
        grid[a:b, midi_pitch % 12] = True
    return grid


def chord_track(notes, frames):
    """Grid of the track that sounds three or more different notes for the longest time."""
    best, result = -1, None
    for track in sorted({note[4] for note in notes}):
        grid = note_grid([note for note in notes if note[4] == track], frames)
        time = int((grid.sum(axis=1) >= JUDGED).sum())
        if time > best:
            best, result = time, grid
    return result


def unit(grid):
    """Frames of unit length, as `meters.timing` expects them."""
    grid = np.asarray(grid, dtype=float)
    norm = np.linalg.norm(grid, axis=1, keepdims=True)
    return np.where(norm > 0, grid / np.maximum(norm, 1e-9), 0)


def frame_labels(segments, frames):
    """Project id per frame of [(start, end, id)]."""
    times, y = np.arange(frames) * STEP, np.full(frames, -100)
    for start, end, label in segments:
        a, b = np.searchsorted(times, [start, end])
        y[a:b] = label
    return y


def note_vectors(grid, segments):
    """[(start, end, id, frames per pitch class from C)] of the chord segments."""
    times, result = np.arange(len(grid)) * STEP, []
    for start, end, label in segments:
        if 0 < label <= meters.LAST_CHORD:
            a, b = np.searchsorted(times, [start, end])
            result.append((start, end, label, grid[a:b].sum(axis=0)))
    return result


def judged(vector):
    return int((vector > 0).sum()) >= JUDGED


def third_right(vector, quality):
    """`vector` starts at the root. The labelled third sounds longer than the other third."""
    own, other = THIRD[quality]
    return bool(vector[own] > vector[other])


def seventh_right(vector, quality):
    """Longer than the other seventh and at least half as long as the labelled third."""
    own, other = SEVENTH[quality]
    return bool(vector[own] > vector[other] and vector[own] >= 0.5 * vector[THIRD[quality][0]])


def confirmed(vector, quality):
    """Third and, where the type has one, seventh are both right."""
    return third_right(vector, quality) and (
        quality not in SEVENTH or seventh_right(vector, quality)
    )


def claims(vector, quality):
    """{claim: holds} of one judged segment. `vector` starts at the root."""
    if quality in EXTRA:
        third, extra = EXTRA[quality]
        return {"extra note": bool(vector[extra] >= 0.5 * vector[third] and vector[extra] > 0)}
    if quality not in THIRD:
        return {}
    own, other = THIRD[quality]
    result = {"third": third_right(vector, quality)}
    result["third flipped"] = bool(vector[other] > vector[own])
    if quality in SEVENTH:
        result["seventh"] = seventh_right(vector, quality)
        result["both"] = confirmed(vector, quality)
    for claim in FALSE.get(quality, ()):
        result["claimed as " + claim] = seventh_right(vector, claim)
    return result


def tally(vectors):
    """{(type, claim): [judged seconds, seconds in which it holds]}; claim `time` counts all."""
    result = {}

    def add(key, seconds, holds):
        entry = result.setdefault(key, [0.0, 0.0])
        entry[0] += seconds
        entry[1] += seconds * bool(holds)

    for start, end, label, vector in vectors:
        root, quality = split(label)
        add((quality, "time"), end - start, judged(vector))
        if judged(vector):
            for claim, holds in claims(np.roll(vector, -root), quality).items():
                add((quality, claim), end - start, holds)
    return result


def pool(tallies, pieces=None):
    """{(type, claim): dict(share, seconds, pieces)}.

    pieces: name of the piece of every recording. Recordings of one piece share the weight of one.
    """
    pieces = pieces or list(range(len(tallies)))
    total = {}
    for piece, found in zip(pieces, tallies, strict=True):
        weight = 1 / pieces.count(piece)
        for key, (seconds, holds) in found.items():
            entry = total.setdefault(key, [0.0, 0.0, set()])
            entry[0] += weight * seconds
            entry[1] += weight * holds
            entry[2].add(piece)
    return {
        key: dict(share=holds / seconds if seconds else None, seconds=seconds, pieces=len(names))
        for key, (seconds, holds, names) in sorted(total.items())
    }


# Pitch by the v1.2.1 scoring -----------------------------------------------------------------


def scored(name, label, vector, index):
    """One segment as `pitch_check` scores it; wrong labels are drawn within a chord type."""
    quality = split(label)[1]
    return dict(
        key=f"{name}#{index:04d}",
        file=name,
        type=quality,
        label=label,
        set=chord_set(label),
        vector=vector,
        duplicate_of=None,
    )


def note_segments(name, vectors):
    """The judged segments of one recording, scored by how long each note sounds."""
    return [
        scored(name, label, vector / vector.sum(), index)
        for index, (_, _, label, vector) in enumerate(vectors)
        if judged(vector)
    ]


def chroma_segments(name, x, y, frame_seconds):
    """Every chord segment on F's chroma, 50 ms off each end; the scoring of v3's second view."""
    sound = meters.energy(x)
    edge, result = int(np.ceil(pitch.EDGE_SECONDS / frame_seconds - 1e-6)), []
    for index, (a, b, label) in enumerate(meters.runs(y)):
        if 0 < label <= meters.LAST_CHORD:
            mean = sound[a + edge : b - edge].mean(axis=0) if b - a > 2 * edge else np.zeros(12)
            vector = mean / mean.sum() if mean.sum() > 0 else None
            result.append(scored(name, label, vector, index))
    return result


# Pitch and place of a whole recording --------------------------------------------------------


def own_pitch(times, chroma, y, seconds):
    """Semitones by which the labels would have to move up to fit best: 0 for a good recording.

    chroma: `meters.shape`. The score is the timing meter's own (`meters.offset`) with the labels
    moved by `seconds`, the median offset of the recording's group.
    """
    keep = meters.is_chord(y)
    if not keep.any():
        return None
    at = np.clip(times[keep] + seconds, times[0], times[-1])
    j = np.clip(np.searchsorted(times, at) - 1, 0, len(times) - 2)
    part = ((at - times[j]) / (times[j + 1] - times[j]))[:, None]
    sound, weights = chroma[j] * (1 - part) + chroma[j + 1] * part, meters.WEIGHTS[y[keep]]
    scores = [(np.roll(sound, -k, axis=1) * weights).sum(axis=1).mean() for k in range(12)]
    return int(np.argmax(scores))


def notes_fit(grid, chroma):
    """(seconds by which the notes must move to fit the sound best, best pitch shift, 0..11)."""
    grid = np.asarray(grid[: len(chroma)], dtype=float)
    keep = np.flatnonzero(grid.any(axis=1))
    if not len(keep):
        return None, None
    weights = (grid - grid.mean(axis=1, keepdims=True))[keep]

    def score(lag, semitones=0):
        sound = chroma[np.clip(keep + lag, 0, len(chroma) - 1)]
        return float((np.roll(weights, semitones, axis=1) * sound).sum(axis=1).mean())

    lags = range(-(len(meters.LAGS) // 2), len(meters.LAGS) // 2 + 1)
    scores = [score(lag) for lag in lags]
    best, step = int(np.argmax(scores)), 0.0
    if 0 < best < len(scores) - 1:
        before, top, after = scores[best - 1 : best + 2]
        bend = before - 2 * top + after
        step = 0.5 * (before - after) / bend if bend else 0.0
    shift = int(np.argmax([score(lags[best], k) for k in range(12)]))
    return (lags[best] + step) * STEP, shift


def off_grid(onsets, bars, near=0.01):
    """How closely notes lie on a strict grid, reported only.

    Share of onsets within 10 ms of a sixteenth or a twelfth of their bar, and the share that
    evenly spread onsets would reach.
    """
    inside, hits, chance = 0, 0, 0.0
    bars = np.asarray(bars, dtype=float)
    lines = np.unique(np.r_[np.arange(17) / 16, np.arange(13) / 12])
    for onset in onsets:
        index = int(np.searchsorted(bars, onset, side="right")) - 1
        if 0 <= index < len(bars) - 1:
            length = bars[index + 1] - bars[index]
            grid = lines * length
            inside += 1
            hits += np.abs(grid - (onset - bars[index])).min() <= near
            chance += np.minimum(np.diff(grid), 2 * near).sum() / length
    return dict(onsets=inside, on_grid=hits / inside, chance=chance / inside) if inside else None


# Tuning --------------------------------------------------------------------------------------


def tuning(samples, rate):
    """Cents by which mono samples are off A440, between -50 and 50 (v2's rule)."""
    return 100 * float(
        librosa.estimate_tuning(y=samples, sr=rate, resolution=0.01, bins_per_octave=12)
    )


def apart(a, b):
    """Distance of two tunings in cents; +49 and -49 are 2 cents apart."""
    return abs((a - b + 50) % 100 - 50)


def tuning_by_thirds(samples, rate):
    """(cents of the whole recording, [cents of each third])."""
    size = len(samples) // 3
    thirds = [samples[i * size : (i + 1) * size if i < 2 else len(samples)] for i in range(3)]
    return tuning(samples, rate), [tuning(third, rate) for third in thirds]


def tuning_reason(whole, thirds, rules):
    """Why a recording is INCONCLUSIVE by its tuning, or None."""
    spread = max(apart(a, b) for a in thirds for b in thirds)
    if abs(whole) > rules["maximum_cents"]:
        return "tuning"
    return "tuning changes" if spread > rules["maximum_cents_between_thirds"] else None


# Errors put in -------------------------------------------------------------------------------


def timing_errors(times, y, late):
    """v3's put-in errors, with a stretch that ends `late` seconds late in every recording."""
    errors = meters.errors(times, y)
    del errors["stretch 0.2%"]
    source = times / (1 + late / times[-1])
    stretched = y[np.clip(np.searchsorted(times, source), 0, len(times) - 1)]
    return {f"stretch {late:g} s": stretched, **errors}
