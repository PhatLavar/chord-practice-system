"""F-POP-v1 sections 5.1 and 5.4: chord labels from the CHORDS track, tested on the played notes.

The dataset's own label names are never used; only their note sets are compared (check 3c).
"""

import re

import numpy as np

from acr.data.auxaudit import pitch, played
from acr.data.auxaudit.labels import TONES
from acr.data.clip_cache import FRAME_SECONDS, IGNORE
from acr.experiments.f_pop.song import PLAYED
from acr.vocabulary import QUALITIES, chord_label

N = 0
FEW, UNKNOWN = "fewer than 3 different notes", "no chord type of F"
SUS_FIFTH, SIXTH = "sus over its fifth", "same notes as a sixth chord in root position"
SUS_BASS, UNCHORDED = "sus: another piano bass", "piano or bridge without a chord"
DROPPED, EMPTY, AFTER = "chord type left out by check 4", "empty chroma", "after the last note"
REASONS = (FEW, UNKNOWN, SUS_FIFTH, SIXTH, SUS_BASS, UNCHORDED, DROPPED, EMPTY, AFTER)
# Note sets that name one root, whatever the bass is.
ANY_BASS = ("maj", "min", "dim", "7", "maj7", "minmaj7")
SYMMETRIC = ("aug", "dim7")
# The dataset's names for note sets (its markers), semitones above the root.
MARKED = {
    "M": TONES["maj"],
    "m": TONES["min"],
    "o": TONES["dim"],
    "+": TONES["aug"],
    "sus2": TONES["sus2"],
    "sus4": TONES["sus4"],
    "D7": TONES["7"],
    "M7": TONES["maj7"],
    "m7": TONES["min7"],
    "mM7": TONES["minmaj7"],
    "/o7": TONES["hdim7"],
    "o7": TONES["dim7"],
    "+7": (0, 4, 8, 10),
}
MARKER = re.compile(r"([A-G][#b]*):(/?[^/]+)(?:/([A-G][#b]*))?")
PITCHES = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


# The table of section 5.1 --------------------------------------------------------------------


def project_id(root, quality):
    return 1 + root % 12 * len(QUALITIES) + QUALITIES.index(quality)


def tones(root, quality):
    return frozenset((root + tone) % 12 for tone in TONES[quality])


def name(classes, bass):
    """(project id or -100, why it is X) of one group. classes: pitch classes. bass: one of them."""
    classes = frozenset(classes)
    if len(classes) < 3:
        return IGNORE, FEW
    for quality in SYMMETRIC:
        if classes == tones(bass, quality):
            return project_id(bass, quality), ""
    for root in classes:
        for quality in ANY_BASS:
            if classes == tones(root, quality):
                return project_id(root, quality), ""
        if classes == tones(root, "sus4"):  # also sus2 on the fourth above
            quality = {0: "sus4", 5: "sus2"}.get((bass - root) % 12)
            return (project_id(bass, quality), "") if quality else (IGNORE, SUS_FIFTH)
        for quality in ("min7", "hdim7"):
            if classes == tones(root, quality):
                sixth = (bass - root) % 12 == 3
                return (IGNORE, SIXTH) if sixth else (project_id(root, quality), "")
    return IGNORE, UNKNOWN


def groups(notes):
    """[(start, end, pitches)] of notes that start together."""
    starts = {}
    for start, end, midi_pitch, _ in notes:
        starts.setdefault(start, []).append((end, midi_pitch))
    order = sorted(starts)
    result = []
    for index, start in enumerate(order):
        ends, pitches = zip(*starts[start])
        end = max(ends)
        if index + 1 < len(order):
            end = min(end, order[index + 1])
        result.append((start, end, sorted(pitches)))
    return result


def bass_ticks(notes, start, end):
    """{pitch class: ticks for which it is the lowest sounding note of [start, end)}."""
    inside = [(max(a, start), min(b, end), p) for a, b, p, _ in notes if a < end and b > start]
    edges = sorted({edge for a, b, _ in inside for edge in (a, b)})
    result = {}
    for a, b in zip(edges, edges[1:]):
        sounding = [p for left, right, p in inside if left <= a and right >= b]
        if sounding:
            lowest = min(sounding) % 12
            result[lowest] = result.get(lowest, 0) + b - a
    return result


def rests(end, covered):
    """Parts of [0, end) outside every (start, end) of `covered`."""
    result, position = [], 0
    for a, b in sorted(covered):
        if a > position:
            result.append((position, min(a, end)))
        position = max(position, b)
    return [(a, b) for a, b in [*result, (position, end)] if b > a]


def segments(song):
    """[(start, end, id or -100, reason)] in ticks: the whole song without a gap."""
    piano, end = song.tracks["PIANO"].notes(), song.end
    result, chords = [], groups(song.tracks["CHORDS"].notes())
    for start, stop, pitches in chords:
        label, reason = name({p % 12 for p in pitches}, pitches[0] % 12)
        if label > 0 and played.split(label)[1] in ("sus2", "sus4"):
            time, root = bass_ticks(piano, start, stop), played.split(label)[0]
            if not all(time.get(root, 0) > v for k, v in time.items() if k != root) or not time:
                label, reason = IGNORE, SUS_BASS
        result.append((start, stop, label, reason))
    sounding = [
        span
        for part in ("PIANO", "BRIDGE")
        for span in (
            *((a, b) for a, b, *_ in song.tracks[part].notes()),
            *song.tracks[part].held(end),
        )
    ]
    for start, stop in rests(end, [(a, b) for a, b, *_ in result]):
        quiet = rests(stop - start, [(a - start, b - start) for a, b in sounding if b > start])
        quiet = [(start + a, start + b) for a, b in quiet]
        result += [(a, b, N, "") for a, b in quiet]
        for a, b in rests(stop - start, [(a - start, b - start) for a, b in quiet]):
            result.append((start + a, start + b, IGNORE, UNCHORDED))
    return sorted(result)


def without(parts, types):
    """Segments whose chord type was left out by check 4 become X."""
    return [
        (a, b, IGNORE, DROPPED) if y > 0 and played.split(y)[1] in types else (a, b, y, reason)
        for a, b, y, reason in parts
    ]


# Frames --------------------------------------------------------------------------------------


def first_frame(tick, ppq, pace):
    """Number of the first training frame that starts at or after a tick, in whole numbers.

    pace: microseconds per quarter note, as `Song.pace` gives it.
    """
    # frame k starts at k * 4096 / 44100 s, the tick at tick * pace / (ppq * 1e6) s
    above, below = tick * pace * 44100, 4096 * ppq * 1_000_000
    return -(-above // below)


def frames(count, parts, ppq, pace):
    """Project id per training frame: the segment that holds the frame's start."""
    y = np.full(count, IGNORE, dtype=np.int64)
    for start, end, label, _ in parts:
        y[first_frame(start, ppq, pace) : first_frame(end, ppq, pace)] = label
    return y


def frame_reasons(count, parts, ppq, pace):
    """Why each frame is X: an index into REASONS, or -1 where it has a label."""
    result = np.full(count, REASONS.index(AFTER))
    for start, end, _, reason in parts:
        span = slice(first_frame(start, ppq, pace), first_frame(end, ppq, pace))
        result[span] = REASONS.index(reason) if reason else -1
    return result


def hours(songs):
    """{type or reason: hours} of [(segments, ppq, pace)] by the exact length of the segments."""
    labelled, ignored = {}, {}
    for parts, ppq, pace in songs:
        for start, end, label, reason in parts:
            key = "N" if label == N else played.split(label)[1] if label > 0 else reason
            table = ignored if reason else labelled
            table[key] = table.get(key, 0.0) + (end - start) * pace / (ppq * 1e6) / 3600
    order = ["N", *QUALITIES]
    return (
        {key: labelled[key] for key in order if key in labelled},
        {key: ignored[key] for key in REASONS if key in ignored},
    )


# Check 3 -------------------------------------------------------------------------------------


def hand_made():
    """[(pitches, id or -100)]: every template, root and bass, with the answer of the table.

    The answers are written out here once more, as semitones from the bass.
    """
    # Pitch classes above the bass -> semitones from the bass to the root and type, or X.
    table = {
        (0, 4, 7): (0, "maj"), (0, 3, 8): (8, "maj"), (0, 5, 9): (5, "maj"),
        (0, 3, 7): (0, "min"), (0, 4, 9): (9, "min"), (0, 5, 8): (5, "min"),
        (0, 3, 6): (0, "dim"), (0, 3, 9): (9, "dim"), (0, 6, 9): (6, "dim"),
        (0, 4, 8): (0, "aug"), (0, 3, 6, 9): (0, "dim7"),
        (0, 5, 7): (0, "sus4"), (0, 2, 7): (0, "sus2"), (0, 5, 10): None,
        (0, 4, 7, 10): (0, "7"), (0, 3, 6, 8): (8, "7"),
        (0, 3, 5, 9): (5, "7"), (0, 2, 6, 9): (2, "7"),
        (0, 4, 7, 11): (0, "maj7"), (0, 3, 7, 8): (8, "maj7"),
        (0, 4, 5, 9): (5, "maj7"), (0, 1, 5, 8): (1, "maj7"),
        (0, 3, 7, 11): (0, "minmaj7"), (0, 4, 8, 9): (9, "minmaj7"),
        (0, 4, 5, 8): (5, "minmaj7"), (0, 1, 4, 8): (1, "minmaj7"),
        (0, 3, 7, 10): (0, "min7"), (0, 4, 7, 9): None,
        (0, 3, 5, 8): (5, "min7"), (0, 2, 5, 9): (2, "min7"),
        (0, 3, 6, 10): (0, "hdim7"), (0, 3, 7, 9): None,
        (0, 4, 6, 9): (6, "hdim7"), (0, 2, 5, 8): (2, "hdim7"),
        (0, 4, 8, 10): None, (0, 7): None, (0, 4): None, (0,): None, (0, 1, 2): None,
        (0, 2, 4, 7): None, (0, 2, 4, 7, 11): None,
    }  # fmt: skip
    return [
        ([36 + bass, *(48 + bass + above for above in shape[1:])],
         IGNORE if answer is None else project_id(bass + answer[0], answer[1]))
        for shape, answer in table.items()
        for bass in range(12)
    ]  # fmt: skip


def marked_set(text):
    """Pitch classes that one of the dataset's markers names; ValueError for an unknown name."""
    match = MARKER.fullmatch(text)
    if not match or match[2] not in MARKED:
        raise ValueError("Unknown marker: " + text)
    root = PITCHES[text[0]] + match[1].count("#") - match[1].count("b")
    return frozenset((root + tone) % 12 for tone in MARKED[match[2]])


def marker_differences(song):
    """(marked groups, [(tick, marker)] whose note set is not ours)."""
    ours = {
        a: frozenset(p % 12 for p in pitches)
        for a, _, pitches in groups(song.tracks["CHORDS"].notes())
    }
    return len(song.markers), [
        (tick, text) for tick, text in song.markers if ours.get(tick) != marked_set(text)
    ]


# Check 4 -------------------------------------------------------------------------------------


def longer(vector, own, others):
    return all(vector[own] > vector[other] for other in others)


CLAIMS = {
    "sus4": lambda v: longer(v, 5, (3, 4)),
    "sus2": lambda v: longer(v, 2, (3, 4)),
    "dim": lambda v: longer(v, 3, (4,)) and longer(v, 6, (7,)),
    "aug": lambda v: longer(v, 4, (3,)) and longer(v, 8, (7,)),
}
TESTED = ("maj", "min", "7", "min7", "maj7", *CLAIMS)


def holds(vector, quality):
    """The claim of section 5.4. `vector` starts at the root; None for a type without a claim."""
    if quality in CLAIMS:
        return bool(CLAIMS[quality](vector))
    return played.confirmed(vector, quality) if quality in TESTED else None


def chord_vectors(song, parts, pace):
    """[(start_s, end_s, id, frames per pitch class)] of the labelled chords on the played notes."""
    notes = [
        (song.seconds(a, pace), song.seconds(b, pace), midi_pitch)
        for part in PLAYED
        for a, b, midi_pitch, _ in song.tracks[part].notes()
    ]
    count = int(song.seconds(song.end, pace) / played.STEP) + 1
    spans = [(song.seconds(a, pace), song.seconds(b, pace), y) for a, b, y, _ in parts]
    return played.note_vectors(played.note_grid(notes, count), spans)


def relabelled(vectors, change):
    """The same segments with label `change(root, quality)`; None leaves a segment out."""
    result = []
    for start, end, label, vector in vectors:
        other = change(*played.split(label))
        if other is not None:
            result.append((start, end, project_id(*other), vector))
    return result


def exchange(first, second):
    """Swap two chord types on the same root; the other types are left out."""
    swap = {first: second, second: first}
    return lambda root, quality: (root, swap[quality]) if quality in swap else None


def moved(semitones):
    return lambda root, quality: (root + semitones, quality)


def shares(vectors_by_song):
    """{type: judged hours, songs, share of the judged time in which the claim holds}."""
    total = {}
    for sid, vectors in vectors_by_song.items():
        for start, end, label, vector in vectors:
            root, quality = played.split(label)
            row = total.setdefault(quality, dict(all=0.0, judged=0.0, held=0.0, songs=set()))
            row["all"] += end - start
            if played.judged(vector):
                row["judged"] += end - start
                row["songs"].add(sid)
                row["held"] += (end - start) * bool(holds(np.roll(vector, -root), quality))
    return {
        quality: dict(
            hours=row["all"] / 3600,
            judged_hours=row["judged"] / 3600,
            songs=len(row["songs"]),
            share=row["held"] / row["judged"] if quality in TESTED and row["judged"] else None,
        )
        for quality, row in sorted(total.items(), key=lambda item: QUALITIES.index(item[0]))
    }


def other_pitch(sid, vectors):
    """True when the song's labels fit its played notes better at another pitch (v1.2.1's rule)."""
    found = played.note_segments(sid, vectors)
    return (
        pitch.flagged([s["vector"] for s in found], [s["set"] for s in found]) if found else False
    )


def type_verdicts(found, rules):
    """{type: "" or why it fails} for every type that carries a label."""
    result = {}
    for quality, row in found.items():
        few = []
        if row["judged_hours"] < rules["minimum_hours"]:
            few.append(f"{row['judged_hours']:.3f} h judged")
        if row["songs"] < rules["minimum_songs"]:
            few.append(f"{row['songs']} songs")
        if row["share"] is not None and row["share"] < rules["minimum_share"]:
            few.append(f"holds in {row['share']:.1%}")
        result[quality] = "; ".join(few)
    return result


def written(label):
    return "X" if label < 0 else chord_label(label)


def training_labels(x, parts, ppq, pace):
    """(ids, reason index) per training frame; a chord frame whose chroma is all 0 is X."""
    y, why = (f(len(x), parts, ppq, pace) for f in (frames, frame_reasons))
    empty = (np.asarray(x) == 0).all(axis=1) & (y > 0)
    return np.where(empty, IGNORE, y), np.where(empty, REASONS.index(EMPTY), why)


def frame_hours(count):
    return float(count * FRAME_SECONDS / 3600)
