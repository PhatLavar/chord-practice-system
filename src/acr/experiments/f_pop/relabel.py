"""F-POP-v1 check 3b: the frame labels once more, from the bytes of the MIDI file.

Independent on purpose: no project code is imported here, so a mistake in the first reader or in the
shared vocabulary cannot repeat itself unseen. This reader paints every tick of the song instead of
working with intervals.
"""

import numpy as np

TYPES = "maj min dim aug sus2 sus4 maj6 min6 7 min7 maj7 minmaj7 hdim7 dim7".split()
X, NO_CHORD = -100, 0
# Intervals above the lowest note, and how far above it the root lies.
ROWS = """
4,7 maj 0;3,8 maj 8;5,9 maj 5;3,7 min 0;4,9 min 9;5,8 min 5;3,6 dim 0;3,9 dim 9;6,9 dim 6
4,8 aug 0;3,6,9 dim7 0;5,7 sus4 0;2,7 sus2 0
4,7,10 7 0;3,6,8 7 8;3,5,9 7 5;2,6,9 7 2;4,7,11 maj7 0;3,7,8 maj7 8;4,5,9 maj7 5;1,5,8 maj7 1
3,7,11 minmaj7 0;4,8,9 minmaj7 9;4,5,8 minmaj7 5;1,4,8 minmaj7 1
3,7,10 min7 0;3,5,8 min7 5;2,5,9 min7 2;3,6,10 hdim7 0;4,6,9 hdim7 6;2,5,8 hdim7 2
"""
TABLE = {}
for row in ROWS.replace("\n", ";").split(";"):
    if row:
        above, kind, up = row.split()
        TABLE[tuple(map(int, above.split(",")))] = kind, int(up)


class Bytes:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, count):
        part = self.data[self.at : self.at + count]
        if len(part) != count:
            raise ValueError("The file ends too early")
        self.at += count
        return part

    def number(self, count):
        return int.from_bytes(self.take(count), "big")

    def delta(self):
        value = 0
        while True:
            byte = self.number(1)
            value = value * 128 + byte % 128
            if byte < 128:
                return value


def tracks(data):
    """(ticks per beat, {track name: [(tick, message kind, first value, second value)]})."""
    source, result = Bytes(data), {}
    if source.take(4) != b"MThd":
        raise ValueError("No MIDI header")
    header = Bytes(source.take(source.number(4)))
    header.take(2)
    count, beat = header.number(2), header.number(2)
    for _ in range(count):
        if source.take(4) != b"MTrk":
            raise ValueError("No MIDI track")
        track, tick, name, kind, found = Bytes(source.take(source.number(4))), 0, None, None, []
        while track.at < len(track.data):
            tick += track.delta()
            if track.data[track.at] > 127:
                kind = track.number(1)
            if kind == 255:
                meta, text = track.number(1), track.take(track.delta())
                name = text.decode("latin-1") if meta == 3 and name is None else name
            elif kind in (240, 247):
                track.take(track.delta())
            elif kind // 16 in (12, 13):
                track.take(1)
            else:
                found.append((tick, kind // 16, track.number(1), track.number(1)))
        result[name] = found
    return beat, result


def keys(events):
    """[first tick, end tick, pitch] per key press, and the ticks where the pedal holds a note."""
    notes, waiting, pedal, held, holding = [], {}, False, [], None
    for tick, kind, one, two in events:
        if kind == 11 and one == 64:
            pedal = two > 63
            if holding is not None and not pedal:
                held.append((holding, tick))
                holding = None
        elif kind == 9 and two:
            notes.append([tick, None, one])
            waiting.setdefault(one, []).append(notes[-1])
        elif kind in (8, 9):
            if waiting.get(one):
                waiting[one].pop(0)[1] = tick
            if pedal and holding is None:
                holding = tick
    last = events[-1][0] if events else 0
    for note in notes:
        note[1] = last if note[1] is None else note[1]
    return [note for note in notes if note[1] > note[0]], held, holding


def ticks(data):
    """(ticks per beat, label of every tick of the song)."""
    beat, found = tracks(data)
    pressed = {name: keys(found[name]) for name in ("MELODY", "BRIDGE", "PIANO", "CHORDS")}
    end = max(note[1] for notes, _, _ in pressed.values() for note in notes)
    y = np.full(end, NO_CHORD)
    for name in ("BRIDGE", "PIANO"):
        notes, held, holding = pressed[name]
        for start, stop, *_ in [*notes, *held, *([(holding, end)] if holding is not None else [])]:
            y[start:stop] = X
    lowest = np.full(end, 128)
    for start, stop, pitch in sorted(pressed["PIANO"][0], key=lambda note: -note[2]):
        lowest[start:stop] = pitch
    chords = pressed["CHORDS"][0]
    starts = sorted({note[0] for note in chords})
    for index, start in enumerate(starts):
        together = [note for note in chords if note[0] == start]
        stop = max(note[1] for note in together)
        if index + 1 < len(starts):
            stop = min(stop, starts[index + 1])
        bass = min(note[2] for note in together)
        above = tuple(sorted({(note[2] - bass) % 12 for note in together} - {0}))
        kind, up = TABLE.get(above, (None, 0))
        label = X
        if kind:
            root = (bass + up) % 12
            label = 14 * root + TYPES.index(kind) + 1
            if kind.startswith("sus"):
                part = lowest[start:stop]
                time = np.bincount(part[part < 128] % 12, minlength=12)
                if time[root] == 0 or (np.delete(time, root) >= time[root]).any():
                    label = X
        y[start:stop] = label
    return beat, y


def quarter(data, bpm):
    """Microseconds per quarter note: the file's own, times 100 / bpm, to the nearest whole one."""
    place = data.index(b"\xff\x51\x03") + 3
    own = int.from_bytes(data[place : place + 3], "big")
    return (200 * own + bpm) // (2 * bpm)


def frame_labels(data, count, bpm):
    """Label of each of `count` training frames; a frame takes the tick in which it starts.

    bpm: the drawn speed of the file's beat, which lasts 0.6 s (100 per minute) in the file.
    """
    beat, y = ticks(data)
    second = quarter(data, bpm) * 44100
    at = [k * 4096 * beat * 1_000_000 // second for k in range(count)]
    return np.array([y[tick] if tick < len(y) else X for tick in at], dtype=np.int64)
