"""JazzSAMBA's published files (Zenodo 24626406): chord table, sections and piano MIDI.

The files are downloads and are treated as untrusted: a broken one ends in a ValueError.
"""

from collections import defaultdict
import csv
import io
import struct

from acr.data.auxaudit import midi
from acr.data.auxaudit.rwc import MAXIMUM_BYTES, MAXIMUM_SECONDS, MAXIMUM_TRACKS, number
from acr.vocabulary import encode

IGNORED, NO_CHORD = "X", "N"
EXTENDED = ("has_9", "has_11", "has_13", "has_add9")
ALTERED = ("alt_b5", "alt_sharp5", "alt_b9", "alt_sharp9", "alt_sharp11", "alt_b11")
FLAGS = ("is_no_chord", "has_6", *EXTENDED, *ALTERED, "is_sus2", "is_sus4")
PLAIN = {"maj": "maj", "min": "min", "dim": "dim", "aug": "aug"}
WITH_SIXTH = {"maj": "maj6", "min": "min6"}
WITH_SEVENTH = {
    ("maj", "dom"): "7",
    ("maj", "maj"): "maj7",
    ("min", "min"): "min7",
    ("min", "maj"): "minmaj7",
    ("dim", "dim"): "dim7",
}
OVERLAP = 0.001  # rounding of the published times
PEDAL, DOWN = 64, 64  # controller number; values from 64 on mean a pressed pedal


def rows(text, columns, name):
    """Rows of a comma-separated table that has at least these columns."""
    if len(text) > MAXIMUM_BYTES:
        raise ValueError(f"{name}: larger than any annotation file")
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in columns if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{name}: columns missing: {', '.join(missing)}")
    return list(reader)


def chord(row):
    """'N', 'X' or 'root:type' of one row of chords.csv. The bass is dropped."""
    for flag in FLAGS:
        if row[flag] not in ("True", "False"):
            raise ValueError(f"{flag} is {row[flag]!r}")
    on = {flag for flag in FLAGS if row[flag] == "True"}
    triad, seventh = row["triad"], row["seventh"]
    if "is_no_chord" in on:
        return NO_CHORD
    if (triad, seventh) == ("dim", "min") and on == {"alt_b5"}:
        quality = "hdim7"  # the table writes half-diminished chords as min7 with a flat fifth
    elif on - {"has_6", "is_sus2", "is_sus4"}:
        quality = None
    elif seventh != "none":
        quality = None if on else WITH_SEVENTH.get((triad, seventh))
    elif on:
        sus = {("is_sus4",): "sus4", ("is_sus2",): "sus2"}.get(tuple(on))
        quality = WITH_SIXTH.get(triad) if on == {"has_6"} else sus
    else:
        quality = PLAIN.get(triad)
    if quality is None:
        return IGNORED
    label = f"{row['root']}:{quality}"
    if encode(label) <= 0:
        raise ValueError("not a chord root: " + repr(row["root"]))
    return label


def read_chords(text, name="chords.csv"):
    """[(start, end, label)] in time order.

    Two songs list a few chords out of order, and some last chords have no length; those are sorted
    and dropped. Chords that lie over each other are an error.
    """
    needed = ("start_time", "end_time", "root", "triad", "seventh", *FLAGS)
    found = []
    for row in rows(text, needed, name):
        start, end = number(row["start_time"], name), number(row["end_time"], name)
        if end < start:
            raise ValueError(f"{name}: a chord ends before it starts")
        if end > start:
            found.append((start, end, chord(row)))
    found.sort(key=lambda item: item[:2])
    if not found:
        raise ValueError(f"{name}: no chord")
    if any(b[0] < a[1] - OVERLAP for a, b in zip(found, found[1:])):
        raise ValueError(f"{name}: chords lie over each other")
    return found


def read_sections(text, name="sections.csv"):
    """[(start, end, 'tune', 'solo' or 'other', soloist)]."""
    result = []
    for row in rows(text, ("start_time", "end_time", "is_head", "is_solo", "soloist"), name):
        part = "solo" if row["is_solo"] == "True" else "tune" if row["is_head"] == "True" else ""
        start, end = number(row["start_time"], name), number(row["end_time"], name)
        result.append((start, end, part or "other", row["soloist"]))
    return result


def section_of(sections, time):
    """What is played at `time`: tune, solo, piano solo or other."""
    for start, end, part, soloist in sections:
        if start <= time < end:
            return "piano solo" if part == "solo" and soloist == "piano" else part
    return "other"


def silent_piano(chords, notes):
    """The same chords, X where no piano note sounds at any moment of the chord."""
    result = []
    for start, end, label in chords:
        heard = any(a < end and b > start for a, b, *_ in notes)
        result.append((start, end, label if heard or label == NO_CHORD else IGNORED))
    return result


# Piano MIDI ----------------------------------------------------------------------------------


def _events(data, name):
    """[(tick, order, kind, channel, first byte, second byte)] and [(tick, tempo)] of all tracks."""
    if len(data) < 14 or data[:4] != b"MThd" or int.from_bytes(data[4:8], "big") != 6:
        raise ValueError(f"{name}: not a Standard MIDI File")
    form, tracks, division = struct.unpack(">HHH", data[8:14])
    if form not in (0, 1) or not 0 < tracks <= MAXIMUM_TRACKS or not 0 < division < 0x8000:
        raise ValueError(f"{name}: unsupported MIDI header")
    events, tempos, position = [], [(0, 500000)], 14
    for _ in range(tracks):
        if data[position : position + 4] != b"MTrk":
            raise ValueError(f"{name}: missing track")
        end = position + 8 + int.from_bytes(data[position + 4 : position + 8], "big")
        if end > len(data):
            raise ValueError(f"{name}: incomplete track")
        cursor, tick, status, position = position + 8, 0, None, end
        while cursor < end:
            delta, cursor = midi._varlen(data, cursor)
            tick += delta
            if data[cursor] & 0x80:
                status, cursor = data[cursor], cursor + 1
            elif status is None:
                raise ValueError(f"{name}: running status without a status byte")
            if status in (0xFF, 0xF0, 0xF7):
                kind = data[cursor] if status == 0xFF else None
                size, cursor = midi._varlen(data, cursor + (status == 0xFF))
                if kind == 0x51 and size == 3:
                    tempos.append((tick, int.from_bytes(data[cursor : cursor + 3], "big")))
                cursor, status = cursor + size, None
                continue
            kind, channel = status & 0xF0, status & 0x0F
            width = 1 if kind in (0xC0, 0xD0) else 2
            first, second = data[cursor], data[cursor + 1] if width == 2 else 0
            cursor += width
            if kind in (0x80, 0x90) or (kind == 0xB0 and first == PEDAL):
                events.append((tick, len(events), kind, channel, first, second))
    # Of two tempos at one tick the later one counts, so the order of the file must stay.
    return sorted(events), sorted(tempos, key=lambda item: item[0]), division


def read_piano(data, name="piano.mid"):
    """[(start_s, end_s, pitch, key strength)] in time order, held by the pedal as well.

    A note ends when its key is up and the pedal is up, or when the same key is struck again.
    """
    if len(data) > MAXIMUM_BYTES:
        raise ValueError(f"{name}: larger than any MIDI file")
    try:
        events, tempos, division = _events(data, name)
    except IndexError as error:
        raise ValueError(f"{name}: broken MIDI data") from error
    seconds = midi._clock(tempos, division)
    sounding, held, pedal, notes = {}, defaultdict(set), defaultdict(bool), []

    def finish(channel, pitch, tick):
        started, strength = sounding.pop((channel, pitch))
        held[channel].discard(pitch)
        notes.append((float(seconds(started)), float(seconds(tick)), pitch, strength))

    last = events[-1][0] if events else 0
    for tick, _, kind, channel, first, second in events:
        if kind == 0xB0:
            pedal[channel] = second >= DOWN
            if not pedal[channel]:
                for pitch in sorted(held[channel]):
                    finish(channel, pitch, tick)
        elif kind == 0x90 and second > 0:
            if (channel, first) in sounding:
                finish(channel, first, tick)
            sounding[channel, first] = (tick, second)
        elif (channel, first) in sounding:
            if pedal[channel]:
                held[channel].add(first)
            else:
                finish(channel, first, tick)
    for channel, pitch in sorted(sounding):
        finish(channel, pitch, last)
    notes = sorted(note for note in notes if note[1] > note[0])
    if not notes or any(p > 127 or b > MAXIMUM_SECONDS for _, b, p, _ in notes):
        raise ValueError(f"{name}: no notes, or a note out of range")
    return notes
