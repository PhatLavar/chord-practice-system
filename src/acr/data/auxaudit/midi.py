"""Minimal Standard MIDI File reader (no third-party dependency) and sounding pitch classes."""

import numpy as np


def _varlen(data, position):
    value = 0
    while True:
        byte = data[position]
        position += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, position


def parse(data):
    """Notes as (start_s, end_s, pitch, channel, track) with tempo-map seconds.

    Handles format 0/1, running status, SysEx and meta events; tempo changes in any track
    apply globally (format 1 convention). Unmatched note-ons end at the last event time.
    """
    if data[:4] != b"MThd":
        raise ValueError("Not a Standard MIDI File")
    length = int.from_bytes(data[4:8], "big")
    _, tracks, division = (int.from_bytes(data[8 + 2 * i : 10 + 2 * i], "big") for i in range(3))
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    position = 8 + length
    events, tempos = [], [(0, 500000)]
    for track in range(tracks):
        while data[position : position + 4] != b"MTrk":
            if position + 8 > len(data):
                raise ValueError("Missing MTrk chunk")
            position += 8 + int.from_bytes(data[position + 4 : position + 8], "big")
        size = int.from_bytes(data[position + 4 : position + 8], "big")
        cursor, end = position + 8, position + 8 + size
        position = end
        tick, status = 0, None
        while cursor < end:
            delta, cursor = _varlen(data, cursor)
            tick += delta
            byte = data[cursor]
            if byte & 0x80:
                status = byte
                cursor += 1
            elif status is None:
                raise ValueError("Running status without a status byte")
            if status == 0xFF:
                kind = data[cursor]
                size_, cursor = _varlen(data, cursor + 1)
                if kind == 0x51 and size_ == 3:
                    tempos.append((tick, int.from_bytes(data[cursor : cursor + 3], "big")))
                cursor += size_
                status = None
                if kind == 0x2F:
                    break
                continue
            if status in (0xF0, 0xF7):
                size_, cursor = _varlen(data, cursor)
                cursor += size_
                status = None
                continue
            kind, channel = status & 0xF0, status & 0x0F
            width = 1 if kind in (0xC0, 0xD0) else 2
            values = data[cursor : cursor + width]
            cursor += width
            if kind in (0x80, 0x90):
                velocity = values[1]
                events.append((tick, kind == 0x90 and velocity > 0, values[0], channel, track))
    tempos.sort(key=lambda item: item[0])
    seconds = _clock(tempos, division)
    notes, open_notes, last = [], {}, 0
    for tick, on, pitch, channel, track in sorted(events, key=lambda e: (e[0], e[1])):
        last = max(last, tick)
        key = (pitch, channel, track)
        if on:
            open_notes.setdefault(key, []).append(tick)
        elif open_notes.get(key):
            start = open_notes[key].pop(0)
            notes.append((seconds(start), seconds(tick), pitch, channel, track))
    for (pitch, channel, track), starts in open_notes.items():
        for start in starts:
            notes.append((seconds(start), seconds(last), pitch, channel, track))
    notes.sort()
    return notes


def _clock(tempos, division):
    ticks = [t for t, _ in tempos]
    offsets, total = [], 0.0
    for index, (tick, tempo) in enumerate(tempos):
        if index:
            previous_tick, previous_tempo = tempos[index - 1]
            total += (tick - previous_tick) * previous_tempo / 1e6 / division
        offsets.append(total)

    def seconds(tick):
        index = int(np.searchsorted(ticks, tick, side="right")) - 1
        return offsets[index] + (tick - ticks[index]) * tempos[index][1] / 1e6 / division

    return seconds


def coverage_grid(notes, duration, resolution=0.01, exclude=lambda note: False):
    """Boolean [12, frames] pitch-class activity on a fixed grid (union over notes)."""
    frames = int(np.ceil(duration / resolution)) + 1
    grid = np.zeros((12, frames), dtype=bool)
    for note in notes:
        if exclude(note):
            continue
        onset, offset, pitch = note[0], note[1], note[2]
        lo, hi = int(round(onset / resolution)), int(round(offset / resolution))
        grid[pitch % 12, lo : min(hi, frames)] = True
    return grid


def grid_classes(grid, start, end, fraction=0.5, resolution=0.01):
    """Pitch classes active on >= `fraction` of the grid frames inside [start, end)."""
    lo, hi = int(round(start / resolution)), int(round(end / resolution))
    hi = min(hi, grid.shape[1])
    if hi <= lo:
        return frozenset()
    share = grid[:, lo:hi].mean(axis=1)
    # fraction 0 means "any active frame" (diagnostic only).
    active = share > 0 if fraction <= 0 else share >= fraction - 1e-9
    return frozenset(int(pc) for pc in np.flatnonzero(active))


def sounding_classes(notes, start, end, fraction=0.5):
    """Pitch classes whose union of notes covers >= `fraction` of [start, end)."""
    span = end - start
    if span <= 0:
        return frozenset()
    covered = {}
    for onset, offset, pitch, *_ in notes:
        lo, hi = max(onset, start), min(offset, end)
        if hi > lo:
            covered.setdefault(pitch % 12, []).append((lo, hi))
    result = set()
    for pc, intervals in covered.items():
        total, cursor = 0.0, start
        for lo, hi in sorted(intervals):
            lo = max(lo, cursor)
            if hi > lo:
                total += hi - lo
                cursor = hi
        if total >= fraction * span - 1e-9:
            result.add(pc)
    return frozenset(result)
