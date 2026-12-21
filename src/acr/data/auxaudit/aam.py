"""AAM (Zenodo 5794629 v1.1.0) readers: ARFF beat/segment annotations and per-instrument MIDI."""

import csv
import io
import re

import numpy as np

ROLE_HEADINGS = {"Melody:": "melody", "Chords:": "chords", "Bass:": "bass"}
SYMBOL = re.compile(r"^([A-G][#b]?)(maj|min)$")


def read_arff(text):
    """Attribute names and data rows of an AAM ARFF file (the @DATA line may be missing)."""
    names, rows = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        upper = stripped.upper()
        if upper.startswith("@ATTRIBUTE"):
            names.append(re.match(r"@ATTRIBUTE\s+'([^']*)'", stripped, re.I).group(1))
        elif upper.startswith("@RELATION") or upper.startswith("@DATA"):
            continue
        else:
            row = next(csv.reader(io.StringIO(stripped), quotechar="'", skipinitialspace=True))
            if len(row) != len(names):
                raise ValueError(f"ARFF row has {len(row)} fields, expected {len(names)}")
            rows.append(row)
    return names, rows


def beats(text):
    """(start_s, raw chord symbol) per beat."""
    names, rows = read_arff(text)
    if names[0] != "Start time in seconds" or names[-1] != "Chord name":
        raise ValueError("Unexpected beatinfo schema: " + repr(names))
    return [(float(row[0]), row[-1]) for row in rows]


def song_end(text):
    """End time from the segments file ('end' mark)."""
    names, rows = read_arff(text)
    ends = [float(row[0]) for row in rows if row[1] == "end"]
    if len(ends) != 1:
        raise ValueError("Expected exactly one 'end' segment mark")
    return ends[0]


def clean_beats(rows, end, tolerance=0.002):
    """Resolve beat rows that run past the next song part (declared AAM reading rule).

    In some files a part lists more bars than it lasts, so the time column jumps back when the
    next part starts. Rows overrun by a later part are removed; where the overrun row and the
    later row at the same time (within `tolerance`) disagree, the beat becomes X (ambiguous,
    ignored, never N). Rows at or after the 'end' mark are dropped.
    """
    stack, overrun = [], []
    for time, symbol in rows:
        if stack and time < stack[-1][0] - 1e-6:
            while stack and stack[-1][0] >= time - tolerance:
                overrun.append(stack.pop())
        stack.append((time, symbol))
    kept = [(t, s) for t, s in stack if t < end - 1e-6]
    after_end = len(stack) - len(kept)
    times = np.array([t for t, _ in kept])
    agree = conflict = unmatched = 0
    for time, symbol in overrun:
        if time >= end - 1e-6:
            unmatched += 1
            continue
        index = int(np.argmin(np.abs(times - time))) if len(times) else -1
        if index < 0 or abs(times[index] - time) > tolerance:
            unmatched += 1
        elif kept[index][1] == symbol or kept[index][1] == "X":
            agree += kept[index][1] == symbol
            conflict += kept[index][1] == "X"
        else:
            kept[index] = (kept[index][0], "X")
            conflict += 1
    stats = dict(
        overrun_rows=len(overrun),
        overrun_agree=agree,
        overrun_conflict_to_x=conflict,
        overrun_unmatched_or_after_end=unmatched,
        rows_after_end_dropped=after_end,
    )
    return kept, stats


def chord_segments(beat_rows, end):
    """Merge consecutive identical beat labels into (raw, start, end) segments."""
    segments = []
    for index, (start, symbol) in enumerate(beat_rows):
        stop = beat_rows[index + 1][0] if index + 1 < len(beat_rows) else end
        if stop < start:
            raise ValueError("Beat times are not increasing")
        if segments and segments[-1][0] == symbol and abs(segments[-1][2] - start) < 1e-6:
            segments[-1] = (symbol, segments[-1][1], stop)
        else:
            segments.append((symbol, start, stop))
    return segments


def roles(instruments_text):
    """Instrument name -> melody/chords/bass/drums from info.zip instruments.txt."""
    result, role = {}, None
    for line in instruments_text.splitlines():
        stripped = line.strip()
        if stripped in ROLE_HEADINGS:
            role = ROLE_HEADINGS[stripped]
        elif stripped.startswith("+ "):
            name = stripped[2:].split("[")[0].strip()
            result[name] = "drums" if name == "Drums" else role
    return result


def to_harte(symbol, table):
    """Declared conversion: exact table entries first, then <root>maj/min; else OOV.

    'X' is the reader's own marker for conflicting overrun beats (see clean_beats).
    """
    if symbol == "X":
        return "X"
    if symbol in table:
        return table[symbol]
    match = SYMBOL.match(symbol)
    if match:
        return f"{match.group(1)}:{match.group(2)}"
    return "OOV:" + symbol


def song_ids(annotation_dirs):
    """Song ID -> (beatinfo path, segments path) across the unpacked annotation archives."""
    result = {}
    for folder in annotation_dirs:
        for path in sorted(folder.glob("*_beatinfo.arff")):
            sid = path.name.split("_")[0]
            segments = path.with_name(sid + "_segments.arff")
            if sid in result:
                raise ValueError("Song ID in two annotation archives: " + sid)
            result[sid] = (path, segments if segments.exists() else None)
    return result


def midi_files(midi_dirs):
    """Song ID -> {instrument: path}."""
    result = {}
    for folder in midi_dirs:
        for path in sorted(folder.glob("*.mid")):
            sid, _, instrument = path.stem.partition("_")
            result.setdefault(sid, {})[instrument] = path
    return result
