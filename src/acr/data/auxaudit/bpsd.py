"""BPSD v3's published tables (Zenodo 25488518): chords, notes, measures and audio changes.

Column names and the way silence was inserted were looked up in the authors' scripts
(github.com/groupmm/BPSD_scripts, no licence given; nothing is copied). The files are downloads and
are treated as untrusted.
"""

import csv
import io

import numpy as np

from acr.data.auxaudit.rwc import MAXIMUM_BYTES, number
from acr.vocabulary import encode

IGNORED = "X"
TIE = 0.0015  # times are written with three decimals


def rows(text, columns, name):
    if len(text) > MAXIMUM_BYTES:
        raise ValueError(f"{name}: larger than any annotation file")
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    missing = [c for c in columns if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{name}: columns missing: {', '.join(missing)}")
    return list(reader)


def chord(shorthand):
    """'X' or 'root:type'. The bass is dropped; chords spelled by their notes have no type."""
    label = shorthand.split("/")[0]
    if ":" not in label:
        raise ValueError("not a chord label: " + repr(shorthand))
    if "(" in label:
        return IGNORED
    try:
        value = encode(label)
    except (KeyError, IndexError) as error:
        raise ValueError("not a chord label: " + repr(shorthand)) from error
    return label if value > 0 else IGNORED


def read_chords(text, name="chords"):
    """[(start, end, label)] in time order without overlap."""
    result = []
    for row in rows(text, ("start", "end", "shorthand"), name):
        start, end = number(row["start"], name), number(row["end"], name)
        if end < start or (result and start < result[-1][1] - TIE):
            raise ValueError(f"{name}: chords are not in order")
        if end > start:
            result.append((start, end, chord(row["shorthand"])))
    if not result:
        raise ValueError(f"{name}: no chord")
    return result


def read_notes(text, name="notes"):
    """[(start, end, pitch)] of the score, placed in the recording by the authors' alignment."""
    result = []
    for row in rows(text, ("start", "end", "pitch"), name):
        start, end = number(row["start"], name), number(row["end"], name)
        pitch = float(row["pitch"])
        if not pitch.is_integer() or not 0 <= pitch <= 127:
            raise ValueError(f"{name}: not a pitch: {row['pitch']}")
        if end > start:
            result.append((start, end, int(pitch)))
    if not result:
        raise ValueError(f"{name}: no note")
    return sorted(result)


def read_measures(text, name="measures"):
    """{measure number: time in seconds}."""
    result = {}
    for row in rows(text, ("time", "measure"), name):
        measure = float(row["measure"])
        if measure in result:
            raise ValueError(f"{name}: measure {measure:g} is listed twice")
        result[measure] = number(row["time"], name)
    return result


def measure_span(measures, wanted):
    """(start, end) of one measure; a missing one is an error."""
    if wanted not in measures or wanted + 1 not in measures:
        raise ValueError(f"measure {wanted} or the one after it is not listed")
    return measures[wanted], measures[wanted + 1]


def read_changes(text, name="modifications"):
    """(silences as [(place in the final recording, listed seconds)], seconds of copied passages).

    The authors apply the rows one after another; every row moves the places of the later ones.
    """
    silences, copied, moved = [], 0.0, 0.0
    for row in rows(text, ("modification", "start", "end"), name):
        kind = row["modification"]
        if kind == "silence":
            place = number(row["insert_point"], name) + moved
            listed = number(row["silence_duration"], name)
            silences.append((place, listed))
            moved += listed
        elif kind in ("copy", "cut"):
            seconds = number(row["end"], name) - number(row["start"], name)
            copied += seconds if kind == "copy" else 0.0
            moved += seconds if kind == "copy" else -seconds
        else:
            raise ValueError(f"{name}: unknown change {kind!r}")
    return silences, copied


def zero_run(samples, rate, place, reach=0.1):
    """(start, end) in seconds of the samples that are exactly zero around `place`, or None.

    The authors insert zeros. The longest run that begins within `reach` seconds of `place` counts.
    """
    lo, hi = (round(max(place + d, 0.0) * rate) for d in (-reach, reach))
    zero = np.asarray(samples).reshape(len(samples), -1).any(axis=1) == 0
    edges = np.flatnonzero(np.diff(np.r_[False, zero, False].astype(np.int8)))
    best = None
    for start, end in zip(edges[::2], edges[1::2]):
        near = lo <= start <= hi or start <= round(place * rate) < end
        if near and (best is None or end - start > best[1] - best[0]):
            best = int(start), int(end)
    return None if best is None else (best[0] / rate, best[1] / rate)


def without(segments, spans):
    """The same segments with X inside every (start, end) of `spans`."""
    result = list(segments)
    for lo, hi in spans:
        cut = []
        for start, end, label in result:
            parts = [(start, min(end, lo), label), (max(start, lo), min(end, hi), IGNORED)]
            parts.append((max(start, hi), end, label))
            cut += [part for part in parts if part[1] > part[0]] if end > lo and start < hi else []
            if not (end > lo and start < hi):
                cut.append((start, end, label))
        result = cut
    return result
