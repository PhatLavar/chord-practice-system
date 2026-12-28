"""F-RWC-v1 check 4: RWC-Pop's frame labels from the published CSVs, read a second time.

Independent on purpose: no project code is imported here, so a mistake in the audit's reader or in
the shared vocabulary cannot repeat itself unseen. Everything below follows the written rules only.
"""

from pathlib import Path
import re

import numpy as np

HOP = 4096  # samples per frame of F
RATE = 44100
IGNORED = -100
TYPES = "maj min dim aug sus2 sus4 maj6 min6 7 min7 maj7 minmaj7 hdim7 dim7".split()
LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CHORD = re.compile(r"([A-G])([#b]*):([^/]+)(?:/.+)?")


def rows(path):
    """Fields of every line after the header of a semicolon-separated file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line]
    return lines[0].split(";"), [line.split(";") for line in lines[1:]]


def number_of(label):
    """0 for N, 1 to 168 for a root and one of 14 types, -100 for everything else."""
    if label == "N":
        return 0
    if label == "X":
        return IGNORED
    found = CHORD.fullmatch(label)
    if not found:
        raise ValueError("Not a chord label: " + repr(label))
    letter, signs, kind = found.groups()
    if kind not in TYPES:
        return IGNORED
    root = (LETTERS[letter] + signs.count("#") - signs.count("b")) % 12
    return 1 + 14 * root + TYPES.index(kind)


def lengths(metadata):
    """{song: seconds} of the Popular collection."""
    header, lines = rows(metadata)
    song, group, seconds = (header.index(name) for name in ("RWCID", "CollID", "duration"))
    return {line[song]: float(line[seconds]) for line in lines if line[group] == "P"}


def frame_labels(path, seconds, chroma):
    """Label of every frame by the time it starts, one frame after the other.

    chroma: F's frames, frames x 24. A chord on a frame whose 24 values are all 0 is ignored.
    """
    header, lines = rows(path)
    if header != ["t_start", "t_end", "chord"]:
        raise ValueError("Unexpected columns in " + Path(path).name)
    chords = [(float(a), min(float(b), seconds), number_of(name)) for a, b, name in lines]
    result, current = [], 0
    for index, frame in enumerate(chroma):
        start = index * HOP / RATE
        while current < len(chords) and chords[current][1] <= start:
            current += 1
        inside = current < len(chords) and chords[current][0] <= start
        label = chords[current][2] if inside else IGNORED
        if label > 0 and not np.any(frame):
            label = IGNORED
        result.append(label)
    return np.array(result, dtype=np.int64)
