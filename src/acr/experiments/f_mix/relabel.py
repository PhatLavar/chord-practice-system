"""F-MIX-v1 check 4: BPSD's frame labels from the published tables, read a second time.

Independent on purpose: no project code is imported here, so a mistake in the audit's reader or in
the shared vocabulary cannot repeat itself unseen. Everything below follows the written rules only.
Audio is never opened: where inserted silence lies in the sound is handed in from the audit's
receipt.
"""

import re
import zipfile

import numpy as np

HOP = 4096  # samples per frame of F
RATE = 44100
IGNORED = -100
TYPES = "maj min dim aug sus2 sus4 maj6 min6 7 min7 maj7 minmaj7 hdim7 dim7".split()
NOT_LEARNED = "maj7"
LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CHORD = re.compile(r"([A-G])([#b]*):([^/]+)(?:/.+)?")
SPELLED = re.compile(r"\([b#]*\d+(, *[b#]*\d+)*\)")
# Work and measure whose score notes are missing.
MEASURE = ("Beethoven_Op002No3-01", 322)


def number_of(label):
    """1 to 168 for a root and one of 14 types, -100 for maj7 and for chords spelled by notes."""
    found = CHORD.fullmatch(label)
    if not found:
        raise ValueError("Not a chord label: " + repr(label))
    letter, signs, kind = found.groups()
    if SPELLED.fullmatch(kind) or kind == NOT_LEARNED:
        return IGNORED
    if kind not in TYPES:
        raise ValueError("Unknown chord type: " + repr(label))
    root = (LETTERS[letter] + signs.count("#") - signs.count("b")) % 12
    return 1 + 14 * root + TYPES.index(kind)


def rows(raw):
    """[{column: text}] of a semicolon-separated table."""
    lines = [line.split(";") for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    return [dict(zip(lines[0], line)) for line in lines[1:]]


class Tables:
    """The published tables of one recording, straight from the closed ZIP."""

    def __init__(self, archive):
        self.archive = zipfile.ZipFile(archive)
        self.names = {name.split("2_Annotations/")[-1]: name for name in self.archive.namelist()}

    def close(self):
        self.archive.close()

    def read(self, table, recording):
        """None when the recording has no such table."""
        name = self.names.get(f"ann_audio_{table}/{recording}.csv")
        return None if name is None else rows(self.archive.read(name))

    def unlabelled(self, recording, heard):
        """[(start, end)] that never carry a label: inserted silence and the empty measure.

        heard: {recording: (start, end)} of silence as the audit found it in the audio. The longer
        of it and the listed length counts.
        """
        spans, shift = [], 0.0
        for row in self.read("modifications", recording) or []:
            kind = row["modification"]
            if kind == "silence":
                start, length = float(row["insert_point"]) + shift, float(row["silence_duration"])
                low, high = heard[recording]
                spans.append((min(start, low), max(start + length, high)))
            else:
                sign = {"copy": 1, "cut": -1}[kind]
                length = float(row["end"]) - float(row["start"])
                length *= sign
            shift += length
        work, measure = MEASURE
        if recording.startswith(work + "_"):
            times = {float(r["measure"]): float(r["time"]) for r in self.read("measure", recording)}
            spans.append((times[measure], times[measure + 1]))
        return spans

    def frame_labels(self, recording, seconds, chroma, heard):
        """Label of every frame by the time it starts, one frame after the other.

        seconds: length of the audio. chroma: F's frames, frames x 24. A chord on a frame whose 24
        values are all 0 is ignored. Where two rows overlap by a rounding step, the later counts.
        """
        chords = [
            (float(row["start"]), float(row["end"]), number_of(row["shorthand"]))
            for row in self.read("chord", recording)
        ]
        spans, result, current = self.unlabelled(recording, heard), [], -1
        for index, frame in enumerate(chroma):
            start = index * HOP / RATE
            while current + 1 < len(chords) and chords[current + 1][0] <= start:
                current += 1
            label = IGNORED
            if current >= 0 and start < min(chords[current][1], seconds) and np.any(frame):
                label = chords[current][2]
            if any(low <= start < high for low, high in spans):
                label = IGNORED
            result.append(label)
        return np.array(result, dtype=np.int64)
