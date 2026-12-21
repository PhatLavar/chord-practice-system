"""Guitar-TECHS (Zenodo 14963133) chord files: naming, MIDI chord windows, declared roots."""

import re

from acr.data.auxaudit.labels import TONES
from acr.data.auxaudit.jazznet import DEGREES

NAME = re.compile(r"^(?:midi|directinput|micamp|ego|exo)_((?:Set\d|Drop\d))_([A-Za-z0-9]+)$")
CAPTURES = ("directinput", "micamp", "ego", "exo")
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def parse_stem(stem):
    """'micamp_Set1_m7b5' -> ('Set1', 'm7b5')."""
    match = NAME.match(stem)
    if not match:
        raise ValueError("Unexpected Guitar-TECHS name: " + stem)
    return match.group(1), match.group(2)


def chord_windows(notes, span, lead):
    """Group notes by onset into windows [k*span - lead, (k+1)*span - lead).

    Returns {k: (first note-on, last note-off, notes)}; the label extent of chord k is
    first string note-on -> end of its last note.
    """
    windows = {}
    for note in notes:
        k = int((note[0] + lead) // span)
        windows.setdefault(k, []).append(note)
    return {
        k: (min(n[0] for n in group), max(n[1] for n in group), group)
        for k, group in sorted(windows.items())
    }


def fitting_roots(quality, sounding):
    """Roots r whose `quality` template equals the sounding pitch-class set."""
    return [r for r in range(12) if frozenset((r + t) % 12 for t in TONES[quality]) == sounding]


def anchored_roots(quality, soundings):
    """Chromatic-ascending roots (S5): root_k = root_a + (k - a) for the first chord a whose
    MIDI fits the named quality at exactly one root. None when no chord anchors the file."""
    for anchor, sounding in enumerate(soundings):
        roots = fitting_roots(quality, sounding)
        if len(roots) == 1:
            return [(roots[0] + k - anchor) % 12 for k in range(len(soundings))], anchor
    return None, None


def harte(root, quality, bass_pitch=None):
    """Harte label; bass degree only when the lowest note is a chord tone other than the root."""
    label = f"{NOTES[root]}:{quality}"
    if bass_pitch is None:
        return label
    interval = (bass_pitch - root) % 12
    if interval == 0 or interval not in TONES[quality]:
        return label
    degree = "bb7" if quality == "dim7" and interval == 9 else DEGREES[interval]
    return label + "/" + degree
