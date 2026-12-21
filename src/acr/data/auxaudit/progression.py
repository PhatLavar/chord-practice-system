"""AUX-AUDIT-v1.1 jazznet progression labels from the shipped MIDI (J1 clusters, J2 templates).

J1: note-ons are grouped into clusters; a new cluster starts more than `gap` s after the
start of the previous cluster. Chord k spans [t_k, t_{k+1}); the last chord ends at the last
note-off of its own notes.
J2: label = the 14-quality template equal to the pitch classes sounding >= 50% of the chord
span; no match -> X. Ties (several templates) follow D3 option (b) "agree": the candidate whose
root is the bass (lowest note of the chord's cluster), but only when that bass equals the
numeral root; otherwise X (numerals veto, never assign).
"""

from acr.data.auxaudit.guitar_techs import harte
from acr.data.auxaudit.labels import TONES, root_pitch
from acr.data.auxaudit.midi import sounding_classes

# Protocol J2 numeral roots (semitones above the key); read case-insensitively after a
# trailing '7' is removed, so 'i' = 'I' = 0, 'IV7' = 'IV' = 5 and 'VI7' = 'VI' = 9.
NUMERAL_ROOTS = {
    "i": 0,
    "#i": 1,
    "i#": 1,
    "triv": 1,
    "ii": 2,
    "ii#": 3,
    "iii": 4,
    "iv": 5,
    "v": 7,
    "v#": 8,
    "vi": 9,
}


def numerals(mode):
    """'I-VI-ii-V-maj' -> ['I', 'VI', 'ii', 'V'] (v1 rule: strip -maj/-min, split on '-')."""
    return mode.removesuffix("-maj").removesuffix("-min").split("-")


def numeral_root(token):
    """Semitones above the key for one numeral, or None when the protocol map lacks it."""
    return NUMERAL_ROOTS.get(token.removesuffix("7").lower())


def clusters(notes, gap=0.05):
    """[(t_k, [notes])] with a new cluster when an onset is > gap after the cluster start."""
    result = []
    for note in sorted(notes, key=lambda n: (n[0], n[2])):
        if result and note[0] - result[-1][0] <= gap + 1e-9:
            result[-1][1].append(note)
        else:
            result.append((note[0], [note]))
    return result


def chord_spans(notes, gap=0.05):
    """[(start, end, cluster notes)] per J1 chord."""
    groups = clusters(notes, gap)
    spans = []
    for index, (start, group) in enumerate(groups):
        if index + 1 < len(groups):
            end = groups[index + 1][0]
        else:
            end = max(n[1] for n in group)
        spans.append((start, end, group))
    return spans


def candidates(sounding):
    """Every (root, quality) whose template equals the sounding pitch-class set."""
    result = []
    for quality, tones in TONES.items():
        for root in range(12):
            if frozenset((root + t) % 12 for t in tones) == sounding:
                result.append((root, quality))
    return result


def resolve(sounding, bass_pitch, numeral):
    """(root, quality, rule) or (None, None, rule) per J2 with D3 option (b).

    `numeral`: semitones of the numeral root as a pitch class (key root already added), or
    None when the numeral is not in the protocol map.
    """
    found = candidates(sounding)
    if not found:
        return None, None, "no-template"
    if len(found) == 1:
        return found[0][0], found[0][1], "unique"
    bass = bass_pitch % 12
    by_bass = [c for c in found if c[0] == bass]
    if len(by_bass) != 1:
        return None, None, "tie-bass-not-candidate"
    if numeral is None or bass != numeral:
        return None, None, "tie-numeral-veto"
    return by_bass[0][0], by_bass[0][1], "tie-bass-agrees"


def label_clip(notes, key, mode, fraction=0.5, gap=0.05):
    """J1 + J2 for one progression clip.

    Returns dict(count_ok, clusters, numerals, spans=[dict(start, end, label, rule, ...)]).
    A clip whose cluster count differs from its numeral count is X as a whole (count_ok False).
    """
    tokens = numerals(mode)
    spans = chord_spans(notes, gap)
    if len(spans) != len(tokens):
        return dict(count_ok=False, clusters=len(spans), numerals=len(tokens), spans=[])
    key_pc = root_pitch(key)
    rows = []
    for (start, end, group), token in zip(spans, tokens):
        offset = numeral_root(token)
        numeral = None if offset is None else (key_pc + offset) % 12
        sounding = sounding_classes(notes, start, end, fraction)
        bass = min(n[2] for n in group)
        root, quality, rule = resolve(sounding, bass, numeral)
        label = "X" if root is None else harte(root, quality, bass)
        rows.append(
            dict(
                start=start,
                end=end,
                label=label,
                rule=rule,
                numeral=token,
                numeral_pc=numeral,
                root=root,
                quality=quality,
                relative=None if root is None else (root - key_pc) % 12,
            )
        )
    return dict(count_ok=True, clusters=len(spans), numerals=len(tokens), spans=rows)
