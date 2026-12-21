"""A3/A4: label vocabulary accounting and label-versus-MIDI content classes."""

from collections import defaultdict

from acr.vocabulary import COMPONENTS, PITCH, encode, mapping

# Harte chord tones (semitones above the root) for the 14 project qualities.
TONES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "minmaj7": (0, 3, 7, 11),
    "hdim7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}
CLASSES = ("exact", "superset", "missing", "disjoint")
# Sustained 6, b7 or 7 above the root of a maj/min label (A4 hidden-extension mask trigger).
HIDDEN = (9, 10, 11)


def root_pitch(name):
    return (PITCH[name[0]] + name.count("#") - name.count("b")) % 12


def chord_set(harte):
    """Pitch-class set of a Harte label (bass note ignored), or None for N/X/OOV."""
    quality, root, _, _ = mapping(harte)
    if quality not in COMPONENTS:
        return None
    return frozenset((root + t) % 12 for t in TONES[quality])


def content_class(label, sounding):
    """exact / superset (label strictly inside MIDI) / missing (overlap) / disjoint."""
    if label == sounding:
        return "exact"
    if label < sounding:
        return "superset"
    if label & sounding:
        return "missing"
    return "disjoint"


def hidden_extension(harte, sounding):
    """True when a maj/min label's segment sustains its 6, b7 or 7."""
    quality, root, _, _ = mapping(harte)
    if quality not in ("maj", "min"):
        return False
    return any((root + t) % 12 in sounding for t in HIDDEN)


def account(segments):
    """Seconds per raw symbol, per encoded quality and per N/X/OOV.

    `segments`: iterable of (raw, harte, start, end). The bass note stays in `harte` (raw
    reference) and is collapsed only by `encode`/`mapping` (training target).
    """
    raw = defaultdict(float)
    qualities = defaultdict(float)
    totals = dict(N=0.0, X=0.0, OOV=0.0, encodable=0.0, inverted=0.0)
    conversions = {}
    for symbol, harte, start, end in segments:
        seconds = end - start
        if seconds < 0:
            raise ValueError("Negative segment duration")
        raw[symbol] += seconds
        conversions[symbol] = harte
        if harte in ("N", "X"):
            totals[harte] += seconds
            continue
        if encode(harte) < 0:
            totals["OOV"] += seconds
            continue
        totals["encodable"] += seconds
        qualities[mapping(harte)[0]] += seconds
        if "/" in harte:
            totals["inverted"] += seconds
    return dict(
        raw_seconds=dict(sorted(raw.items())),
        conversion=dict(sorted(conversions.items())),
        quality_seconds=dict(sorted(qualities.items())),
        totals=totals,
        encodable_hours=totals["encodable"] / 3600,
    )


def content_summary(rows):
    """rows: (harte, seconds, class, hidden) -> seconds per class and hidden-extension rate."""
    seconds = dict.fromkeys(CLASSES, 0.0)
    majmin = hidden = 0.0
    for harte, duration, kind, has_hidden in rows:
        seconds[kind] += duration
        if mapping(harte)[0] in ("maj", "min"):
            majmin += duration
            hidden += duration * bool(has_hidden)
    labelled = sum(seconds.values())
    return dict(
        labelled_seconds=labelled,
        class_seconds=seconds,
        exact_plus_superset_fraction=(
            (seconds["exact"] + seconds["superset"]) / labelled if labelled else None
        ),
        majmin_seconds=majmin,
        hidden_extension_seconds=hidden,
        hidden_extension_rate=hidden / majmin if majmin else None,
    )
