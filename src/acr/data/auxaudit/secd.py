"""SECD strict (Zenodo 22728050) metadata: names, notes, labels and the L1-L3 rules (v2)."""

import csv
from pathlib import Path
import re

from acr.data.auxaudit.jazznet import bass_degree
from acr.data.auxaudit.labels import TONES
from acr.data.auxaudit.progression import candidates

INSTRUMENTS = dict(cello="1", viola="2", violin2="3", violin1="4")
STEPS = dict(C=0, Cs=1, D=2, Ds=3, E=4, F=5, Fs=6, G=7, Gs=8, A=9, As=10, B=11)
# L1: the CSV quality words and the file-name qualities both map to the project vocabulary.
QUALITIES = {
    "major": "maj",
    "minor": "min",
    "diminished": "dim",
    "augmented": "aug",
    "7": "7",
    "maj7": "maj7",
    "min7": "min7",
    "m7b5": "hdim7",
}
NAMED = dict(QUALITIES, maj="maj", min="min", dim="dim", aug="aug")
NAME = re.compile(r"^([A-G]s?)(maj7|min7|m7b5|maj|min|dim|aug|7)_?(\d{6}(?:_\d{6})+)[oc]\.wav$")
INVERSIONS = ("root position", "first inversion", "second inversion", "third inversion")
NON_VIBRATO = "17"


def midi(pitch):
    """'Fs3' -> 54 (C4 = 60)."""
    return 12 * (int(pitch[-1]) + 1) + STEPS[pitch[:-1]]


def pitch_codes(guide):
    """Two-digit pitch code -> pitch name from SECD_Filename_Encoding_Guide.md."""
    section = guide.split("### Pitch Codes")[1].split("```")[1]
    return dict(re.findall(r"^(\d\d) = ([A-G]s?\d)\s*$", section, re.M))


def same_notes_as_another(root, quality, notes):
    """L2: the lowest note is the root of another vocabulary chord with the same pitch classes."""
    label = frozenset((root + tone) % 12 for tone in TONES[quality])
    lowest = min(notes) % 12
    return any(r == lowest and (r, q) != (root, quality) for r, q in candidates(label))


def parse_row(row, folder, codes):
    """One metadata CSV row as a clip record; `disagreements` lists every L3 conflict."""
    pitches = {
        k.removesuffix("_pitch"): v
        for k, v in row.items()
        if k.endswith("_pitch") and k != "root_pitch"
    }
    notes = [midi(v) for v in pitches.values()]
    root, quality = STEPS[row["root_pitch"]], QUALITIES[row["quality"]]
    problems, techniques = [], set()
    match = NAME.match(row["chord_filename"])
    if match is None:
        problems.append("file name")
    else:
        parts = match[3].split("_")
        named = {part[0]: codes.get(part[1:3]) for part in parts}
        techniques = {part[4:] for part in parts}
        if named != {INSTRUMENTS[k]: v for k, v in pitches.items()} or len(parts) != len(notes):
            problems.append("file-name pitch codes")
        if STEPS[match[1]] != root or NAMED[match[2]] != quality:
            problems.append("file-name root or quality")
        if row["chord_name"] != match[1] + match[2]:
            problems.append("chord_name")
    label_set = frozenset((root + tone) % 12 for tone in TONES[quality])
    if frozenset(n % 12 for n in notes) != label_set:
        problems.append("notes against root and quality")
    interval = (min(notes) - root) % 12
    inversion = TONES[quality].index(interval) if interval in TONES[quality] else None
    degree = bass_degree(quality, inversion) if inversion else ""
    name = row["root_pitch"].replace("s", "#")
    return dict(
        clip=f"{folder}/{row['chord_filename']}",
        label=f"{name}:{quality}" + (f"/{degree}" if degree else ""),
        root=name,
        quality=quality,
        inversion=inversion,
        inversion_word_agrees=INVERSIONS.index(row["inversion"]) == inversion,
        notes=sorted(notes),
        ambiguous=same_notes_as_another(root, quality, notes),
        disagreements=problems,
        shortest_note=min(float(v) for k, v in row.items() if k.endswith("audible_duration")),
        sources=sorted(
            # violin2 samples are pitch-shifted copies of the violin samples (README).
            Path(v).name.replace("violin2_", "violin_")
            for k, v in row.items()
            if k.endswith("_file")
        ),
        non_vibrato=NON_VIBRATO in techniques,
    )


def read_metadata(folders, codes):
    """Every clip record of the authoritative `*_metadata.zip` CSVs (unpacked folders)."""
    clips = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*.csv")):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    clip = parse_row(row, path.stem, codes)
                    if clip["clip"] in clips:
                        raise ValueError("Duplicate SECD metadata row: " + clip["clip"])
                    clips[clip["clip"]] = clip
    return clips


def is_junk(name):
    """macOS resource forks and Finder files inside the audio ZIPs are not audio."""
    parts = Path(name).parts
    return "__MACOSX" in parts or parts[-1].startswith("._") or parts[-1] == ".DS_Store"


def rule(clip):
    """First whole-clip rule that turns the clip into X, or '' (L3 before L2)."""
    if clip["disagreements"]:
        return "L3"
    return "L2" if clip["ambiguous"] else ""
