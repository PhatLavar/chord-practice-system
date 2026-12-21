"""A6 leakage references: exact SHA-256 of every local GuitarSet and SWD recording."""

import hashlib
from pathlib import Path
import zipfile

GUITARSET = "data/raw/guitarset/audio_mono-mic.zip"
SWD = "data/raw/swd/Schubert_Winterreise_Dataset_v2-1.zip"


def reference_hashes(root="."):
    """sha256 -> 'corpus:member' for every wav in the local GuitarSet mic archive (all players,
    incl. protected 04) and in the SWD archive (raw audio and extra material)."""
    root = Path(root)
    result, counts = {}, {}
    for corpus, archive in (("guitarset", GUITARSET), ("swd", SWD)):
        with zipfile.ZipFile(root / archive) as source:
            names = [n for n in source.namelist() if n.lower().endswith(".wav")]
            for name in names:
                result[hashlib.sha256(source.read(name)).hexdigest()] = f"{corpus}:{name}"
        counts[corpus] = len(names)
    return result, counts


def leakage(hashes, references):
    """hashes: unit id -> sha256. Returns matches against references and within-set duplicates."""
    matches = {uid: references[h] for uid, h in sorted(hashes.items()) if h in references}
    seen = {}
    for uid, h in sorted(hashes.items()):
        seen.setdefault(h, []).append(uid)
    duplicates = [ids for ids in seen.values() if len(ids) > 1]
    return dict(reference_matches=matches, within_duplicates=duplicates)
