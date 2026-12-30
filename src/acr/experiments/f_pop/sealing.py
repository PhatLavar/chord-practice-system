"""F-POP-v1 check 13: one PRIVATE ZIP with RWC-Pop's cache as it was and POP909-CL's new one."""

import json
from pathlib import Path
import zipfile

from acr.common.hashing import sha256_file
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux.cache import seal
from acr.experiments.f_rwc.run import zip_problems

SOURCE = "pop909"
CACHE_NAMES = ("metadata.json", "songs.csv", "windows.json")
SEALED = (2026, 12, 30)
RIGHTS = (
    "PRIVATE and NON-COMMERCIAL: only for this study. Holds features and labels of RWC-Pop and of "
    "our own renders of POP909-CL, no RWC audio, no rendered audio and no MIDI, and ten short "
    "excerpts of AAM; keep the dataset private and keep ATTRIBUTION.txt with it."
)


def earlier_input(spec):
    """({member: bytes}, manifest) of F-MIX-v1's ZIP: RWC's four files, the excerpts, their chroma."""
    if sha256_file(spec["path"]) != spec["sha256"]:
        raise ValueError("F-MIX-v1's input ZIP differs from its pin")
    root = Path(spec["path"]).stem + "/"
    with zipfile.ZipFile(spec["path"]) as archive:
        found = {name.removeprefix(root): archive.read(name) for name in archive.namelist()}
    kept = {n: raw for n, raw in found.items() if n.startswith(("cache/rwc/", "probes/"))}
    return kept, json.loads(found["manifest.json"])


def write_cache(folder, plan, data, table, trial):
    """POP909-CL's cache in the form that F's training reads. Returns its metadata."""
    view = dict(plan, extra=dict(source=dict(name=SOURCE)))
    files = {name: pin["sha256"] for name, pin in plan[SOURCE]["files"].items()}
    return inputs.write_cache(folder, view, data, table, dict(rehearsal=trial, files=files))


def build(cache, plan, name, trial, draft):
    """(sealed ZIP, why it may not leave this PC)."""
    spec = plan[SOURCE]
    kept, head = earlier_input(spec["earlier_input"])
    attribution = spec["earlier_input"]["attribution"] + "\n\n" + spec["attribution"]
    members = dict(kept)
    members |= {f"cache/{SOURCE}/{p.name}": p.read_bytes() for p in sorted(Path(cache).iterdir())}
    members["ATTRIBUTION.txt"] = (attribution + "\n").encode()
    about = dict(
        name=name,
        protocol=plan["protocol"],
        rehearsal=trial,
        rights=RIGHTS,
        attribution=attribution,
        reference_tools=head["reference_tools"],
    )
    draft = Path(draft)
    draft.unlink(missing_ok=True)
    return seal(about, members, draft, SEALED), problems(draft, name, spec["earlier_input"], kept)


def problems(path, name, pins, kept):
    """Only the listed members, the ten excerpts as the only audio, RWC byte for byte as it was."""
    excerpts = {f"probes/aam/{sid}.wav": sha for sid, sha in pins["excerpts"].items()}
    names = [f"{s}/{n}" for s in ("rwc", SOURCE) for n in (*CACHE_NAMES, s + ".npz")]
    result = zip_problems(path, name, excerpts, pins["reference_sha256"], names)
    with zipfile.ZipFile(path) as archive:
        found = {n.removeprefix(name + "/"): archive.read(n) for n in archive.namelist()}
    rwc = {n: raw for n, raw in kept.items() if n.startswith("cache/rwc/")}
    if len(rwc) != 4:
        result.append(f"{len(rwc)} RWC files in F-MIX-v1's ZIP")
    for member, raw in rwc.items():
        if found.get(member) != raw:
            result.append("RWC's file differs from F-MIX-v1's: " + member)
    return result
