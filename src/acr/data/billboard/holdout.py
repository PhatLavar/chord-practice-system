"""Billboard whole-record NNLS cache for an explicit roster, outside the pinned B13 cache.

The byte-pinned recipe is reused, not copied: `acr.data.chroma.records` parses each roster
recording's `full.lab` and Chordino `bothchroma.csv`, keeps frames with time < annotation end
(the end of the last `full.lab` event), and `frame_labels` gives the frame labels. Arrays are
written exactly as `acr.data.chroma.prepare` writes them (`times`, `x`, `y`).

Label access: `records` enumerates the member *names* of `full.tar.xz` (tar headers) and
extracts only `McGill-Billboard/<id>/full.lab` for roster ids. Every extracted member is logged
in `members-read.json`. The trimming recipe needs the annotation end, so a roster recording's
labels are necessarily parsed when its cache is built; nothing is scored here.
"""

from pathlib import Path
import tarfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data.billboard.admission import roles as billboard_roles

REPOSITORY = Path(__file__).resolve().parents[4]
LABELS = Path("data/raw/full.tar.xz")
FEATURES = Path("data/raw/billboard-2.0-chordino.tar.xz")
RECIPE_FILES = (
    "src/acr/data/chroma.py",
    "src/acr/data/nnls.py",
    "src/acr/data/billboard/audit.py",
    "src/acr/data/guitarset/cqt.py",
    "src/acr/data/billboard/holdout.py",
)


def representatives(split_path, partition):
    """Sorted duplicate-group representatives of one partition of the Billboard manifest."""
    rows, _ = billboard_roles(split_path)
    return sorted(
        row["id"]
        for row in rows
        if row["partition"] == partition and row["id"] == row["representative"]
    )


def label_members(labels=LABELS):
    """Recording id -> `full.lab` member name, as `acr.data.chroma.records` indexes them."""
    with tarfile.open(labels) as archive:
        return {Path(m.name).parent.name: m.name for m in archive if m.name.endswith("/full.lab")}


def missing_members(ids, labels=LABELS, features=FEATURES):
    """Roster ids without a `full.lab` or `bothchroma.csv` member; names only, no extraction."""
    label_ids = set(label_members(labels))
    with tarfile.open(features, "r|xz") as archive:
        feature_ids = {
            Path(m.name).parent.name for m in archive if m.name.endswith("/bothchroma.csv")
        }
    return dict(
        labels=sorted(set(ids) - label_ids),
        features=sorted(set(ids) - feature_ids),
    )


def build(ids, output, purpose, log=print):
    """Write the cache for `ids` into a fresh `output`; refuses to touch an existing folder."""
    from acr.data.chroma import frame_labels, records

    output = Path(output)
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing cache: " + output.as_posix())
    ids = sorted(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty roster without duplicates")
    sources = {path.as_posix(): sha256_file(path) for path in (LABELS, FEATURES)}
    output.mkdir(parents=True)
    write_json(output / "metadata.json", dict(status="preparing", purpose=purpose, roster=ids))
    names = label_members()
    references, read, artifacts = {}, [], {}
    for rid, reference, (times, x), _ in records("billboard", {rid: "roster" for rid in ids}):
        if rid in references:
            raise ValueError("Duplicate Chordino member for " + rid)
        read.append(dict(recording=rid, label_member=names[rid]))
        y = frame_labels(times, reference["events"])
        name = rid + ".npz"
        with (output / (name + ".part")).open("wb") as stream:
            np.savez_compressed(stream, times=times, x=x, y=y)
        (output / (name + ".part")).replace(output / name)
        artifacts[name] = sha256_file(output / name)
        references[rid] = reference
        log("Built Billboard cache", len(references), "/", len(ids))
    if set(references) != set(ids):
        raise ValueError(
            "Incomplete Billboard roster: " + ", ".join(sorted(set(ids) - set(references)))
        )
    write_json(output / "references.json", references)
    write_json(output / "members-read.json", read)
    for name in ("references.json", "members-read.json"):
        artifacts[name] = sha256_file(output / name)
    write_json(
        output / "metadata.json",
        dict(
            status="complete",
            purpose=purpose,
            roster=ids,
            recipe="acr.data.chroma.records (billboard) + frame_labels; arrays times, x, y",
            sources=sources,
            source_sha256_lf={path: lf_sha256(REPOSITORY / path) for path in RECIPE_FILES},
            numpy=np.__version__,
            artifact_sha256=artifacts,
        ),
    )
    return load(output)


def load(output):
    """Metadata of a complete, sealed cache built by `build`."""
    output = Path(output)
    meta = read_json(output / "metadata.json")
    if meta["status"] != "complete":
        raise ValueError("Billboard roster cache is incomplete")
    if {p.name for p in output.iterdir()} != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("Billboard roster cache inventory differs")
    for name, pin in meta["artifact_sha256"].items():
        if sha256_file(output / name) != pin:
            raise ValueError("Billboard roster cache artifact changed: " + name)
    return meta
