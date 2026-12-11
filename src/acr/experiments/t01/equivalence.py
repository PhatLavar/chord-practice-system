"""Check that the T1 roster-cache builder reproduces the existing Billboard train/dev cache.

Builds `acr.data.billboard.holdout` caches for train/dev representatives only (never test)
into a fresh scratch folder and compares `times`, `x`, `y` arrays and parsed references with
`data/processed/whole-record-nnls1/full/billboard`. No test label is read.

Run from the repository root: `python -m acr.experiments.t01.equivalence --output <fresh>`.
"""

import argparse
from pathlib import Path

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data.billboard import holdout

EXISTING = Path("data/processed/whole-record-nnls1/full/billboard")


def compare(built, existing, ids):
    built_refs = read_json(built / "references.json")
    existing_refs = read_json(existing / "references.json")
    rows = []
    for rid in ids:
        with (
            np.load(built / (rid + ".npz"), allow_pickle=False) as a,
            np.load(existing / (rid + ".npz"), allow_pickle=False) as b,
        ):
            arrays = {
                k: bool(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype)
                for k in ("times", "x", "y")
            }
        rows.append(
            dict(
                recording=rid,
                **arrays,
                reference=built_refs[rid] == existing_refs[rid],
                npz_bytes=sha256_file(built / (rid + ".npz"))
                == sha256_file(existing / (rid + ".npz")),
            )
        )
    return rows


def main(output, limit=None):
    output = Path(output)
    roles = read_json(EXISTING / "metadata.json")["identity"]["roles"]
    if set(roles.values()) != {"train", "validation"}:
        raise ValueError("Existing cache must hold train/validation roles only")
    ids = sorted(roles)[:limit] if limit else sorted(roles)
    meta = holdout.build(ids, output / "cache", "t01 equivalence check (train/dev only)")
    rows = compare(output / "cache", EXISTING, ids)
    summary = dict(
        recordings=len(rows),
        roles={
            role: sum(roles[r["recording"]] == role for r in rows)
            for role in ("train", "validation")
        },
        arrays_equal=sum(r["times"] and r["x"] and r["y"] for r in rows),
        references_equal=sum(r["reference"] for r in rows),
        npz_bytes_equal=sum(r["npz_bytes"] for r in rows),
        label_members_read=len(read_json(output / "cache" / "members-read.json")),
        mismatches=[r for r in rows if not (r["times"] and r["x"] and r["y"] and r["reference"])],
        builder_source_sha256_lf=meta["source_sha256_lf"],
    )
    summary["passed"] = (
        summary["arrays_equal"] == summary["references_equal"] == len(rows) == len(ids)
    )
    write_json(output / "equivalence.json", summary)
    print({k: v for k, v in summary.items() if k != "builder_source_sha256_lf"}, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    main(args.output, args.limit)
