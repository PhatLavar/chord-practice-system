"""aux-audit-v1.2.2: AAM A4 rerun without the `<id>_Demo.mid` mixdowns.

v1 A4 excludes drums and melody, but 2,003 songs also ship a Demo mixdown that contains both,
and v1 kept it as an unlisted track. Rule and thresholds are v1's; every other check is carried
from its pinned receipt. Called from `run.py --stage aam-content` with the v1.2.2 config.
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import acr
from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit.labels import content_summary
from acr.data.auxaudit.midi import parse
from acr.experiments.auxaudit.aam import AAM, RESOLUTION, a4_rows, a4_status
from acr.experiments.auxaudit.common import CHECKS
from acr.experiments.auxaudit.pitch_check import (
    ROOT,
    THREAD_VARIABLES,
    decide,
    environment,
    require_tagged_checkout,
    worker_count,
)

PROTOCOL = "aux-audit-v1.2.2"
MIXDOWN = "Demo"
CARRIED = tuple(c for c in CHECKS if c != "A4")


def tracks(midis, roles):
    """Instrument files per song without Demo mixdowns; any other unlisted name stops the run."""
    unlisted = sorted(
        {
            name
            for files in midis.values()
            for name in files
            if name != MIXDOWN and not roles.get(name)
        }
    )
    if unlisted:
        raise ValueError("Track names not listed in instruments.txt: " + ", ".join(unlisted))
    return {
        sid: {name: path for name, path in files.items() if name != MIXDOWN}
        for sid, files in midis.items()
    }


def measure(task):
    """A4 rows of one song from its listed tracks."""
    segments, files, roles, fraction = task
    notes = [
        (*note[:3], name, roles[name])
        for name, path in sorted(files.items())
        for note in parse(Path(path).read_bytes())
    ]
    return a4_rows(segments, notes, fraction)


def measure_all(tasks, workers):
    """Songs in task order; one BLAS/numba thread per spawned worker."""
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    results = []
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, rows in enumerate(pool.map(measure, tasks, chunksize=10), 1):
                results.append(rows)
                if done % 500 == 0 or done == len(tasks):
                    print(f"A4: {done}/{len(tasks)} songs", flush=True)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return results


def content(ds, workers):
    """Corrected A4 record over every labelled song of an AAM reader."""
    files = tracks(ds.midis, ds.roles)
    songs = sorted(ds.segments)
    skipped = [sid for sid in sorted(ds.midis) if MIXDOWN in ds.midis[sid]]
    fraction = ds.t["A4_sounding_fraction"]
    tasks = [(ds.segments[sid], files.get(sid, {}), ds.roles, fraction) for sid in songs]
    results = measure_all(tasks, workers)
    gating, melody, overlap = (
        content_summary([row for rows in results for row in rows[part]]) for part in range(3)
    )
    status, mask = a4_status(gating, ds.t)
    overlap.update(
        hidden_extension_seconds=None,
        hidden_extension_rate=None,
        hidden_extension_note="not measured",
    )
    return dict(
        status=status,
        mask=mask,
        rule=ds.spec["a4"],
        correction="Demo mixdowns are skipped in all three variants; any other unlisted track "
        "name stops the run",
        demo_files_skipped=len(skipped),
        songs_affected=len(set(skipped) & set(songs)),
        songs_without_any_listed_track=sum(not files.get(sid) for sid in songs),
        grid_resolution_seconds=RESOLUTION,
        songs=len(songs),
        gating_melody_and_drums_excluded=gating,
        reported_melody_included=melody,
        diagnostic_any_overlap_not_gating=overlap,
    )


def verify_pins(cfg):
    for note in cfg["locked"]["protocol_notes"]:
        if sha256_file(note["path"]) != note["sha256"]:
            raise ValueError("Protocol note differs from its pin: " + note["path"])
    for pin in [*cfg["receipts"].values(), cfg["source_checks"], cfg["superseded_A4"]]:
        if lf_sha256(pin["path"]) != pin["sha256_lf"]:
            raise ValueError("Pinned receipt differs: " + pin["path"])


def combine(cfg, a4):
    """checks.json: the new A4 plus A0-A3 and A5-A8 carried by hash, and the locked decision."""
    source = read_json(cfg["source_checks"]["path"])
    status = {c: a4["status"] if c == "A4" else source["status"][c] for c in CHECKS}
    old_mask = read_json(cfg["superseded_A4"]["path"])["mask"]
    masks = [m for m in source["masks_triggered"] if m != old_mask]
    if a4["mask"]:
        masks.append(a4["mask"])
    if a4["status"] == "fail":
        decision, use = "REJECT", None
    else:
        decision = decide(status, masks)
        use = "root and triad only" if masks else "full maj/min labels"
    carried = {
        c: dict(
            status=status[c],
            receipt=cfg["receipts"][c]["path"],
            receipt_sha256_lf=cfg["receipts"][c]["sha256_lf"],
        )
        for c in CARRIED
    }
    return dict(
        protocol=cfg["protocol"],
        status=status,
        stopped_at="A4" if a4["status"] == "fail" else None,
        masks_triggered=masks,
        carried_over=carried,
        A4=dict(
            status=a4["status"],
            receipt=output_paths(cfg)[0].as_posix(),
            supersedes=cfg["superseded_A4"],
        ),
        files_excluded_from_later_training=source["files_excluded_from_later_training"],
        label_use=use,
        mechanical_decision=decision,
    )


def output_paths(cfg):
    root = Path(cfg["layout"]["reports"])
    return root / "content.json", root / "checks.json"


def refuse_overwrite(cfg):
    for path in output_paths(cfg):
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + path.as_posix())


def run(cfg):
    if cfg["protocol"] != PROTOCOL:
        raise ValueError(f"aam-content needs the {PROTOCOL} config")
    refuse_overwrite(cfg)
    commit = require_tagged_checkout(cfg["tag"])
    if ROOT / "src" not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    verify_pins(cfg)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    workers = worker_count(cfg)
    print("reading AAM labels", flush=True)
    ds = AAM(cfg["v11"])
    if len(ds.segments) != cfg["expected_songs"]:
        raise ValueError(f"Expected {cfg['expected_songs']} songs, found {len(ds.segments)}")
    a4 = content(ds, workers)
    a4["disclosure"] = cfg["disclosure"]
    a4["provenance"] = dict(
        protocol=cfg["protocol"],
        commit=commit,
        tag=cfg["tag"],
        started_at_utc=started_at,
        wall_seconds=round(time.perf_counter() - started, 1),
        workers=workers,
        threads_per_worker=1,
        **environment(),
    )
    checks = combine(cfg, a4)
    refuse_overwrite(cfg)
    content_path, checks_path = output_paths(cfg)
    content_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(content_path, a4)
    write_json(checks_path, checks)
    return checks
