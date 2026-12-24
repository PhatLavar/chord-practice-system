"""AUX-AUDIT-v2.2 stage V: the tuning estimator on jazznet (V1) and on synthetic strings (V2).

Also holds the checks every v2.2 stage starts with. Neither part looks at SECD audio.
"""

from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

import acr
from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit import note_tuning, pitch, string_mix
from acr.data.auxaudit.signal import mono, onsets
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit.common import load, sample
from acr.experiments.auxaudit.v2_audit import (
    Secd,
    audio_hashes,
    pool_map,
    read_table,
    refuse_overwrite,
)
from acr.experiments.auxaudit.v2_decide import require_tagged_sources

PROTOCOL = "aux-audit-v2.2"
PARTS = ("jazznet", "strings")


# Shared by every stage


def root(cfg):
    return Path(cfg["layout"]["reports_root"])


def inherited(cfg):
    """The unchanged v2 config: data layout, gates and controls."""
    return load(cfg["base_configs"]["v2"]["path"])


def begin(cfg):
    """src/ and configs/ equal the tag (receipts may be committed later); notes and pins hold."""
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("This stage needs the aux-audit-v2.2 config")
    commit = require_tagged_sources(cfg)
    if base.ROOT / "src" not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    for note in cfg["locked"]["protocol_notes"]:
        if sha256_file(note["path"]) != note["sha256"]:
            raise ValueError("Protocol note differs from its pin: " + note["path"])
    for pin in cfg["receipts"].values():
        if lf_sha256(pin["path"]) != pin["sha256_lf"]:
            raise ValueError("Carried receipt differs from its pin: " + pin["path"])
    return dict(
        protocol=PROTOCOL,
        tag=cfg["tag"],
        tag_commit=commit,
        head=base.git("rev-parse", "HEAD"),
        started_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        threads_per_worker=1,
        **base.environment(),
    )


def finish(cfg, provenance, started, workers):
    wall = time.perf_counter() - started
    return dict(
        provenance,
        workers=workers,
        wall_seconds=round(wall, 1),
        cap_minutes=cfg["cap_minutes"],
        within_cap=wall <= cfg["cap_minutes"] * 60,
    )


def validation_results(cfg):
    """{part: holds}; both parts must have been run."""
    result = {}
    for part in PARTS:
        path = root(cfg) / f"validation-{part}.json"
        if not path.exists():
            raise FileNotFoundError(f"Run stage v22-{part} first: " + path.as_posix())
        result[part] = read_json(path)["holds"]
    return result


def require_validated(cfg):
    failed = [part for part, holds in validation_results(cfg).items() if not holds]
    if failed:
        raise ValueError("Stage V failed (" + ", ".join(failed) + "): SECD may not be run")


# V1 jazznet


def jazznet_plan(cfg, clips):
    """`clips`: {name: MIDI notes}. 200 seeded clips, each with a length and a detuning."""
    spec, seed = cfg["validation"], cfg["validation"]["seed"]
    low, high = spec["jazznet_note_range"]
    inside = [n for n, notes in clips.items() if low <= min(notes) and max(notes) <= high]
    if len(inside) < spec["clips"]:
        raise ValueError(f"STOP: only {len(inside)} jazznet clips are available for V1")
    names = sample(inside, spec["clips"], seed)
    rng = np.random.default_rng(seed)
    lengths = rng.choice(spec["lengths_seconds"], len(names))
    cents = rng.choice(spec["jazznet_cents"], len(names))
    return [
        dict(clip=n, notes=list(clips[n]), seconds=float(s), cents=int(c))
        for n, s, c in zip(names, lengths, cents)
    ]


def jazznet_clips(cfg):
    """Admitted v1.2.1 chord clips (byte-identical audio once): {name: notes}, {name: path}."""
    from acr.experiments.auxaudit.jazznet_v11 import JazznetV11

    ds, clips, files = JazznetV11(cfg["v11"]), {}, {}
    for row in read_table(cfg["receipts"]["jazznet_segments"]["path"]):
        if row["type"] == "chord-clip" and not row["duplicate_of"]:
            name = row["file"]
            clips[name] = sorted({int(note[2]) for note in ds.notes(name)})
            files[name] = (ds.audio[name].as_posix(), row["audio_sha256_16"])
    return clips, files


def moved_estimate(samples, rate, notes, start, end, cents):
    """Estimate on [start, end) after resampling by `cents`."""
    shifted, ratio = pitch.pitch_shift(samples, cents / 100)
    return note_tuning.estimate(shifted, rate, notes, start / ratio, end / ratio)["cents"]


def measure_jazznet(task):
    raw = Path(task["source"]).read_bytes()
    if audio_hashes(raw)[0][:16] != task["sha256_16"]:
        raise ValueError("jazznet audio changed: " + task["clip"])
    samples, rate = mono(raw)
    detected = onsets(samples, rate)
    start = float(detected[0]) if len(detected) else 0.0
    end = min(start + task["seconds"], len(samples) / rate)
    before = note_tuning.estimate(samples, rate, task["notes"], start, end)["cents"]
    return before, moved_estimate(samples, rate, task["notes"], start, end, task["cents"])


# V2 synthetic strings


def strings_plan(cfg, note_lists):
    spec, seed = cfg["validation"], cfg["validation"]["seed"]
    names = sample(list(note_lists), spec["clips"], seed)
    lengths = np.random.default_rng(seed).choice(spec["lengths_seconds"], len(names))
    return [
        dict(clip=n, notes=list(note_lists[n]), seconds=float(s), seed=[seed, i])
        for i, (n, s) in enumerate(zip(names, lengths))
    ]


def measure_strings(task):
    rng = np.random.default_rng(task["seed"])
    samples, true = string_mix.mix(task["notes"], task["seconds"], rng)
    end = len(samples) / string_mix.RATE
    return true, note_tuning.estimate(samples, string_mix.RATE, task["notes"], 0.0, end)["cents"]


# Judging


def judge(rows, limits):
    """`rows` have `error` in cents, or None without an estimate (which is also a miss)."""
    total = len(rows)
    within = sum(
        r["error"] is not None and abs(r["error"]) <= limits["tolerance_cents"] for r in rows
    )
    missing = sum(r["error"] is None for r in rows)
    return dict(
        clips=total,
        within_share=within / total,
        minimum_within_share=limits["min_within_share"],
        no_estimate_share=missing / total,
        maximum_no_estimate_share=limits["max_no_estimate_share"],
        holds=within / total >= limits["min_within_share"]
        and missing / total <= limits["max_no_estimate_share"],
    )


def jazznet_error(before, after, cents):
    return None if before is None or after is None else after - before - cents


def validation_stage(cfg, part):
    """V1 or V2; the two parts are independent and may run at the same time."""
    out = root(cfg) / f"validation-{part}.json"
    refuse_overwrite([out])
    provenance = begin(cfg)
    started, workers = time.perf_counter(), cfg["workers"][part]
    if part == "jazznet":
        clips, files = jazznet_clips(cfg)
        plan = jazznet_plan(cfg, clips)
        tasks = [dict(p, source=files[p["clip"]][0], sha256_16=files[p["clip"]][1]) for p in plan]
        measured = pool_map(measure_jazznet, tasks, workers, "V1")
        rows = [
            dict(p, before=b, after=a, error=jazznet_error(b, a, p["cents"]))
            for p, (b, a) in zip(plan, measured, strict=True)
        ]
    else:
        clips = {n: c["notes"] for n, c in Secd(inherited(cfg)).clips.items() if not c["rule"]}
        plan = strings_plan(cfg, clips)
        measured = pool_map(measure_strings, plan, workers, "V2")
        rows = [
            dict(p, true=t, estimate=e, error=None if e is None else e - t)
            for p, (t, e) in zip(plan, measured, strict=True)
        ]
    result = judge(rows, cfg["validation"])
    out.parent.mkdir(parents=True, exist_ok=True)
    run = finish(cfg, provenance, started, workers)
    write_json(out, dict(protocol=PROTOCOL, part=part, **result, rows=rows, run=run))
    return dict(part=part, holds=result["holds"], written=out.as_posix())
