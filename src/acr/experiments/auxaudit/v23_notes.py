"""AUX-AUDIT-v2.3: measure every SECD source note, and score the development clips again.

Both stages refuse to open SECD audio before the two worlds pass and are committed.
"""

import hashlib
import time

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import source_pitch
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit import v2_pitch, v22_secd, v22_validation
from acr.experiments.auxaudit.v2_audit import pool_map, read_source, refuse_overwrite
from acr.experiments.auxaudit.v22_validation import finish, root
from acr.experiments.auxaudit.v23_worlds import (
    PROTOCOL,
    begin,
    by_clip,
    choose,
    load_population,
    pitch_of,
    require_validated,
    v22_config,
    verdicts,
)

NOTES = "notes.csv"
NOTES_RUN = "notes-run.json"
RESCORE = "rescore.json"
RESCORE_ROWS = "development-segments.csv"


def measure_source(task):
    """Profiles of the wanted notes in one SECD clip, whose bytes must equal the inventory."""
    raw = read_source(task["source"])
    if hashlib.sha256(raw).hexdigest() != task["sha256"]:
        raise ValueError("SECD audio changed: " + task["clip"])
    samples, rate = mono(raw)
    return source_pitch.profiles(
        samples, rate, task["start"], task["end"], task["measure"], task["listed"]
    )


def source_tasks(clips, wanted):
    return [
        dict(
            {k: clips[name][k] for k in ("clip", "source", "sha256", "start", "end")},
            listed=clips[name]["notes"],
            measure=[pitch_of(s) for s in notes],
        )
        for name, notes in wanted.items()
    ]


def note_rows(table, found):
    rows = []
    for note, v in found.items():
        row = dict(note=note, pitch=note.split("_")[1], clips=len(table[note]))
        row.update({k: v[k] for k in ("clips_used", "usable_clips", "x_star")})
        row.update({k: v[k] for k in ("margin_db", "second_db", "audible_db", "code")})
        row["conditions"] = ";".join(v["conditions"])
        rows.append({k: "" if value is None else value for k, value in row.items()})
    return rows


def notes_stage(cfg):
    out = root(cfg)
    refuse_overwrite([out / NOTES, out / NOTES_RUN])
    provenance = begin(cfg)
    worlds = require_validated(cfg)
    started, workers = time.perf_counter(), cfg["workers"]["notes"]
    clips, table = load_population(cfg)
    chosen = choose(clips, table)
    wanted = by_clip(chosen)
    measured = pool_map(measure_source, source_tasks(clips, wanted), workers, "source notes")
    write_rows(out / NOTES, note_rows(table, verdicts(chosen, wanted, measured)))
    record = dict(
        protocol=PROTOCOL,
        source_notes=len(table),
        clips_opened_and_rehashed=len(wanted),
        worlds=worlds,
        notes_sha256_lf=lf_sha256(out / NOTES),
        run=finish(cfg, provenance, started, workers),
    )
    write_json(out / NOTES_RUN, record)
    return dict(source_notes=len(table), written=(out / NOTES).as_posix())


# Development clips


def rescore(cfg, workers):
    """(segments.csv rows, P1 and P4) of the development clips, with the v2.2 code and cap."""
    v22 = v22_config(cfg)
    cap = read_json(cfg["receipts"]["cap_choice"]["path"])["cap_seconds"]
    clips = [c for c in v22_secd.load_clips(v22) if c["part"] == "development"]
    tasks = v22_secd.span_tasks(clips, [cap], False)
    measured = pool_map(v22_secd.measure_clip, tasks, workers, "development spans")
    scored, lost, _ = v22_secd.population(clips, [m[0] for m in measured])
    files = {c["clip"]: c["source"] for c in clips}
    results = base.execute(
        v22_secd.pitch_work, v22_secd.clip_tasks(scored, files), workers, "development scores"
    )
    vectors = {identity: value for identity, value, _ in results}
    v2_pitch.attach(scored, [vectors["clip", s["file"]] for s in scored])
    gates = v22_validation.inherited(v22)["gates"]
    return v22_secd.segment_table(scored, lost), v22_secd.p1_p4(scored, lost, gates)


def win_counts(gates):
    halves = [gates["P4"][half] for half in v22_secd.HALVES]
    return dict(
        segments=gates["P1"]["segments"],
        P1=gates["P1"]["wins"],
        first_half=halves[0]["wins"],
        second_half=halves[1]["wins"],
    )


def rescore_stage(cfg):
    out = root(cfg)
    refuse_overwrite([out / RESCORE, out / RESCORE_ROWS])
    provenance = begin(cfg)
    worlds = require_validated(cfg)
    started, workers = time.perf_counter(), cfg["workers"]["rescore"]
    expected = cfg["rescore"]["expected"]
    record = dict(protocol=PROTOCOL, worlds=worlds, expected=expected, found=None, reason="")
    try:
        rows, gates = rescore(cfg, workers)
        record["found"] = win_counts(gates)
        if record["found"] != expected:
            record["reason"] = "the v2.2 development counts were not reproduced"
    except Exception as error:  # report-only figures: a failure must not block the decision
        record["reason"] = f"{type(error).__name__}: {error}"
    record["reproduced"] = record["found"] == expected
    if record["found"] is not None:
        write_rows(out / RESCORE_ROWS, rows)
        record["rows_sha256_lf"] = lf_sha256(out / RESCORE_ROWS)
    write_json(out / RESCORE, dict(record, run=finish(cfg, provenance, started, workers)))
    return dict(reproduced=record["reproduced"], reason=record["reason"])
