"""AUX-AUDIT-v2.3 stage N: the source-note test on two synthetic copies of SECD.

Also holds the checks every v2.3 stage starts with, and the clip and source-note tables. Nothing
here opens an SECD audio file.
"""

from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

import acr
from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit import source_pitch, string_mix, string_world
from acr.data.auxaudit.secd import midi
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit import v22_secd, v22_validation
from acr.experiments.auxaudit.common import load
from acr.experiments.auxaudit.v2_audit import Secd, pool_map, read_table, refuse_overwrite
from acr.experiments.auxaudit.v2_decide import require_tagged_sources
from acr.experiments.auxaudit.v22_validation import finish, root

PROTOCOL = "aux-audit-v2.3"
WORLDS = ("1", "2")


# Shared by every stage


def v22_config(cfg):
    """The unchanged v2.2 config, whose code and receipts v2.3 builds on."""
    return load(cfg["base_configs"]["v2.2"]["path"])


def begin(cfg):
    """src/ and configs/ equal the tag (receipts may be committed later); notes and pins hold."""
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("This stage needs the aux-audit-v2.3 config")
    commit = require_tagged_sources(cfg)
    if base.ROOT / "src" not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    for note in cfg["locked"]["protocol_notes"]:
        if sha256_file(note["path"]) != note["sha256"]:
            raise ValueError("Protocol note differs from its pin: " + note["path"])
    for pin in [*v22_config(cfg)["receipts"].values(), *cfg["receipts"].values()]:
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


# Clips and source notes


def pitch_of(name):
    """'cello_A2_15_forte_arco-normal.wav' -> 45."""
    return midi(name.split("_")[1])


def note_table(clips):
    """{source note: sorted clip names}; stops when a name's pitch is not a note of its clip."""
    table = {}
    for name, clip in sorted(clips.items()):
        for source in set(clip["sources"]):
            if pitch_of(source) not in clip["notes"]:
                raise ValueError(f"STOP: {source} is not a listed note of {name}")
            table.setdefault(source, []).append(name)
    return dict(sorted(table.items()))


def load_population(cfg):
    """({clip: record} of the clips v2.2 kept, {source note: clip names}), from metadata only."""
    v22 = v22_config(cfg)
    v2 = v22_validation.inherited(v22)
    v22_secd.check_metadata(v22, v2)
    meta = Secd(v2).clips
    groups = read_table(v22["receipts"]["groups"]["path"])
    sources = {r["unit"]: r["sources"].split(";") for r in groups}
    clips = {}
    for row in read_table(cfg["receipts"]["clips"]["path"]):
        if row["rule"]:
            continue
        name, known = row["clip"], meta[row["clip"]]
        if known["label"] != row["label"] or known["sources"] != sources[name]:
            raise ValueError("SECD metadata differs from the receipts: " + name)
        clips[name] = dict(
            {k: row[k] for k in ("clip", "source", "sha256", "label", "component", "part")},
            **{k: known[k] for k in ("root", "quality", "inversion", "notes", "sources")},
            start=float(row["start_s"]),
            end=float(row["end_s"]),
            kept_seconds=float(row["kept_seconds"]),
        )
    table = note_table(clips)
    found = dict(clips=len(clips), source_notes=len(table))
    if found != cfg["population"]["expected"]:
        raise ValueError(f"STOP: population differs from the config: {found}")
    return clips, table


def choose(clips, table):
    """{source note: chosen clip names}; byte-identical audio counts once (first name)."""
    chosen = {}
    for note, names in table.items():
        first = {}
        for name in names:
            first.setdefault(clips[name]["sha256"], name)
        partners = {n: [s for s in clips[n]["sources"] if s != note] for n in first.values()}
        chosen[note] = source_pitch.choose_clips(partners)
    return chosen


def by_clip(chosen):
    """{clip: source notes measured in it}, so that every clip is opened once."""
    wanted = {}
    for note, names in chosen.items():
        for name in names:
            wanted.setdefault(name, []).append(note)
    return dict(sorted(wanted.items()))


def verdicts(chosen, wanted, measured):
    """{source note: verdict}. `measured`: per clip of `wanted`, one entry per note measured."""
    found = {}
    for (name, notes), entries in zip(wanted.items(), measured, strict=True):
        for note, entry in zip(notes, entries, strict=True):
            found[note, name] = entry
    return {
        note: dict(source_pitch.judge([found[note, n] for n in names]), clips_used=len(names))
        for note, names in chosen.items()
    }


def removed_clips(clips, codes):
    """Clips with any N1 or N3 note. `codes`: {source note: code}."""
    gone = source_pitch.REMOVING
    return {n for n, c in clips.items() if any(codes[s] in gone for s in c["sources"])}


# Worlds


def draw_world(cfg, clips, table, world):
    """({note: parameters}, {note: (cents, judged)}) of one world."""
    spec = cfg["validation"]
    seed, common = spec["worlds"][world]["seed"], spec["worlds"][world]["common_cents"]
    eligible = [
        note
        for note, names in table.items()
        if len({clips[n]["sha256"] for n in names}) >= source_pitch.MIN_CLIPS
    ]
    moves = string_world.draw_moves(
        eligible,
        seed,
        spec["moved_per_distance"],
        spec["moved_cents"],
        spec["reported_only"],
        spec["reported_only_cents"],
    )
    notes = {
        note: string_world.draw_note(
            pitch_of(note),
            moves.get(note, (0, None))[0],
            common,
            np.random.default_rng([seed, 1, i]),
        )
        for i, note in enumerate(table)
    }
    return notes, moves


def world_tasks(clips, wanted, notes, seed):
    return [
        dict(
            seconds=clips[name]["end"] - clips[name]["start"],
            listed=clips[name]["notes"],
            sound=[notes[s] for s in clips[name]["sources"]],
            measure=[pitch_of(s) for s in measured],
            seed=[seed, 2, i],
        )
        for i, (name, measured) in enumerate(wanted.items())
    ]


def measure_world(task):
    samples = string_world.render(
        task["sound"], task["seconds"], np.random.default_rng(task["seed"])
    )
    rate = string_mix.RATE
    return source_pitch.profiles(
        samples, rate, 0.0, len(samples) / rate, task["measure"], task["listed"]
    )


def count_world(clips, moves, found):
    """Counts of one world: missed, false alarms and cost, with their denominators."""
    judged = [n for n, (_, counts) in moves.items() if counts]
    still = [n for n in found if n not in moves]
    codes = {n: v["code"] for n, v in found.items()}
    gone = removed_clips(clips, codes)
    # Only because of unmoved notes: the clip has no flagged note that was moved.
    moved_only = {n: codes[n] if n in moves else "" for n in found}
    cost = len(gone - removed_clips(clips, moved_only))
    return dict(
        moved=len(judged),
        missed=sum(codes[n] not in source_pitch.REMOVING for n in judged),
        unmoved=len(still),
        false_alarms=sum(codes[n] == "N1" for n in still),
        clips=len(clips),
        clips_removed=len(gone),
        clips_removed_only_for_unmoved_notes=cost,
    )


def judge_worlds(counts, limits):
    """Section 3: missed and false alarms over both worlds together, cost in each world."""
    total = {k: sum(c[k] for c in counts) for k in ("moved", "missed", "unmoved", "false_alarms")}
    costs = [c["clips_removed_only_for_unmoved_notes"] / c["clips"] for c in counts]
    return dict(
        total,
        false_alarm_share=total["false_alarms"] / total["unmoved"],
        cost_shares=costs,
        missed_holds=total["missed"] <= limits["max_missed"],
        false_alarms_hold=total["false_alarms"]
        <= limits["max_false_alarm_share"] * total["unmoved"],
        cost_holds=all(cost <= limits["max_cost_share"] for cost in costs),
    )


def world_path(cfg, world):
    return root(cfg) / f"validation-{world}.json"


def validation_outcome(cfg):
    """(holds, judgement); both worlds must have been run and committed unchanged."""
    records = []
    for world in WORLDS:
        path = world_path(cfg, world)
        if not path.exists():
            raise FileNotFoundError(f"Run stage v23-world{world} first: " + path.as_posix())
        if not v22_secd.committed(path):
            raise ValueError("Commit this receipt unchanged first: " + path.as_posix())
        records.append(read_json(path))
        if records[-1]["world"] != world:
            raise ValueError("Receipt of another world: " + path.as_posix())
    result = judge_worlds([r["counts"] for r in records], cfg["validation"]["limits"])
    holds = result["missed_holds"] and result["false_alarms_hold"] and result["cost_holds"]
    return holds, result


def require_validated(cfg):
    """{receipt path: LF SHA-256} of two committed worlds that pass together."""
    holds, _ = validation_outcome(cfg)
    if not holds:
        raise ValueError("Stage N failed: SECD audio may not be measured")
    return world_receipts(cfg)


def world_receipts(cfg):
    return {world_path(cfg, w).as_posix(): lf_sha256(world_path(cfg, w)) for w in WORLDS}


def world_stage(cfg, world):
    """One world; the two are independent and may run at the same time."""
    out = world_path(cfg, world)
    refuse_overwrite([out])
    provenance = begin(cfg)
    started, workers = time.perf_counter(), cfg["workers"]["world"]
    clips, table = load_population(cfg)
    chosen = choose(clips, table)
    wanted = by_clip(chosen)
    notes, moves = draw_world(cfg, clips, table, world)
    tasks = world_tasks(clips, wanted, notes, cfg["validation"]["worlds"][world]["seed"])
    found = verdicts(chosen, wanted, pool_map(measure_world, tasks, workers, "world " + world))
    rows = [
        dict(
            note=note,
            clips=len(table[note]),
            moved_cents=moves.get(note, (0, None))[0],
            judged_as="unmoved" if note not in moves else "moved" if moves[note][1] else "reported",
            true_cents=notes[note]["offset"],
            **verdict,
        )
        for note, verdict in found.items()
    ]
    record = dict(protocol=PROTOCOL, world=world, **cfg["validation"]["worlds"][world])
    record.update(counts=count_world(clips, moves, found), limits=cfg["validation"]["limits"])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, dict(record, rows=rows, run=finish(cfg, provenance, started, workers)))
    return dict(world=world, counts=record["counts"], next="commit " + out.as_posix())
