"""AUX-AUDIT-v2.3: the stops (section 4), the report-only recount (section 5) and the smoke mode."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import tempfile
import time

import numpy as np
import soundfile as sf

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import string_mix, string_world
from acr.data.auxaudit.labels import chord_set
from acr.data.auxaudit.spans import NNLS_WINDOW_SECONDS
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit import v2_pitch, v22_secd, v22_validation, v23_notes, v23_worlds
from acr.experiments.auxaudit.v2_audit import pool_map, read_table, refuse_overwrite
from acr.experiments.auxaudit.v22_validation import root
from acr.experiments.auxaudit.v23_worlds import PROTOCOL, begin, load_population, v22_config

ADMIT = (
    "ADMIT-WITH-MASK with the smaller clip list (candidate, train side only, after the "
    "result-verifier)"
)
TOO_MANY = "NOTHING APPLIED: more than 10% of the clips would go; back to PhatLavar"
TOO_FEW_HOURS = "NOTHING APPLIED: under 0.5 h would be left; back to PhatLavar"
INCONCLUSIVE = "INCONCLUSIVE: the validation failed; nothing removed, v2.2 stays as it is"
CODES = ("N1", "N2", "N3", "N4")
DECIDED = ("clips.csv", "recount.json", "checks.json")


def decide(removed, total, hours_left, limits):
    """Section 4, once the validation has passed."""
    if removed / total > limits["max_removed_share"]:
        return TOO_MANY
    return TOO_FEW_HOURS if hours_left < limits["min_hours_left"] else ADMIT


def hours(clips, names):
    return sum(clips[n]["kept_seconds"] for n in names) / 3600


def amount(clips, names):
    """Clips and hours, in total and per part."""
    result = dict(clips=len(names), hours=hours(clips, names))
    for part in ("confirmation", "development"):
        inside = [n for n in names if clips[n]["part"] == part]
        result[part] = dict(clips=len(inside), hours=hours(clips, inside))
    return result


# Recount


def segments_from(rows):
    """segments.csv rows as (scored, no estimate) segments with their stored wins and vectors."""
    scored, lost = [], []
    for row in rows:
        vector = None if row["c0"] == "" else np.array([float(row[f"c{pc}"]) for pc in range(12)])
        s = {k: row[k] for k in ("file", "label", "quality")}
        s.update(root=row["label"].split(":")[0], inversion=int(row["inversion"]))
        s.update(set=chord_set(row["label"]), vector=vector)
        s.update(wins=[int(row[k]) for k in ("win", "first_half_win", "second_half_win")])
        (lost if row["tuning"] == "no estimate" else scored).append(s)
    return scored, lost


def scores(rows, gates, groups):
    """P1 and P4 from the stored wins (no-estimate clips are losses), and P3 when `groups`."""
    scored, lost = segments_from(rows)
    wins = [s["wins"] for s in scored] + [[0, 0, 0] for _ in lost]
    minimum = [gates["P1_min_win_share"]] + [gates["P4_min_win_share_each_half"]] * 2
    whole, first, second = (
        base.p1([dict(win=w[i]) for w in wins], limit) for i, limit in enumerate(minimum)
    )
    halves = dict(first_half=first, second_half=second)
    result = dict(P1=whole, P4=dict(halves, holds=first["holds"] and second["holds"]))
    if groups:
        result["P3"] = v2_pitch.p3("secd", scored)
    return result


def confirmation_scores(cfg, gates, gone):
    rows = read_table(cfg["receipts"]["segments"]["path"])
    recorded = read_json(cfg["receipts"]["pitch_check"]["path"])["gates"]
    if scores(rows, gates, True) != recorded:
        return dict(available=False, reason="v2.2 gates not reproduced from segments.csv")
    left = scores([r for r in rows if r["file"] not in gone], gates, True)
    return dict(available=True, before=recorded, after=left)


def development_scores(cfg, gates, gone):
    record = read_json(root(cfg) / v23_notes.RESCORE)
    if not record["reproduced"]:
        return dict(available=False, reason=record["reason"], found=record["found"])
    path = root(cfg) / v23_notes.RESCORE_ROWS
    if lf_sha256(path) != record["rows_sha256_lf"]:
        raise ValueError(f"{path.name} is not the one the rescoring stage wrote")
    rows = read_table(path)
    before = scores(rows, gates, False)
    if v23_notes.win_counts(before) != record["expected"]:
        raise ValueError(f"{path.name} does not hold the reproduced counts")
    left = scores([r for r in rows if r["file"] not in gone], gates, False)
    return dict(available=True, before=before, after=left)


def left_by_group(clips, gone):
    """Clips before and after, per quality, root, quality-inversion group and component."""
    kinds = dict(
        quality=lambda c: c["quality"],
        root=lambda c: c["root"],
        quality_inversion=lambda c: f"{c['quality']} inversion {c['inversion']}",
        component=lambda c: c["component"],
    )
    result = {}
    for kind, name in kinds.items():
        before = Counter(name(c) for c in clips.values())
        after = Counter(name(c) for n, c in clips.items() if n not in gone)
        result[kind] = {k: dict(before=before[k], after=after[k]) for k in sorted(before)}
    return result


def recount(cfg, clips, codes, gone, applied):
    held = {n: {codes[s] for s in c["sources"]} - {""} for n, c in clips.items()}
    left = [n for n in clips if n not in gone]
    windows = {n: max(0.0, c["kept_seconds"] - NNLS_WINDOW_SECONDS) for n, c in clips.items()}
    gates = v22_validation.inherited(v22_config(cfg))["gates"]
    counted = Counter(codes.values())
    return dict(
        exclusion_applied=applied,
        note="report only; when the exclusion is not applied, every figure says what it would do",
        source_notes=dict(
            total=len(codes), OK=counted[""], **{code: counted[code] for code in CODES}
        ),
        clips_with_a_note_of_each_code={
            code: amount(clips, [n for n in clips if code in held[n]]) for code in CODES
        },
        removed=dict(
            amount(clips, sorted(gone)),
            only_N1=amount(clips, [n for n in clips if held[n] & {"N1", "N3"} == {"N1"}]),
            only_N3=amount(clips, [n for n in clips if held[n] & {"N1", "N3"} == {"N3"}]),
            both=amount(clips, [n for n in clips if held[n] >= {"N1", "N3"}]),
        ),
        kept_with_reported_codes={
            code: amount(clips, [n for n in left if code in held[n]]) for code in ("N2", "N4")
        },
        left=amount(clips, left),
        hours_with_nnls_window_inside=dict(
            before=sum(windows.values()) / 3600, after=sum(windows[n] for n in left) / 3600
        ),
        clips_by_group=left_by_group(clips, gone),
        confirmation=confirmation_scores(cfg, gates, gone),
        development=development_scores(cfg, gates, gone),
        scores_are="information only: removing notes that do not match their label raises P1 by "
        "construction, so a rise is no evidence of quality",
    )


def known_overlap(cfg, codes):
    """Read only after the verdicts are on disk. Information only."""
    known = cfg["known_notes"]["names"]
    listed = {name: codes.get(name, "not in the population") or "OK" for name in known}
    return dict(
        known=len(known),
        by_code=dict(sorted(Counter(listed.values()).items())),
        notes=listed,
        mis_pitched_not_known_before=sorted(
            n for n, code in codes.items() if code == "N1" and n not in listed
        ),
    )


def clip_table(cfg, clips, codes, gone, applied):
    """Every v2.2 row plus its note codes and whether v2.3 removes it."""
    rows = []
    for row in read_table(cfg["receipts"]["clips"]["path"]):
        name, found = row["clip"], set()
        if name in clips:
            found = {codes[s] for s in clips[name]["sources"]} - {""}
        removed = "yes" if applied and name in gone else ""
        rows.append(dict(row, codes=";".join(sorted(found)), removed=removed))
    return rows


# Decision


def read_codes(cfg, table):
    """{source note: code} of a complete, unchanged notes.csv from these two worlds."""
    out = root(cfg)
    for name, stage in ((v23_notes.NOTES_RUN, "notes"), (v23_notes.RESCORE, "rescore")):
        if not (out / name).exists():
            raise FileNotFoundError(f"Run stage v23-{stage} first: no {name}")
        if read_json(out / name)["worlds"] != v23_worlds.world_receipts(cfg):
            raise ValueError(f"{name} was made with other world receipts")
    path = out / v23_notes.NOTES
    if lf_sha256(path) != read_json(out / v23_notes.NOTES_RUN)["notes_sha256_lf"]:
        raise ValueError("notes.csv is not the one the measuring stage wrote")
    codes = {r["note"]: r["code"] for r in read_table(path)}
    if set(codes) != set(table) or not set(codes.values()) <= {"", *CODES}:
        raise ValueError("notes.csv does not cover the source notes")
    return codes


def busy_seconds(runs):
    """Length of the union of the stages' run times; stages may overlap."""
    spans = sorted(
        (
            start := datetime.fromisoformat(r["started_at_utc"]).timestamp(),
            start + r["wall_seconds"],
        )
        for r in runs
    )
    total, reached = 0.0, float("-inf")
    for start, end in spans:
        total += max(0.0, end - max(start, reached))
        reached = max(reached, end)
    return total


def decide_stage(cfg):
    out = root(cfg)
    refuse_overwrite([out / name for name in DECIDED])
    provenance = begin(cfg)
    started = time.perf_counter()
    holds, judgement = v23_worlds.validation_outcome(cfg)
    record = dict(protocol=PROTOCOL, dataset="secd", validation=dict(judgement, holds=holds))
    removed = dict(exclusion_applied=False, clips_removed=0)
    if not holds:
        decision = INCONCLUSIVE
    else:
        clips, table = load_population(cfg)
        codes = read_codes(cfg, table)
        gone = v23_worlds.removed_clips(clips, codes)
        left = hours(clips, [n for n in clips if n not in gone])
        decision = decide(len(gone), len(clips), left, cfg["stops"])
        applied = decision == ADMIT
        counts = recount(cfg, clips, codes, gone, applied)
        write_rows(out / "clips.csv", clip_table(cfg, clips, codes, gone, applied))
        counts["known_notes"] = known_overlap(cfg, codes)
        write_json(out / "recount.json", dict(protocol=PROTOCOL, **counts))
        removed = dict(
            exclusion_applied=applied,
            clips_removed=len(gone) if applied else 0,
            clips_the_rule_would_remove=len(gone),
            share_the_rule_would_remove=len(gone) / len(clips),
            hours_left_by_the_rule=left,
            stops=cfg["stops"],
        )
        if applied:
            record["mask"] = (
                "the v2.2 mask, and only clips whose `rule` and `removed` are both empty in "
                "reports/aux-audit-v2.3/clips.csv; everything else is X, never N"
            )
            record["allowed_use"] = "train side only, never for scoring F"
    provenance["wall_seconds"] = round(time.perf_counter() - started, 1)
    skip = ("checks.json", "setup-verification.json")
    files = [p for p in sorted(out.iterdir()) if p.is_file() and p.name not in skip]
    runs = [read_json(p)["run"] for p in files if p.suffix == ".json" and "run" in read_json(p)]
    seconds = busy_seconds([*runs, provenance])
    record.update(
        removed,
        mechanical_decision=decision,
        v2_2_result="unchanged and on record",
        receipts={p.as_posix(): sha256_file(p) for p in files},
        run=dict(
            provenance,
            all_stages_seconds=round(seconds, 1),
            cap_minutes=cfg["cap_minutes"],
            within_cap=seconds <= cfg["cap_minutes"] * 60,
        ),
    )
    write_json(out / "checks.json", record)
    return dict(decision=decision, written=(out / "checks.json").as_posix())


# Smoke


_warm = []


def smoke_task(task):
    """Seconds of each step on synthetic sound; every profile and score is dropped here."""
    if not _warm:
        _warm.append(1)
        smoke_task(task)  # compile and fill caches once per worker, untimed
    world, folder, index = task
    seconds, clock = {}, time.perf_counter
    started = clock()
    samples = string_world.render(
        world["sound"], world["seconds"], np.random.default_rng(world["seed"])
    )
    seconds["render"] = clock() - started
    path = Path(folder) / f"{index}.wav"
    sf.write(path, samples, string_mix.RATE, subtype="PCM_16")
    item = dict(clip="smoke", source=path.as_posix(), sha256=sha256_file(path))
    item.update(start=0.0, end=len(samples) / string_mix.RATE)
    item.update(measure=world["measure"], listed=world["listed"])
    started = clock()
    result = v23_notes.measure_source(item)
    seconds["measure"] = clock() - started
    span = dict(item, notes=world["listed"], latest=item["end"], caps=[0.5], levels=False)
    started = clock()
    v22_secd.measure_clip(span)
    place = dict(start=0.0, end=item["end"])
    v22_secd.pitch_work(v2_pitch.halves_task("s", item["source"], [place], True))
    seconds["rescore"] = clock() - started
    return seconds, sorted({p[0].shape for p in result if p is not None})


def smoke(cfg, count=240):
    """Times and shapes only, 6 workers, synthetic sound, and a seed other than the locked ones."""
    started = time.perf_counter()
    clips, table = load_population(cfg)
    chosen = v23_worlds.choose(clips, table)
    wanted = v23_worlds.by_clip(chosen)
    seed = cfg["validation"]["worlds"]["1"]["seed"] + 1000
    other = dict(cfg["validation"], worlds={"smoke": dict(seed=seed, common_cents=0)})
    notes, _ = v23_worlds.draw_world(dict(cfg, validation=other), clips, table, "smoke")
    tasks = v23_worlds.world_tasks(clips, wanted, notes, seed)
    setup = time.perf_counter() - started
    picked = tasks[:: max(1, len(tasks) // count)]
    with tempfile.TemporaryDirectory() as folder:
        jobs = [(t, folder, i) for i, t in enumerate(picked)]
        results = pool_map(smoke_task, jobs, 6, "smoke")
    mean = {k: float(np.mean([s[k] for s, _ in results])) for k in results[0][0]}
    workers, clip_count = cfg["workers"], len(tasks)
    development = sum(c["part"] == "development" for c in v22_secd.load_clips(v22_config(cfg)))
    total = dict(
        world=setup + clip_count * (mean["render"] + mean["measure"]) / workers["world"],
        notes=setup + clip_count * mean["measure"] / workers["notes"],
        rescore=setup + development * mean["rescore"] / workers["rescore"],
        decide=2 * setup,
    )
    whole = total["world"] + max(total["notes"], total["rescore"]) + total["decide"]
    return dict(
        note="time and shapes only on synthetic sound; no verdict, accuracy or score was kept",
        clips_opened_by_the_measuring_stage=clip_count,
        smoke_clips=len(picked),
        seed=seed,
        setup_seconds=round(setup, 1),
        mean_seconds={k: round(v, 4) for k, v in mean.items()},
        profile_shapes=sorted({str(shape) for _, shapes in results for shape in shapes}),
        extrapolated_minutes={k: round(v / 60, 1) for k, v in total.items()},
        extrapolated_total_minutes=round(whole / 60, 1),
        cap_minutes=cfg["cap_minutes"],
        within_cap=whole <= cfg["cap_minutes"] * 60,
        environment=base.environment(),
    )
