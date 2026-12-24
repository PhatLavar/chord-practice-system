"""AUX-AUDIT-v2.2 on SECD: the development stage (choice of the cap) and the confirmation stage."""

from collections import Counter
import hashlib
from pathlib import Path
import time
import zipfile

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import note_tuning, pitch, spans
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit import v2_pitch
from acr.experiments.auxaudit.common import sample
from acr.experiments.auxaudit.v2_audit import (
    Secd,
    pool_map,
    read_source,
    read_table,
    refuse_overwrite,
)
from acr.experiments.auxaudit.v22_validation import (
    PROTOCOL,
    begin,
    finish,
    inherited,
    moved_estimate,
    require_validated,
    root,
)

NO_ESTIMATE = "S5 no estimate"
RULES = ("S3", "S5", NO_ESTIMATE)
HALVES = ("first_half", "second_half")
LEVEL_FRAME = 4096
LEVEL_DB = -20.0
CHOICE = "cap_choice.json"
CONFIRMATION_FILES = (
    "timing.json",
    "clips.csv",
    "pitch_check.json",
    "segments.csv",
    "disagreements.csv",
)


# Clip population


def load_clips(cfg):
    """Every clip left after the whole-clip rules L2, L3 and S6, with its notes and component."""
    v2 = inherited(cfg)
    ds = Secd(v2)
    pins = cfg["receipts"]
    group = {r["unit"]: r["group"] for r in read_table(pins["groups"]["path"])}
    clips = []
    for row in read_table(pins["clips"]["path"]):
        meta = ds.clips[row["clip"]]
        same = (meta["label"], str(meta["notes"][0]), str(meta["notes"][-1]))
        if same != (row["label"], row["low_note"], row["high_note"]):
            raise ValueError("SECD metadata differs from the v2 receipt: " + row["clip"])
        if row["rule"] not in ("", "S3", "S5"):
            continue
        clips.append(
            dict(
                clip=row["clip"],
                source=row["file"],
                sha256=row["sha256"],
                label=row["label"],
                root=row["root"],
                quality=row["quality"],
                inversion=int(row["inversion"]),
                notes=meta["notes"],
                latest=meta["shortest_note"],
                v2_rule=row["rule"],
                component=group[row["clip"]],
                part=part_of(cfg, group[row["clip"]]),
            )
        )
    scored = Counter(c["part"] for c in clips if c["v2_rule"] == "")
    if dict(scored) != cfg["split"]["expected_v2_scored_clips"]:
        raise ValueError(f"Split sizes differ from the protocol: {dict(scored)}")
    return clips


def part_of(cfg, component):
    return "development" if component == cfg["split"]["development_component"] else "confirmation"


def check_sources(cfg):
    """Re-hash every SECD WAV against the v2 inventory, and the metadata against the download."""
    v2 = inherited(cfg)
    files = Secd(v2).files
    inventory = {r["file"]: r["sha256"] for r in read_table(cfg["receipts"]["inventory"]["path"])}
    if set(files) != set(inventory):
        raise ValueError("SECD files differ from the v2 inventory")
    names = sorted(files)
    hashes = pool_map(sha256_file, [str(files[n]) for n in names], cfg["workers"]["secd"], "hash")
    changed = [n for n, h in zip(names, hashes, strict=True) if h != inventory[n]]
    if changed:
        raise ValueError(f"{len(changed)} SECD files changed since v2, e.g. {changed[0]}")
    check_metadata(cfg, v2)
    return len(names)


def check_metadata(cfg, v2):
    """The note lists: unpacked CSVs equal the downloaded ZIPs, which equal the v2 receipt."""
    layout = v2["layout"]
    receipt_path = Path(layout["data_root"]) / "secd" / "download-receipt.json"
    pinned = read_json(cfg["receipts"]["provenance"]["path"])["A0"]["receipt_sha256"]
    if sha256_file(receipt_path) != pinned:
        raise ValueError("The SECD download receipt changed since v2")
    wanted = {Path(f["path"]).name: f["sha256"] for f in read_json(receipt_path)["files"]}
    download = Path(layout["download"].format(dataset="secd"))
    archives = [n for n in v2["datasets"]["secd"]["archives"] if n.endswith("_metadata.zip")]
    for name in ("SECD_Filename_Encoding_Guide.md", *archives):
        if sha256_file(download / name) != wanted[name]:
            raise ValueError("SECD download changed since v2: " + name)
    for name in archives:
        folder = layout["unpacked"].format(dataset="secd", archive_stem=name.removesuffix(".zip"))
        with zipfile.ZipFile(download / name) as archive:
            for path in Path(folder).glob("*.csv"):
                if path.read_bytes() != archive.read(path.name):
                    raise ValueError("Unpacked SECD metadata changed: " + path.name)


# Measurement of one clip


def capped_span(samples, rate, latest, cap):
    """S1 span, then S1b: only frames that end within `cap` seconds of the span start."""
    span = spans.find_span(samples, rate, latest)
    if span is None or cap is None:
        return span
    return spans.find_span(samples, rate, min(latest, span["start"] + cap))


def span_rule(span, cents):
    """'S3', 'S5', 'S5 no estimate' or ''. S3 is decided first, on the capped span."""
    if span is None or span["seconds"] < spans.MIN_SPAN_SECONDS - 1e-9:
        return "S3"
    if cents is None:
        return NO_ESTIMATE
    return "S5" if abs(cents) > spans.MAX_CENTS else ""


def notes_near_maximum(samples, rate, notes, span, cents):
    """Report only (option B): is every measurable note within 20 dB of its own maximum in the
    last 4,096-sample frame of the span? None when no note can be measured."""
    lo, hi = int(round(span["start"] * rate)), int(round(span["end"] * rate))
    starts = np.arange(hi - LEVEL_FRAME, lo - 1, -pitch.HOP)[::-1]
    if not len(starts):
        return None
    window = np.hanning(LEVEL_FRAME + 1)[:-1]
    frames = np.stack([samples[a : a + LEVEL_FRAME] * window for a in starts])
    t = np.arange(LEVEL_FRAME) / rate
    levels = []
    for partials in note_tuning.usable_partials(notes, (hi - lo) / rate, rate).values():
        if partials:
            tuned = np.array(partials) * 2.0 ** (cents / 1200)
            size = np.abs(frames @ np.exp(-2j * np.pi * np.outer(t, tuned)))
            last = 20 * np.log10(np.maximum(size[-1], 1e-12) / np.maximum(size.max(0), 1e-12))
            levels.append(np.median(last))
    return bool(min(levels) >= LEVEL_DB) if levels else None


def measure_clip(task):
    """A5 of one clip for every cap in `caps`: [(span, cents, rule)]."""
    raw = read_source(task["source"])
    if hashlib.sha256(raw).hexdigest() != task["sha256"]:
        raise ValueError("SECD audio changed: " + task["clip"])
    samples, rate = mono(raw)
    result, done = [], {}
    for cap in task["caps"]:
        span = capped_span(samples, rate, task["latest"], cap)
        place = span and (span["start"], span["end"])
        if place not in done:
            cents = None
            if span is not None:
                cents = note_tuning.estimate(samples, rate, task["notes"], *place)["cents"]
            done[place] = cents
        cents = done[place]
        rule = span_rule(span, cents)
        if rule == "" and task["levels"]:
            span["near_maximum"] = notes_near_maximum(samples, rate, task["notes"], span, cents)
        result.append((span, cents, rule))
    return result


def pitch_work(task):
    """K4 with the note-based estimator, everything else as in v2."""
    if not task.get("cents"):
        return v2_pitch.work(task)
    started = time.perf_counter()
    samples, rate = mono(read_source(task["source"]))
    after = moved_estimate(samples, rate, task["notes"], *task["spans"][0], task["cents"])
    return task["id"], after, time.perf_counter() - started


def span_tasks(clips, caps, levels):
    return [
        dict({k: c[k] for k in ("clip", "source", "sha256", "notes", "latest")}, **shared)
        for shared in [dict(caps=caps, levels=levels)]
        for c in clips
    ]


# Scoring


def make_segment(clip, span, cents, rule):
    item = base.segment(
        clip["clip"],
        clip["clip"],
        "chord-clip",
        clip["label"],
        clip["label"],
        span["start"],
        span["end"],
        root=clip["root"],
        inversion=clip["inversion"],
    )
    item.update(audio=clip["sha256"], cents=cents, rule=rule, notes=clip["notes"])
    item.update(low=clip["notes"][0], high=clip["notes"][-1], part=clip["part"])
    # A clip without an estimate is X and stays a loss: it never gets a chroma vector.
    item.update(vector=None, halves=[None, None], kept=0)
    return item


def population(clips, measured):
    """(scored, no estimate, S5) segments, byte-identical audio once. S3 clips are in none."""
    items = [
        make_segment(clip, span, cents, rule)
        for clip, (span, cents, rule) in zip(clips, measured, strict=True)
        if rule != "S3"
    ]
    items = v2_pitch.distinct(items)
    return tuple([s for s in items if s["rule"] == rule] for rule in ("", NO_ESTIMATE, "S5"))


def p1_p4(scored, lost, gates):
    """P1 and P4 over the scored clips plus `lost` clips, which have no vector and never win."""
    clips = scored + [dict(s, vector=None, halves=[None, None]) for s in lost]
    return dict(
        P1=base.p1(base.scored_rows(clips), gates["P1_min_win_share"]),
        P4=v2_pitch.p4(clips, gates["P4_min_win_share_each_half"]),
    )


def clip_tasks(scored, files, tag="clip"):
    return [v2_pitch.halves_task((tag, s["file"]), files[s["file"]], [s], True) for s in scored]


# Development


def choose_cap(candidates, minimum, fallback):
    """The longest candidate whose weaker half reaches `minimum`; otherwise the fallback.

    `candidates`: [(cap or None, first-half share, second-half share)], longest first.
    """
    for cap, first, second in candidates:
        if min(first, second) >= minimum:
            return cap, "longest candidate whose weaker half reaches the minimum"
    return fallback, "no candidate reaches the minimum: fallback"


def development_stage(cfg):
    out = root(cfg)
    refuse_overwrite([out / "development.json", out / CHOICE])
    provenance = begin(cfg)
    require_validated(cfg)
    started, workers = time.perf_counter(), cfg["workers"]["secd"]
    clips = [c for c in load_clips(cfg) if c["part"] == "development"]
    caps, gates = cfg["cap"]["candidates_seconds"], inherited(cfg)["gates"]
    files = {c["clip"]: c["source"] for c in clips}
    measured = pool_map(measure_clip, span_tasks(clips, caps, False), workers, "spans")
    groups, tasks = [], {}
    for i, _ in enumerate(caps):
        scored, lost, detuned = population(clips, [m[i] for m in measured])
        groups.append((scored, lost, detuned))
        for s in scored:  # identical spans of two caps are measured once
            key = (s["file"], s["start"], s["end"])
            tasks[key] = v2_pitch.halves_task(key, files[s["file"]], [s], True)
    vectors = {
        key: value
        for key, value, _ in base.execute(pitch_work, list(tasks.values()), workers, "development")
    }
    rows = []
    for cap, (scored, lost, detuned), i in zip(caps, groups, range(len(caps)), strict=True):
        v2_pitch.attach(scored, [vectors[s["file"], s["start"], s["end"]] for s in scored])
        rules = Counter(m[i][2] or "kept" for m in measured)
        rows.append(dict(cap_seconds=cap, clips_by_rule=dict(rules), **p1_p4(scored, lost, gates)))
    shares = [(r["cap_seconds"], *(r["P4"][h]["win_share"] for h in HALVES)) for r in rows]
    cap, reason = choose_cap(shares, cfg["cap"]["min_weaker_half"], cfg["cap"]["fallback_seconds"])
    run = finish(cfg, provenance, started, workers)
    out.mkdir(parents=True, exist_ok=True)
    record = dict(protocol=PROTOCOL, component=cfg["split"]["development_component"])
    write_json(out / "development.json", dict(record, candidates=rows, run=run))
    write_json(
        out / CHOICE,
        dict(
            record,
            cap_seconds=cap,
            reason=reason,
            min_weaker_half=cfg["cap"]["min_weaker_half"],
            weaker_half_by_candidate=[[c, min(a, b)] for c, a, b in shares],
            development_sha256_lf=base.lf_sha256(out / "development.json"),
            tag_commit=provenance["tag_commit"],
        ),
    )
    return dict(cap_seconds=cap, next="commit " + (out / CHOICE).as_posix())


def committed(path):
    """The file is in HEAD and unchanged since."""
    tracked = base.git("ls-files", "--", Path(path).as_posix())
    return bool(tracked) and not base.git("status", "--porcelain", "--", Path(path).as_posix())


def read_choice(cfg):
    """The committed cap choice and its development candidate; refuses anything else."""
    out = root(cfg)
    if not (out / CHOICE).exists():
        raise FileNotFoundError("Run the development stage first: no " + CHOICE)
    for name in (CHOICE, "development.json"):
        if not committed(out / name):
            raise ValueError(f"Commit {name} unchanged before the confirmation stage")
    choice = read_json(out / CHOICE)
    if choice["development_sha256_lf"] != base.lf_sha256(out / "development.json"):
        raise ValueError("development.json is not the one the cap was chosen from")
    if choice["cap_seconds"] not in cfg["cap"]["candidates_seconds"]:
        raise ValueError("The chosen cap is not a locked candidate")
    rows = read_json(out / "development.json")["candidates"]
    return choice, next(r for r in rows if r["cap_seconds"] == choice["cap_seconds"])


# Confirmation


def a5(cfg, clips, measured, uncapped_short, floor):
    """A5 over all clips of both parts, with the chosen cap."""
    seconds, count, moved = Counter(), Counter(), Counter()
    window, by_part = 0.0, Counter()
    for clip, (span, _, rule) in zip(clips, measured, strict=True):
        count[rule or "kept"] += 1
        seconds[rule or "kept"] += span["seconds"] if span else 0.0
        if rule == "":
            window += span["window_inside_seconds"]
            by_part[clip["part"]] += span["seconds"]
        moved[f"v2 {clip['v2_rule'] or 'kept'} -> v2.2 {rule or 'kept'}"] += 1
    remaining = seconds["kept"] / 3600
    s5_before = {c["clip"] for c in clips if c["v2_rule"] == "S5"}
    s5_after = {c["clip"] for c, m in zip(clips, measured) if m[2] in ("S5", NO_ESTIMATE)}
    return dict(
        status="fail" if remaining < floor else "pass",
        minimum_hours=floor,
        remaining_hours=remaining,
        remaining_hours_by_part={k: v / 3600 for k, v in sorted(by_part.items())},
        hours_with_nnls_window_inside=window / 3600,
        hours_by_rule={k: v / 3600 for k, v in sorted(seconds.items())},
        clips_by_rule=dict(sorted(count.items())),
        clips_removed_by_the_cap_alone=count["S3"] - uncapped_short,
        clips_with_a_different_S5_result_than_v2=len(s5_before ^ s5_after),
        v2_rule_to_v22_rule=dict(sorted(moved.items())),
    )


def control_plans(cfg, scored, lost):
    """K1 from scored clips; K4 from scored and no-estimate clips outside the v2 K4 draw."""
    v2 = inherited(cfg)
    controls, seed = v2["controls"], v2["seed"]
    used = read_json(cfg["receipts"]["pitch_check"]["path"])["controls"]["K4"]["rows"]
    used = {row["file"] for row in used}
    limits = controls["K1_note_range"]
    eligible = {s["file"]: [s] for s in scored if v2_pitch.within_k1_range(s, limits)}
    fresh = sorted(s["file"] for s in scored + lost if s["file"] not in used)
    for name, size in (("K1", len(eligible)), ("K4", len(fresh))):
        if size < controls[name + "_files"]:
            raise ValueError(f"STOP: only {size} clips are available for {name}")
    names = sample(fresh, controls["K4_files"], seed)
    draws = np.random.default_rng(seed).choice(controls["K4_cents"], len(names))
    k4_plan = {name: int(cents) for name, cents in zip(names, draws)}
    return base.shift_plan(eligible, controls["K1_files"], seed), k4_plan


def k4(plan, before, after, tolerance, minimum):
    """Plain differences, no wrap-around; a missing estimate on either side is a miss."""
    rows = []
    for name, cents in plan.items():
        a, b = before[name], after[name]
        known = a is not None and b is not None
        moved = known and abs(b - a - cents) <= tolerance
        rows.append(dict(file=name, applied_cents=cents, before=a, after=b, moved=moved))
    share = sum(r["moved"] for r in rows) / len(rows)
    return dict(
        clips=len(rows),
        moved_share=share,
        minimum=minimum,
        tolerance_cents=tolerance,
        no_estimate=sum(r["before"] is None or r["after"] is None for r in rows),
        valid=share >= minimum,
        rows=rows,
    )


def k2(scored, seed, gates):
    """Extended K2: with wrong labels P1 and each half of P4 must all fail."""
    result = p1_p4(base.wrong_pairs(scored, seed), [], gates)
    held = [result["P1"]["holds"], *(result["P4"][h]["holds"] for h in HALVES)]
    return dict(on_wrong_labels=result, valid=not any(held))


def together(a, b):
    """Win counts of two disjoint clip sets (report only)."""
    wins, clips = a["wins"] + b["wins"], a["segments"] + b["segments"]
    return dict(segments=clips, wins=wins, win_share=wins / clips if clips else None)


def evaluate(cfg, scored, lost, detuned, plans, results, development):
    """Gates, controls and report-only figures of the confirmation part (pure bookkeeping)."""
    v2 = inherited(cfg)
    gates, controls = v2["gates"], v2["controls"]
    measured = {identity: value for identity, value, _ in results}
    v2_pitch.attach(scored, [measured["clip", s["file"]] for s in scored])
    k1_plan, k4_plan = plans
    pool = {s["file"]: [s] for s in scored}
    shifted = {name: [v for v, _ in measured["K1", name]] for name in k1_plan}
    before = {s["file"]: s["cents"] for s in scored + lost}
    after = {name: measured["K4", name] for name in k4_plan}
    main = p1_p4(scored, lost, gates)
    result = dict(gates=dict(main, P3=v2_pitch.p3("secd", scored)))
    result["controls"] = dict(
        K1=base.k1(k1_plan, pool, None, shifted, controls["K1_min_followed_share"]),
        K2=k2(scored, v2["seed"], gates),
        K4=k4(
            k4_plan,
            before,
            after,
            controls["K4_tolerance_cents"],
            controls["K4_min_moved_share"],
        ),
    )
    result["gates_hold"] = all(gate["holds"] for gate in result["gates"].values())
    rows = base.scored_rows(scored + lost)
    near = [s["near_maximum"] for s in scored if s.get("near_maximum") is not None]
    result["report_only"] = dict(
        base.report(rows),
        no_estimate_counted_as_losses=len(lost),
        with_every_S5_clip_lost=p1_p4(scored, lost + detuned, gates),
        development=dict(P1=development["P1"], P4=development["P4"]),
        all_clips=dict(
            P1=together(main["P1"], development["P1"]),
            **{h: together(main["P4"][h], development["P4"][h]) for h in HALVES},
        ),
        every_note_within_20_dB_of_its_maximum_at_the_end=dict(
            clips=len(near), share=sum(near) / len(near) if near else None
        ),
        weakest_chord_note_share=v2_pitch.weakest_note(scored),
    )
    return result, rows


def clip_rows(clips, measured):
    rows = []
    for clip, (span, cents, rule) in zip(clips, measured, strict=True):
        span = span or {}
        row = {k: clip[k] for k in ("clip", "source", "label", "component", "part", "v2_rule")}
        row.update(rule=rule, start_s=span.get("start", ""), end_s=span.get("end", ""))
        row.update(kept_seconds=span.get("seconds", ""))
        row.update(tuning_cents="" if cents is None else cents, sha256=clip["sha256"])
        rows.append(row)
    return rows


def segment_table(scored, lost):
    table = v2_pitch.segment_rows(scored + lost)
    for row, s in zip(table, scored + lost, strict=True):
        row["tuning"] = "no estimate" if s["cents"] is None else round(s["cents"], 2)
    return table


def confirmation_stage(cfg):
    out = root(cfg)
    refuse_overwrite(out / name for name in CONFIRMATION_FILES)
    provenance = begin(cfg)
    require_validated(cfg)
    choice, development = read_choice(cfg)
    started, workers = time.perf_counter(), cfg["workers"]["secd"]
    rehashed = check_sources(cfg)
    clips, cap = load_clips(cfg), choice["cap_seconds"]
    pairs = pool_map(measure_clip, span_tasks(clips, [None, cap], True), workers, "A5")
    measured = [pair[1] for pair in pairs]
    uncapped_short = sum(pair[0][2] == "S3" for pair in pairs)
    timing = a5(
        cfg,
        clips,
        measured,
        uncapped_short,
        inherited(cfg)["thresholds"]["A5_min_hours_after_masks"],
    )
    timing.update(cap_seconds=cap, audio_files_rehashed=rehashed)
    if timing["status"] == "pass":
        chosen = [i for i, c in enumerate(clips) if c["part"] == "confirmation"]
        scored, lost, detuned = population(
            [clips[i] for i in chosen], [measured[i] for i in chosen]
        )
        near = {clips[i]["clip"]: (measured[i][0] or {}).get("near_maximum") for i in chosen}
        for s in scored:
            s["near_maximum"] = near[s["file"]]
        plans = control_plans(cfg, scored, lost)
        files = {c["clip"]: c["source"] for c in clips}
        tasks = confirmation_tasks(scored, lost, files, plans)
        results = base.execute(pitch_work, tasks, workers, "confirmation")
        result, rows = evaluate(cfg, scored, lost, detuned, plans, results, development)
    run = finish(cfg, provenance, started, workers)
    write_rows(out / "clips.csv", clip_rows(clips, measured))
    if timing["status"] == "pass":
        write_rows(out / "segments.csv", segment_table(scored, lost))
        base.write_table(out / "disagreements.csv", base.disagreement_rows(rows))
        write_json(
            out / "pitch_check.json", dict(protocol=PROTOCOL, cap_seconds=cap, **result, run=run)
        )
    write_json(out / "timing.json", dict(protocol=PROTOCOL, **timing, run=run))
    return dict(A5=timing["status"], wall_seconds=run["wall_seconds"], written=out.as_posix())


def confirmation_tasks(scored, lost, files, plans):
    k1_plan, k4_plan = plans
    by_name = {s["file"]: s for s in scored + lost}
    tasks = clip_tasks(scored, files)
    for name, k in k1_plan.items():
        tasks.append(base.make_task(("K1", name), files[name], [by_name[name]], k))
    for name, cents in k4_plan.items():
        s = by_name[name]
        task = dict(id=("K4", name), source=files[name], spans=[(s["start"], s["end"])])
        tasks.append(dict(task, cents=cents, notes=s["notes"]))
    return tasks
