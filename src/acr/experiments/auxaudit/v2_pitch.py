"""AUX-AUDIT-v2 A8: P1, P3, P4 and controls K1, K2, K4 per dataset, and the shared K3.

The chroma feature, scoring and tie rule are the v1.2.1 functions. `smoke` measures times and
shapes on a few files read straight from the downloads; no vector or estimate leaves its workers.
"""

from collections import defaultdict
import math
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256
from acr.common.io import write_json, write_rows
from acr.data.auxaudit import isolated, pitch, secd, spans
from acr.data.auxaudit.filter_memo import reused_filters
from acr.data.auxaudit.labels import TONES
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit.common import sample
from acr.experiments.auxaudit.v2_audit import (
    DATASETS,
    audio_hashes,
    begin,
    passed_a0_to_a6,
    read_source,
    read_table,
    refuse_overwrite,
    reports,
)

ROOTS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PITCH_FILES = ("pitch_check.json", "segments.csv", "disagreements.csv")


# Segments and tasks


def load_segments(rows):
    """clips.csv rows -> (scored segments, segments excluded only by S5, name -> file)."""
    kept, detuned, files = [], [], {}
    for row in rows:
        if row["rule"] not in ("", "S5"):
            continue
        item = base.segment(
            row["clip"],
            row["clip"],
            "chord-clip",
            row["label"],
            row["label"],
            row["start_s"],
            row["end_s"],
            root=row["root"],
            inversion=int(row["inversion"]) if row["inversion"] else None,
        )
        item.update(
            audio=row["sha256"],
            group=row["group"],
            cents=int(row["tuning_cents"]),
            low=int(row["low_note"]) if row["low_note"] else None,
            high=int(row["high_note"]) if row["high_note"] else None,
            non_vibrato=row["non_vibrato"] == "1",
        )
        files[item["file"]] = row["file"]
        (kept if row["rule"] == "" else detuned).append(item)
    return kept, detuned, files


def distinct(segments):
    base.deduplicate(segments, {s["file"]: s["audio"] for s in segments})
    return [s for s in segments if s["duplicate_of"] is None]


def halves_task(identity, source, group, onset_mask):
    """One file: every span with its two halves (P4)."""
    parts = [part for s in group for part in spans.halves(s["start"], s["end"])]
    return dict(id=identity, source=source, spans=parts, onset_mask=onset_mask, shift=0)


def within_k1_range(segment, limits):
    """v1.2.1 R5; a guitar clip has no note list and lies inside (S6)."""
    return segment["low"] is None or (limits[0] <= segment["low"] and segment["high"] <= limits[1])


def control_plans(cfg, scored):
    """K1 clip -> shift and K4 clip -> cents, drawn with the seed; too few clips stops the run."""
    controls, seed = cfg["controls"], cfg["seed"]
    eligible = {s["file"]: [s] for s in scored if within_k1_range(s, controls["K1_note_range"])}
    everything = sorted(s["file"] for s in scored)
    for name, size, wanted in (
        ("K1", len(eligible), controls["K1_files"]),
        ("K4", len(everything), controls["K4_files"]),
    ):
        if size < wanted:
            raise ValueError(f"STOP: only {size} clips are available for {name}")
    k1_plan = base.shift_plan(eligible, controls["K1_files"], seed)
    names = sample(everything, controls["K4_files"], seed)
    draws = np.random.default_rng(seed).choice(controls["K4_cents"], len(names))
    return k1_plan, {name: int(cents) for name, cents in zip(names, draws)}


def detuned_estimate(task):
    """K4: resample by a known number of cents and estimate the tuning again (S5 method)."""
    started = time.perf_counter()
    samples, rate = mono(read_source(task["source"]))
    samples, ratio = pitch.pitch_shift(samples, task["cents"] / 100)
    start, end = (t / ratio for t in task["spans"][0])
    estimate = spans.tuning_cents(samples, rate, start, end)
    return task["id"], estimate, time.perf_counter() - started


def work(task):
    if task.get("cents"):
        return detuned_estimate(task)
    with reused_filters():
        return base.measure(task)


def dataset_tasks(scored, files, k1_plan, k4_plan):
    by_name = {s["file"]: s for s in scored}
    tasks = [halves_task(("clip", s["file"]), files[s["file"]], [s], True) for s in scored]
    for name, k in k1_plan.items():
        tasks.append(base.make_task(("K1", name), files[name], [by_name[name]], k))
    for name, cents in k4_plan.items():
        s = by_name[name]
        span = [(s["start"], s["end"])]
        tasks.append(dict(id=("K4", name), source=files[name], spans=span, cents=cents))
    return tasks


# Gates and controls


def attach(scored, measured):
    """`measured`: segment index -> [(vector, kept)] for the full span and both halves."""
    for s, parts in zip(scored, measured, strict=True):
        (s["vector"], s["kept"]), s["halves"] = parts[0], [v for v, _ in parts[1:]]


def p4(scored, minimum):
    """P1 on the first and on the second half of every span; each must reach the minimum."""
    halves = {
        name: base.p1(base.scored_rows([dict(s, vector=s["halves"][i]) for s in scored]), minimum)
        for i, name in enumerate(("first_half", "second_half"))
    }
    return dict(**halves, holds=all(half["holds"] for half in halves.values()))


def group_names(dataset, segment):
    if dataset == "secd":
        return (
            f"quality {segment['quality']} inversion {segment['inversion']}",
            f"root {segment['root']}",
        )
    return (segment["group"],)


def expected_groups(dataset):
    """Every P3 group the locked labels leave: SECD 24 + 12 roots, isolated 24 folders x 2."""
    if dataset != "secd":
        return [
            f"{root}{kind} {split}"
            for split in isolated.CARD_SLOW
            for root in ROOTS
            for kind in ("", "m")
        ]
    names = [f"root {root}" for root in ROOTS]
    for quality in dict.fromkeys(secd.QUALITIES.values()):
        for inversion, tone in enumerate(TONES[quality]):
            others = [t for i, t in enumerate(TONES[quality]) if i != inversion]
            if not secd.same_notes_as_another(0, quality, [tone, *(12 + t for t in others)]):
                names.append(f"quality {quality} inversion {inversion}")
    return names


def p3(dataset, scored):
    groups = defaultdict(list)
    for s in scored:
        for name in group_names(dataset, s):
            groups[name].append(s)
    expected = set(expected_groups(dataset))
    unexpected = sorted(set(groups) - expected)
    if unexpected:
        raise ValueError("Unexpected P3 groups: " + ", ".join(unexpected[:5]))
    flagged = sorted(name for name, group in groups.items() if base.group_flagged(group))
    missing = sorted(expected - set(groups))
    return dict(
        groups=len(groups),
        expected_groups=len(expected),
        group_sizes={name: len(group) for name, group in sorted(groups.items())},
        complete=not missing,
        missing_groups=missing,
        flagged_groups=flagged,
        holds=bool(groups) and not flagged,
    )


def k4(plan, before, after, tolerance, minimum):
    rows = [
        dict(
            file=name,
            applied_cents=cents,
            before=before[name],
            after=after[name],
            moved=spans.cents_moved(before[name], after[name], cents, tolerance),
        )
        for name, cents in plan.items()
    ]
    share = sum(r["moved"] for r in rows) / len(rows) if rows else None
    plain = [abs(r["after"] - r["before"] - r["applied_cents"]) <= tolerance for r in rows]
    return dict(
        clips=len(rows),
        moved_share=share,
        minimum=minimum,
        tolerance_cents=tolerance,
        valid=share is not None and share >= minimum,
        moved_share_without_wraparound_not_gated=sum(plain) / len(rows) if rows else None,
        rows=rows,
    )


def weakest_note(scored):
    """Report only: quantiles of the smallest chord-note share of the chroma, per half."""
    result = {}
    for i, name in enumerate(("first_half", "second_half")):
        shares = [min(s["halves"][i][pc] for pc in s["set"]) for s in scored if _heard(s, i)]
        result[name] = {
            str(q): float(np.quantile(shares, q)) for q in (0, 0.05, 0.25, 0.5) if shares
        }
    return result


def card_slow_split(scored):
    """Report only (v2.1): win share of each half, card-slow strums against all other clips."""
    result = {}
    for name, slow in (("card_slow_numbers", True), ("all_other_numbers", False)):
        clips = [s for s in scored if isolated.card_slow(s["file"]) == slow]
        result[name] = dict(clips=len(clips))
        for i, half in enumerate(("first_half", "second_half")):
            wins = sum(pitch.judge(s["halves"][i], s["set"])["win"] for s in clips)
            result[name][half + "_win_share"] = wins / len(clips) if clips else None
    return result


def _heard(segment, half):
    return segment["halves"][half] is not None


def p1_with_detuned_lost(gate, detuned):
    """Report only: P1 when every S5-excluded clip counts as a loss (duplicates once)."""
    extra = len(distinct(detuned))
    total = gate["segments"] + extra
    share = gate["wins"] / total if total else None
    return dict(excluded=extra, segments=total, wins=gate["wins"], win_share=share)


def evaluate(cfg, dataset, scored, detuned, plans, results):
    """All gates and per-dataset controls from measured vectors (pure bookkeeping)."""
    gates, controls = cfg["gates"], cfg["controls"]
    measured = {identity: value for identity, value, _ in results}
    attach(scored, [measured["clip", s["file"]] for s in scored])
    rows = base.scored_rows(scored)
    pool = {s["file"]: [s] for s in scored}
    k1_plan, k4_plan = plans
    shifted = {name: [v for v, _ in measured["K1", name]] for name in k1_plan}
    result = dict(
        gates=dict(
            P1=base.p1(rows, gates["P1_min_win_share"]),
            P2="not applicable: one chord per clip",
            P3=p3(dataset, scored),
            P4=p4(scored, gates["P4_min_win_share_each_half"]),
        ),
        controls=dict(
            K1=base.k1(k1_plan, pool, None, shifted, controls["K1_min_followed_share"]),
            K2=base.k2(scored, cfg["seed"], gates["P1_min_win_share"]),
            K4=k4(
                k4_plan,
                {s["file"]: s["cents"] for s in scored},
                {name: measured["K4", name] for name in k4_plan},
                controls["K4_tolerance_cents"],
                controls["K4_min_moved_share"],
            ),
        ),
    )
    result["gates_hold"] = all(result["gates"][name]["holds"] for name in ("P1", "P3", "P4"))
    report = base.report(rows)
    report["P1_if_every_S5_clip_lost"] = p1_with_detuned_lost(result["gates"]["P1"], detuned)
    report["clips_over_33_cents"] = len(detuned)
    report["weakest_chord_note_share"] = weakest_note(scored)
    non_vibrato = [r for r in rows if r["non_vibrato"]]
    report["P1_non_vibrato_only"] = base.p1(non_vibrato, gates["P1_min_win_share"])
    if dataset == "isolated-guitar-chords":
        report["halves_by_card_slow_strum"] = card_slow_split(scored)
    result["report_only"] = report
    return result, rows


# Stages


def pitch_stage(cfg, dataset):
    """P1, P3, P4, K1, K2 and K4 for one dataset that has passed A0-A6."""
    out = reports(cfg, dataset)
    refuse_overwrite(out / name for name in PITCH_FILES)
    provenance = begin(cfg)
    status = passed_a0_to_a6(cfg, dataset)
    if status is None or any(s not in ("pass", "mask", "not_applicable") for s in status.values()):
        raise ValueError(f"{dataset} has not passed A0-A6: {status}")
    started = time.perf_counter()
    kept, detuned, files = load_segments(read_table(out / "clips.csv"))
    scored = distinct(kept)
    plans = control_plans(cfg, scored)
    tasks = dataset_tasks(scored, files, *plans)
    workers = cfg["workers"][dataset]
    results = base.execute(work, tasks, workers, "pitch " + dataset)
    result, rows = evaluate(cfg, dataset, scored, detuned, plans, results)
    wall = time.perf_counter() - started
    provenance.update(
        workers=workers,
        wall_seconds=round(wall, 1),
        cap_minutes=cfg["cap_minutes"],
        within_cap=wall <= cfg["cap_minutes"] * 60,
        audio_tasks=len(tasks),
        clips=len(kept),
        scored_once=len(scored),
    )
    write_rows(out / "segments.csv", segment_rows(scored))
    base.write_table(out / "disagreements.csv", base.disagreement_rows(rows))
    write_json(out / "pitch_check.json", dict(protocol=cfg["protocol"], **result, run=provenance))
    return dict(dataset=dataset, wall_seconds=round(wall, 1), written=out.as_posix())


def segment_rows(scored):
    """v1.2.1 segment table plus the win of each half."""
    table = base.segment_rows([dict({"octave": None}, **s) for s in scored])
    for row, s in zip(table, scored, strict=True):
        for name, vector in zip(("first_half_win", "second_half_win"), s["halves"]):
            row[name] = int(pitch.judge(vector, s["set"])["win"])
    return table


def k3_inputs(cfg):
    pin = cfg["guitarset"]["split_pin"]
    if lf_sha256(pin["path"]) != pin["sha256_lf"]:
        raise ValueError("Pinned input differs: " + pin["path"])
    segments, files, _ = base.load_guitarset(cfg)
    return segments, files


def evaluate_k3(cfg, segments, measured):
    gates = cfg["gates"]
    for name, group in base.by_file(segments).items():
        parts = measured[name]
        attach(group, [parts[i : i + 3] for i in range(0, len(parts), 3)])
    scored = [s for s in segments if s["duplicate_of"] is None]
    result = dict(
        P1=base.p1(base.scored_rows(scored), gates["P1_min_win_share"]),
        P2=base.p2(base.p2_pool(segments, 1), gates["P2_max_flagged_share"]),
        P4=p4(scored, gates["P4_min_win_share_each_half"]),
    )
    return dict(result, valid=all(gate["holds"] for gate in result.values()))


def k3_stage(cfg):
    """K3 on GuitarSet train comp, players 00-03; independent of both datasets."""
    out = Path(cfg["layout"]["reports_root"]) / "k3.json"
    refuse_overwrite([out])
    provenance = begin(cfg)
    started = time.perf_counter()
    segments, files = k3_inputs(cfg)
    base.deduplicate(segments, base.hash_files(files))
    tasks = [
        halves_task(name, files[name], group, False)
        for name, group in base.by_file(segments).items()
    ]
    results = base.execute(work, tasks, cfg["workers"]["k3"], "K3")
    result = evaluate_k3(cfg, segments, {name: vectors for name, vectors, _ in results})
    wall = round(time.perf_counter() - started, 1)
    provenance.update(workers=cfg["workers"]["k3"], wall_seconds=wall, recordings=len(tasks))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, dict(protocol=cfg["protocol"], K3=result, run=provenance))
    return dict(wall_seconds=wall, written=out.as_posix())


# Smoke


_warm = []


def smoke_clip(task):
    """Seconds of each step for one clip; vectors and estimates are dropped here."""
    if not _warm:
        _warm.append(True)
        smoke_clip(task)  # compile and fill caches once per worker, untimed
    seconds, source = {}, task["source"]
    started = time.perf_counter()
    audio_hashes(read_source(source))
    seconds["A2_hash"] = time.perf_counter() - started
    started = time.perf_counter()
    samples, rate = mono(read_source(source))
    span = spans.find_span(samples, rate)
    if span is not None:
        spans.tuning_cents(samples, rate, span["start"], span["end"])
    seconds["A5_span"] = time.perf_counter() - started
    if span is None:
        return task["id"], seconds, []
    segment = [dict(span, type="chord-clip")]
    _, vectors, seconds["pitch"] = work(halves_task("s", source, segment, True))
    _, _, seconds["K1"] = work(base.make_task("s", source, segment, 1))
    k4_task = dict(id="s", source=source, spans=[(span["start"], span["end"])], cents=20)
    _, _, seconds["K4"] = detuned_estimate(k4_task)
    return task["id"], seconds, [None if v is None else v.shape for v, _ in vectors]


def smoke_k3(task):
    """`work` with the vectors dropped inside the worker."""
    if not _warm:
        _warm.append(True)
        work(task)
    _, vectors, seconds = work(task)
    return task["id"], [None if v is None else v.shape for v, _ in vectors], seconds


def smoke_sources(cfg, dataset):
    """Every audio clip of a dataset: a path, or [archive, member] of a download ZIP."""
    folder = Path(cfg["layout"]["download"].format(dataset=dataset))
    archives = [n for n in cfg["datasets"][dataset]["archives"] if "_metadata" not in n]
    if not archives:
        paths = sorted((folder / "data").rglob("*.wav"))
        return [p.as_posix() for p in paths if isolated_chord(p.relative_to(folder / "data"))]
    found = []
    for name in archives:
        with zipfile.ZipFile(folder / name) as archive:
            found.extend(
                [(folder / name).as_posix(), member]
                for member in sorted(archive.namelist())
                if member.endswith(".wav") and not secd.is_junk(member)
            )
    return found


def isolated_chord(relative):
    return not isolated.parse_path(relative.as_posix())["rule"]


def smoke(cfg, per_dataset=120, recordings=12):
    """Times and shapes only, in one pool of 6 workers as in the parallel real run."""
    with tempfile.TemporaryDirectory() as folder:
        return _smoke(cfg, per_dataset, recordings, Path(folder))


def copied(sources, folder):
    """The chosen clips as plain files, as the real run reads them after A1."""
    paths = []
    for source in sources:
        if not isinstance(source, str):
            target = folder / f"{len(list(folder.iterdir())):05d}.wav"
            target.write_bytes(read_source(source))
            source = target.as_posix()
        paths.append(source)
    return paths


def _smoke(cfg, per_dataset, recordings, folder):
    tasks, totals = [], {}
    for dataset in DATASETS:
        sources = smoke_sources(cfg, dataset)
        totals[dataset] = len(sources)
        step = math.ceil(len(sources) / per_dataset)
        for i, source in enumerate(copied(sources[::step], folder)):
            tasks.append(dict(id=(dataset, i), source=source, spans=[(0, 1)]))
    segments, files = k3_inputs(cfg)
    groups = base.by_file(segments)
    chosen = sorted(groups)[:: math.ceil(len(groups) / recordings)]
    k3_tasks = [halves_task(name, files[name], groups[name], False) for name in chosen]
    started = time.perf_counter()
    results = base.execute(smoke_clip, tasks, 6, "smoke clips")
    k3_results = base.execute(smoke_k3, k3_tasks, 6, "smoke K3")
    wall = time.perf_counter() - started
    size = cfg["controls"]
    table = {}
    for dataset in DATASETS:
        rows = [(s, shapes) for (name, _), s, shapes in results if name == dataset]
        mean = {
            step: float(np.mean([s[step] for s, _ in rows if step in s])) for step in rows[0][0]
        }
        workers = cfg["workers"][dataset]
        total = totals[dataset] * mean["pitch"]
        total += size["K1_files"] * mean["K1"] + size["K4_files"] * mean["K4"]
        files_total = totals[dataset] * (mean["A2_hash"] + mean["A5_span"])
        table[dataset] = dict(
            clips_upper_bound=totals[dataset],
            smoke_clips=len(rows),
            workers=workers,
            mean_seconds={step: round(value, 4) for step, value in mean.items()},
            vector_shapes=sorted({str(shape) for _, shapes in rows for shape in shapes}),
            extrapolated_pitch_minutes=round(total / workers / 60, 1),
            extrapolated_A2_A5_minutes=round(files_total / workers / 60, 1),
        )
    labelled = sum(b - a for name in chosen for a, b in _spans(groups[name]))
    everything = sum(b - a for group in groups.values() for a, b in _spans(group))
    minutes = sum(r[2] for r in k3_results) * everything / labelled / cfg["workers"]["k3"] / 60
    table["k3"] = dict(
        recordings=len(groups),
        smoke_recordings=len(chosen),
        workers=cfg["workers"]["k3"],
        vector_shapes=sorted({str(shape) for r in k3_results for shape in r[1]}),
        extrapolated_pitch_minutes=round(minutes, 1),
    )
    longest = max(row["extrapolated_pitch_minutes"] for row in table.values())
    return dict(
        note="time and shapes only; no score, label fit or tuning estimate was computed or kept",
        stages=table,
        smoke_wall_seconds=round(wall, 1),
        extrapolated_pitch_stage_minutes=longest,
        cap_minutes=cfg["cap_minutes"],
        within_cap=longest <= cfg["cap_minutes"],
        environment=base.environment(),
    )


def _spans(group):
    return [(s["start"], s["end"]) for s in group]
