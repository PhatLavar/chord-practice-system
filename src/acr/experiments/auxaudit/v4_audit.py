"""AUX-AUDIT-v4 parts A and C to F, for one dataset at a time.

Every part starts with `v4_common.gate`: part B complete, made with this code, and valid for the
dataset. Chroma, pitch vectors and notes stay in the Git-ignored work folder; receipts hold numbers
and recording names.
"""

import time

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data import nnls
from acr.data.auxaudit import bpsd, jazzsamba, meters, pitch, played, rwc
from acr.data.auxaudit.archive import file_digests
from acr.data.clip_cache import FRAME_SECONDS
from acr.experiments.auxaudit import pitch_check, v3_audit, v3_common, v4_data
from acr.experiments.auxaudit import v4_common as common
from acr.experiments.auxaudit.v3_audit import KINDS, frame_times, label_frames
from acr.experiments.auxaudit.v3_common import Halt, Stopped, pooled
from acr.experiments.auxaudit.v4_meters import dealt, drawable, wins
from acr.experiments.f_aam import mixes
from acr.experiments.f_aam import run as stage
from acr.experiments.f_aux.cache import extract_waves
from acr.experiments.f_aux.check import gate as level_gate

OK, REJECT, INCONCLUSIVE = "ok", "REJECT", "INCONCLUSIVE"
RESULTS = (OK, REJECT, INCONCLUSIVE)


def opened(cfg, dataset, receipts):
    """The dataset after a check of every pin; the BPSD ZIP must still be the downloaded one."""
    data = v4_data.open_dataset(cfg, dataset)
    archive = receipts["download"].get("archive")
    if archive and file_digests(data.archive)[1] != archive["sha256"]:
        raise Stopped("the ZIP is not the downloaded one")
    return data


def counts(rows):
    return {name: sum(row["result"] == name for row in rows) for name in RESULTS}


def hours(seconds):
    return round(seconds / 3600, 3)


# A. Labels -----------------------------------------------------------------------------------


def seconds_by_kind(chords):
    """Seconds per N, X and chord type of [(start, end, label)]."""
    result = dict.fromkeys((*KINDS, "X"), 0.0)
    for start, end, label in chords:
        result[label.split(":")[-1]] += end - start
    return result


def labels_part(cfg, dataset, clock, workers=None):
    receipts = common.gate(cfg, "A", dataset)
    data, rows = opened(cfg, dataset, receipts), []
    before = dict.fromkeys((*KINDS, "X"), 0.0)
    short, copied = dict(chords=0, shorter_than_half_a_second=0), {}
    for rid in data.ids:
        written = data.written(rid)
        for kind, seconds in seconds_by_kind(written).items():
            before[kind] += seconds
        short["chords"] += len(written)
        short["shorter_than_half_a_second"] += sum(b - a < 0.5 for a, b, _ in written)
        if dataset == "bpsd":
            group = data.group(rid)
            copied[group] = copied.get(group, 0.0) + data.changes(rid)[1]
        rows.append(
            dict(
                recording=rid,
                piece=data.piece(rid),
                group=data.group(rid),
                chords=len(written),
                last_label=round(written[-1][1], 3),
                **{k: round(v, 3) for k, v in seconds_by_kind(data.chords(rid)).items()},
            )
        )
    songs = {data.piece(rid): (data.title(rid), "") for rid in data.ids}
    split = v3_common.billboard_split(cfg["v3"])
    same = rwc.overlap(songs, {row["id"]: (row["title"], "") for row in split})
    sealed = {row["id"] for row in split if row["partition"] != "train_labeled"}
    matches = [list(pair) for pairs in same for pair in pairs]
    if any(other in sealed for _, other in matches):
        raise Stopped(f"a title of Billboard's sealed parts is among the songs: {matches}")
    after = {kind: sum(row[kind] for row in rows) for kind in before}
    return common.write_receipt(
        cfg,
        "A",
        "complete",
        dataset,
        clock,
        rows=rows,
        recordings=len(rows),
        pieces=len({row["piece"] for row in rows}),
        groups={g: sum(r["group"] == g for r in rows) for g in sorted({r["group"] for r in rows})},
        hours_as_written={k: hours(v) for k, v in before.items()},
        hours_after_the_rules={k: hours(v) for k, v in after.items()},
        labelled_hours=hours(sum(v for k, v in after.items() if k != "X")),
        short_chords=short,
        copied_seconds={k: round(v) for k, v in copied.items()},
        same_title_as_a_billboard_training_song=matches,
    )


# C. Files, level, tuning, MIDI ---------------------------------------------------------------


def features_task(task):
    """One decoding for everything that needs the sound: facts, tuning, silence and chroma."""
    path, source, places, tools = task
    started, found = time.perf_counter(), {}

    def waves():
        try:
            raw = mixes.read(source)
            samples, rate = mixes.decode(raw)
        except ValueError as error:
            found.update(error=str(error))
            return
        found.update(mixes.facts(raw, samples, rate))
        if found["finite"]:
            mono = samples.mean(axis=1)
            whole, thirds = played.tuning_by_thirds(mono, rate)
            runs = [bpsd.zero_run(samples, rate, place) for place in places]
            found.update(cents=whole, cents_of_thirds=thirds, zero_runs=runs)
            yield "x", mono, rate

    chroma = dict(extract_waves(waves(), tools, stride=1))
    stage.save(path, chroma, dict(found, seconds=time.perf_counter() - started))


def silent_places(data, rid):
    return [place for place, _ in data.changes(rid)[0]] if data.name == "bpsd" else []


def read_features(cfg, data, ids, tools, label, workers, clock):
    folder = common.work_folder(cfg, data.name, "recordings")
    tasks = [
        (str(folder / rid), data.source(rid), silent_places(data, rid), tools)
        for rid in ids
        if not stage.done(folder / rid)
    ]
    stage.work(features_task, tasks, workers, label, clock)
    return folder


def file_reasons(facts, last_label, rules):
    """Why the file itself rejects a recording; v3's rules, and the audio must cover the labels."""
    reasons = v3_audit.file_reasons(facts, facts.get("duration"), rules)
    if facts.get("duration", np.inf) < last_label - rules["length_seconds"]:
        reasons.append(f"{facts['duration']:.2f} s of audio, labels until {last_label:.2f} s")
    return reasons


def midi_reasons(strengths, seconds, shift, rules):
    """Why the piano MIDI does not show what is heard."""
    reasons = []
    if strengths < rules["minimum_key_strengths"]:
        reasons.append("MIDI: few key strengths")
    if seconds is None or abs(seconds) > rules["notes_fit_seconds"]:
        reasons.append("MIDI: another time than the mixture")
    if shift != 0:
        reasons.append("MIDI: another pitch than the mixture")
    return reasons


def midi_task(task):
    data, rid, chroma = task
    notes = data.notes(rid)
    seconds, shift = played.notes_fit(played.note_grid(notes, len(chroma)), meters.shape(chroma))
    grid = played.off_grid([note[0] for note in notes], data.bars(rid))
    return dict(
        notes=len(notes), strengths=len({n[3] for n in notes}), seconds=seconds, shift=shift
    ) | dict(grid=grid)


def trial(cfg, data, tools, workers, clock):
    """Five recordings through the slow steps: seconds only, no score is kept."""
    path = common.work_folder(cfg, data.name, ".") / "trial.json"
    if path.is_file():
        return read_json(path)
    count = cfg["compute"]["trial_recordings"]
    chosen = data.ids[:: max(1, len(data.ids) // count)][:count]
    folder = read_features(cfg, data, chosen, tools, "trial features", workers, clock)
    length = {rid: data.written(rid)[-1][1] for rid in data.ids}
    usable = [rid for rid in chosen if stage.record(folder / rid).get("finite")]
    if not usable:
        raise Stopped("none of the trial recordings can be read")
    minimum = cfg["v3"]["parts"]["B"]["minimum_changes_per_third"]
    heard, everything = sum(length[rid] for rid in usable), sum(length.values())
    rate = dict(features=sum(stage.record(folder / rid)["seconds"] for rid in usable) / heard)
    started = time.perf_counter()
    for rid in usable:
        timing_task((stage.arrays(folder / rid)["x"], data.segments(rid), minimum))
    rate["timing"] = (time.perf_counter() - started) / heard
    if data.name == "bpsd":
        groups = sound_groups(data, dict.fromkeys(usable, 0.0), {})
        trial_folder = common.work_folder(cfg, data.name, "trial")
        v3_audit.measure_pitch(trial_folder, groups, data.source, "trial pitch", workers, clock)
        spent = [stage.record(trial_folder / rid)["seconds"] for rid in groups]
        rate["pitch"] = sum(spent) / heard
    moved_ones = cfg["parts"]["E"]["K1_recordings"] / len(data.ids)
    seconds = {name: value * everything / workers for name, value in rate.items()}
    seconds["K1"] = 1.5 * seconds["features"] * moved_ones  # resampling makes some of them longer
    seconds.update(spent=clock.spent(), other_lanes=clock.others())
    found = dict(
        recordings=chosen,
        workers=workers,
        predicted_seconds={name: round(value) for name, value in seconds.items()},
        predicted_hours=round(sum(seconds.values()) / 3600, 3),
        limit_hours=cfg["compute"]["cap_seconds"] / 3600,
    )
    write_json(path, found)
    return found


def same_work(cfg, dataset, receipts, tools):
    """Finished recordings are used again only with the same files, tools, rules and code."""
    identity = dict(
        common.identity(cfg, "C", dataset),
        download=receipts["download"]["identity"],
        archive=receipts["download"].get("archive"),
        tools=tools,
    )
    path = common.work_folder(cfg, dataset, ".") / "identity.json"
    if path.is_file() and read_json(path) != identity:
        raise ValueError(f"{path.parent} belongs to other files, rules or code; move it away")
    write_json(path, identity)


def features_part(cfg, dataset, clock, workers=None):
    receipts = common.gate(cfg, "C", dataset)
    data, old = opened(cfg, dataset, receipts), cfg["v3"]
    rules = dict(old["parts"]["C"], **cfg["parts"]["C"])
    workers = workers or v3_common.worker_count(cfg)
    plan, tools = v3_audit.recipe(old)
    same_work(cfg, dataset, receipts, tools)
    tested = trial(cfg, data, tools, workers, clock)
    print(f"trial: about {tested['predicted_hours']:.2f} h in total", flush=True)
    if tested["predicted_hours"] > tested["limit_hours"]:
        raise Halt("TOO SLOW", f"{tested['predicted_hours']} h predicted")
    allowed = v3_audit.allowed_level(old, plan["normalization"], workers, clock)
    folder = read_features(cfg, data, data.ids, tools, "features", workers, clock)

    rows, readable = [], []
    for rid in data.ids:
        facts, last_label = stage.record(folder / rid), data.written(rid)[-1][1]
        reasons, doubts, row = file_reasons(facts, last_label, rules), [], {}
        if not reasons:
            readable.append(rid)
            segments = data.segments(rid, 0.0, facts["duration"], facts)
            x, y, empty = v3_audit.every_second(stage.arrays(folder / rid)["x"], segments)
            peaks = v3_audit.normalized_peaks(x, plan["normalization"])
            medians = dict(all=np.median(peaks), chords=np.inf)
            if meters.is_chord(y).any():
                medians["chords"] = np.median(peaks[meters.is_chord(y)])
            finite = bool(np.isfinite(x).all())
            if not all(
                level_gate(dataset, v, *allowed, finite)["passed"] for v in medians.values()
            ):
                doubts.append("level")
            if empty > rules["maximum_empty_chroma_share"]:
                doubts.append("empty chroma")
            detuned = played.tuning_reason(facts["cents"], facts["cents_of_thirds"], rules)
            doubts += [detuned] if detuned else []
            row = dict(
                cents=round(facts["cents"], 1),
                cents_of_thirds=" ".join(f"{v:.0f}" for v in facts["cents_of_thirds"]),
                empty_share=round(empty, 5),
                **{f"median_peak_{k}": round(float(v), 4) for k, v in medians.items()},
            )
        rows.append(dict(recording=rid, reasons=reasons, doubts=doubts, facts=facts, more=row))
    fits = {}
    if dataset == "jazzsamba":
        tasks = [(data, rid, stage.arrays(folder / rid)["x"]) for rid in readable]
        fits = dict(zip(readable, pooled(midi_task, tasks, workers, "piano MIDI", clock)))
        for row in rows:
            if row["recording"] in fits:
                fit = fits[row["recording"]]
                row["doubts"] += midi_reasons(fit["strengths"], fit["seconds"], fit["shift"], rules)
    return common.write_receipt(
        cfg,
        "C",
        "complete",
        dataset,
        clock,
        rows=(table := [c_row(data, row, folder, fits) for row in rows]),
        trial=tested,
        allowed_level=allowed,
        results=counts(table),
        reasons=tally_reasons(rows),
        inserted_silence=silence_account(data, folder, readable),
    )


COLUMNS = ("cents", "cents_of_thirds", "empty_share", "median_peak_all", "median_peak_chords")
FACTS = ("rate", "channels", "duration", "peak", "full_scale_share", "sha256")


def c_row(data, row, folder, fits):
    rid, fit = row["recording"], fits.get(row["recording"], {})
    result = REJECT if row["reasons"] else INCONCLUSIVE if row["doubts"] else OK
    grid = fit.get("grid") or {}
    return dict(
        recording=rid,
        piece=data.piece(rid),
        group=data.group(rid),
        result=result,
        reasons="; ".join(row["reasons"] + row["doubts"]),
        **{name: row["facts"].get(name, "") for name in FACTS},
        **{name: row["more"].get(name, "") for name in COLUMNS},
        key_strengths=fit.get("strengths", ""),
        midi_seconds="" if fit.get("seconds") is None else round(fit["seconds"], 4),
        midi_pitch="" if fit.get("shift") is None else fit["shift"],
        onsets_on_a_strict_grid=round(grid["on_grid"], 3) if grid else "",
        same_by_chance=round(grid["chance"], 3) if grid else "",
        chroma_sha256=sha256_file(folder / (rid + ".npz")),
    )


def tally_reasons(rows):
    found = [reason.split(",")[0] for row in rows for reason in row["reasons"] + row["doubts"]]
    return {
        name: found.count(name) for name in sorted(set(found)) if not name[:1].isdigit()
    } | dict(too_short=sum(name[:1].isdigit() for name in found))


def silence_account(data, folder, ids):
    """Inserted silence in the audio against the length in the authors' table."""
    result = []
    for rid in ids if data.name == "bpsd" else ():
        runs = stage.record(folder / rid)["zero_runs"]
        for (place, listed), run in zip(data.changes(rid)[0], runs, strict=True):
            result.append(
                dict(
                    recording=rid,
                    place=round(place, 3),
                    listed_seconds=round(listed, 3),
                    in_the_audio=[round(v, 3) for v in run] if run else None,
                )
            )
    return result


def chroma_of(cfg, dataset, row):
    """Native-rate chroma and facts of one recording, as sealed by part C."""
    path = common.work_folder(cfg, dataset, "recordings") / row["recording"]
    if sha256_file(path.with_name(path.name + ".npz")) != row["chroma_sha256"]:
        raise Stopped("Chroma differs from part C: " + row["recording"])
    facts = stage.record(path)
    if facts["sha256"] != row["sha256"]:
        raise Stopped("The audio facts differ from part C: " + row["recording"])
    return stage.arrays(path)["x"], facts


# D. Timing -----------------------------------------------------------------------------------


def timing_task(task):
    x, segments, minimum = task
    times = frame_times(len(x))
    return meters.timing(times, meters.shape(x), label_frames(times, segments), minimum)


def notes_timing_task(task):
    notes, segments, duration, minimum = task
    grid = played.note_grid(notes, int(duration / played.STEP) + 1)
    y = played.frame_labels(segments, len(grid))
    return meters.timing(np.arange(len(grid)) * played.STEP, played.unit(grid), y, minimum)


def group_move(median, by_notes, rules, may_move):
    """(what happens to a whole group, seconds by which its labels move).

    A group outside the range of F's own sets moves only if the notes ask for the same move.
    """
    if median is None:
        return "no offset", None
    low, high = rules["range"]
    if low <= median <= high:
        return "in range", 0.0
    if not may_move or by_notes is None:
        return "outside the range", None
    move, asked = median - rules["target"], by_notes - rules["notes_reference"]
    if abs(move - asked) <= rules["agreement"]:
        return "moved", move
    return "outside the range, and the notes disagree", None


def median_of(found):
    values = [f["offset"] for f in found if f["offset"] is not None]
    return float(np.median(values)) if values else None


def timing_part(cfg, dataset, clock, workers=None):
    receipts = common.gate(cfg, "D", dataset)
    data, old, spec = opened(cfg, dataset, receipts), cfg["v3"], cfg["datasets"][dataset]
    limits = old["parts"]["B"]["timing_limits"]
    minimum = old["parts"]["B"]["minimum_changes_per_third"]
    workers = workers or v3_common.worker_count(cfg)
    sealed = {r: v for r, v in common.table_rows(receipts["C"]).items() if v["result"] == OK}
    sound = {rid: chroma_of(cfg, dataset, row) for rid, row in sealed.items()}
    segments = {
        rid: data.segments(rid, 0.0, facts["duration"], facts) for rid, (_, facts) in sound.items()
    }
    tasks = [(x, segments[rid], minimum) for rid, (x, _) in sound.items()]
    found = dict(zip(sound, pooled(timing_task, tasks, workers, "timing by sound", clock)))
    notes = {}
    if dataset == "jazzsamba":
        tasks = [
            (data.notes(rid), segments[rid], facts["duration"], minimum)
            for rid, (_, facts) in sound.items()
        ]
        notes = dict(zip(sound, pooled(notes_timing_task, tasks, workers, "by notes", clock)))

    # Timing by notes may move a group only while its own meter is valid.
    trusted = bool(notes) and receipts["B"]["valid"]["timing: notes"]
    groups, rows = {}, []
    for group in sorted({data.group(rid) for rid in data.ids}):
        ids = [rid for rid in sound if data.group(rid) == group]
        median = median_of([found[rid] for rid in ids])
        by_notes = median_of([notes[rid] for rid in ids]) if notes else None
        state, move = group_move(
            median, by_notes if trusted else None, cfg["parts"]["D"], spec["group_may_move"]
        )
        groups[group] = dict(
            recordings=len(ids), median_offset=median, by_notes=by_notes, state=state, move=move
        )
        for rid in ids:
            both = median is not None and all(meters.within(found[rid], median, limits))
            good = both and move is not None
            x, facts = sound[rid]
            final = data.segments(rid, move or 0.0, facts["duration"], facts)
            _, y, _ = v3_audit.every_second(x, final)
            by_note = notes.get(rid, {})
            rows.append(
                dict(
                    recording=rid,
                    group=group,
                    result=OK if good else INCONCLUSIVE,
                    move=round(move or 0.0, 6),
                    residual=round((median or 0.0) - (move or 0.0), 6),
                    offset=shown(found[rid]["offset"]),
                    drift=shown(found[rid]["drift"]),
                    changes_first_third=found[rid]["changes"][0],
                    changes_last_third=found[rid]["changes"][1],
                    offset_by_notes=shown(by_note.get("offset")),
                    drift_by_notes=shown(by_note.get("drift")),
                    **{k: round(v, 3) for k, v in v3_audit.kept_seconds(y).items()},
                )
            )
    return common.write_receipt(
        cfg,
        "D",
        "complete",
        dataset,
        clock,
        rows=rows,
        recordings=len(found),
        groups=groups,
        results=counts(rows),
    )


def shown(value):
    return "" if value is None else round(value, 4)


def usable(receipts, *parts):
    """Recordings that every one of these parts lets through, in order."""
    tables = [common.table_rows(receipts[part]) for part in parts]
    return [
        rid
        for rid in tables[0]
        if all(rid in table and table[rid]["result"] == OK for table in tables)
    ]


# E. Pitch ------------------------------------------------------------------------------------


def sound_groups(data, moves, facts):
    """{recording: chord segments} for v3's own sound measurement."""
    result = {}
    for rid, move in moves.items():
        duration = facts[rid]["duration"] if rid in facts else v4_data.NO_LIMIT
        chords = data.chords(rid, move, duration, facts.get(rid))
        group = [
            pitch_check.segment(f"{rid}#{i:04d}", rid, "song", label, label, a, b)
            for i, (a, b, label) in enumerate(chords)
            if v4_data.target(label) > 0
        ]
        if group:
            result[rid] = group
    return result


def pitch_task(task):
    """Best pitch of the recording, and its chord segments by notes and on F's chroma."""
    data, rid, x, facts, move, residual = task
    segments, times = data.segments(rid, move, facts["duration"], facts), frame_times(len(x))
    result = dict(
        shift=played.own_pitch(times, meters.shape(x), label_frames(times, segments), residual)
    )
    half, y, _ = v3_audit.every_second(x, segments)
    result["chroma"] = played.chroma_segments(rid, half, y, FRAME_SECONDS)
    if data.name == "jazzsamba":
        grid = played.note_grid(data.notes(rid), int(facts["duration"] / played.STEP) + 1)
        vectors = played.note_vectors(grid, segments)
        result["notes"] = played.note_segments(rid, vectors)
    return result


def moved_pitch_task(task):
    """Control K1: the same recording played higher or lower; its labels keep their names."""
    source, semitones, segments, residual, tools = task
    samples, rate = mixes.decode(mixes.read(source))
    samples, ratio = pitch.pitch_shift(samples.mean(axis=1), semitones)
    x = extract_waves([("x", samples, rate)], tools, stride=1)[0][1]
    times = frame_times(len(x))
    y = label_frames(times, [(a / ratio, b / ratio, label) for a, b, label in segments])
    return played.own_pitch(times, meters.shape(x), y, residual / ratio)


def share_verdict(share, rules):
    """pass, fail or undecided of rule P1."""
    if share is None:
        return "undecided"
    if share >= rules["pass"]:
        return "pass"
    return "fail" if share <= rules["fail"] or rules["pass"] == rules["fail"] else "undecided"


def pitch_part(cfg, dataset, clock, workers=None):
    receipts = common.gate(cfg, "E", dataset)
    data, spec, rules = (
        opened(cfg, dataset, receipts),
        cfg["datasets"][dataset],
        cfg["parts"]["E"],
    )
    workers = workers or v3_common.worker_count(cfg)
    ids, timed = usable(receipts, "C", "D"), common.table_rows(receipts["D"])
    if not ids:
        return common.write_receipt(
            cfg,
            "E",
            "complete",
            dataset,
            clock,
            recordings=0,
            P1=dict(verdict="undecided", win_share=None),
            P2=dict(wrong=[], maximum=spec["P2_maximum"], holds=True),
            controls=dict(K1=dict(valid=False), K2=dict(valid=False)),
        )
    sealed, tasks = common.table_rows(receipts["C"]), []
    moves = {rid: float(timed[rid]["move"]) for rid in ids}
    left = {rid: float(timed[rid]["residual"]) for rid in ids}
    facts = {}
    for rid in ids:
        x, facts[rid] = chroma_of(cfg, dataset, sealed[rid])
        tasks.append((data, rid, x, facts[rid], moves[rid], left[rid]))
    found = dict(zip(ids, pooled(pitch_task, tasks, workers, "pitch", clock)))
    view = spec["P1"]["view"]
    segments = [s for rid in ids for s in found[rid][view]]
    share = wins(segments) if segments else None
    p1 = dict(
        view=view,
        segments=len(segments),
        win_share=share,
        verdict=share_verdict(share, spec["P1"]),
    )
    wrong = [rid for rid in ids if found[rid]["shift"] != 0]

    # Controls: the pitch moved on purpose, and wrong labels.
    plan = pitch_check.shift_plan(
        dict.fromkeys(ids), min(rules["K1_recordings"], len(ids)), rules["seed"]
    )
    tools = v3_audit.recipe(cfg["v3"])[1]
    moved = {
        rid: data.segments(rid, moves[rid], facts[rid]["duration"], facts[rid]) for rid in plan
    }
    tasks = [(data.source(rid), k, moved[rid], left[rid], tools) for rid, k in plan.items()]
    after = dict(zip(plan, pooled(moved_pitch_task, tasks, workers, "control K1", clock)))
    k1 = []
    for rid, k in plan.items():
        sets = [played.chord_set(label) for _, _, label in moved[rid] if label > 0]
        before = found[rid]["shift"]
        followed = pitch.moved_by(before, after[rid], k, sets)
        k1.append(dict(recording=rid, moved=k, before=before, after=after[rid], followed=followed))
    followed = sum(row["followed"] for row in k1)
    usable_ones = drawable(segments)
    wrong_share = wins(pitch_check.wrong_pairs(usable_ones, rules["seed"])) if usable_ones else None
    strict = view == "chroma"  # the note says "below 80%" there and "at most 50%" by notes
    limit = spec["K2_maximum"]
    k2 = wrong_share is not None and (wrong_share < limit if strict else wrong_share <= limit)

    reported = dict(on_f_chroma=wins([s for rid in ids for s in found[rid]["chroma"]]))
    if usable_ones:
        reported["labels_dealt_out_inside_a_recording"] = dealt(segments, 1)
    if dataset == "bpsd":
        reported["v3_sound_measurement"] = v3_sound(
            cfg, data, receipts, moves, facts, clock, workers
        )
    rows = [
        dict(
            recording=rid,
            result=REJECT if rid in wrong else OK,
            best_pitch=found[rid]["shift"],
            segments=len(found[rid][view]),
            wins=sum(s["win"] for s in pitch_check.scored_rows(found[rid][view])),
            wins_on_chroma=sum(s["win"] for s in pitch_check.scored_rows(found[rid]["chroma"])),
            segments_on_chroma=len(found[rid]["chroma"]),
        )
        for rid in ids
    ]
    return common.write_receipt(
        cfg,
        "E",
        "complete",
        dataset,
        clock,
        rows=rows,
        recordings=len(ids),
        P1=p1,
        P2=dict(wrong=wrong, maximum=spec["P2_maximum"], holds=len(wrong) <= spec["P2_maximum"]),
        controls=dict(
            K1=dict(
                followed=followed,
                needed=rules["K1_minimum_followed"],
                valid=followed >= rules["K1_minimum_followed"],
                rows=k1,
            ),
            K2=dict(
                win_share=wrong_share,
                maximum=limit,
                valid=bool(k2),
                segments_without_a_wrong_label=len(segments) - len(usable_ones),
            ),
        ),
        reported_only=reported,
    )


def v3_sound(cfg, data, receipts, moves, facts, clock, workers):
    """Win share of v3's own sound measurement, for comparison with RWC-Pop; decides nothing."""
    mark = sha256_file(common.receipt_path(cfg, "D", data.name))[:12]
    folder = common.work_folder(cfg, data.name, "pitch-" + mark)
    groups = sound_groups(data, moves, facts)
    found = v3_audit.measure_pitch(folder, groups, data.source, "v3's measurement", workers, clock)
    v3_audit.attach(groups, found)
    scored = [dict(s, duplicate_of=None) for group in groups.values() for s in group]
    return wins(scored)


# F. Third and seventh ------------------------------------------------------------------------


def played_task(task):
    """Notes rules of one recording; the sound of its sevenths where the dataset uses it."""
    data, rid, x, facts, move, rules, sound_types = task
    segments = data.segments(rid, move, facts["duration"], facts)
    grid = played.note_grid(data.notes(rid), int(facts["duration"] / played.STEP) + 1)
    vectors = played.note_vectors(grid, segments)
    result = dict(tally=played.tally(vectors), sound={}, parts={})
    if data.name == "jazzsamba":
        sections = data.sections(rid)
        for vector in vectors:  # the middle of the chord, at its written place
            part = jazzsamba.section_of(sections, (vector[0] + vector[1]) / 2 - move)
            result["parts"].setdefault(part, []).append(vector)
        result["parts"] = {part: played.tally(v) for part, v in result["parts"].items()}
    if sound_types:
        times = frame_times(len(x))
        profiles = meters.profiles(
            meters.energy(x),
            label_frames(times, segments),
            nnls.STEP / nnls.RATE,
            rules["segment_seconds"],
        )
        for quality in sound_types:
            pairs = meters.pairs(profiles, quality, rules["segments_per_side"])
            result["sound"][quality] = meters.separation(pairs)
    return result


def claim_verdict(found, quality, claim, rules):
    """pass, fail or inconclusive of one claim of one chord type."""
    entry, time_entry = found.get((quality, claim)), found.get((quality, "time"))
    if not entry or not time_entry or entry["pieces"] < rules["minimum_pieces"]:
        return "inconclusive"
    if time_entry["share"] < rules["minimum_judged"]:
        return "inconclusive"
    if entry["share"] >= rules["pass"]:
        return "pass"
    return "fail" if entry["share"] <= rules["fail"] else "inconclusive"


FALSE_ONES = tuple((q, "third flipped") for q in played.THIRD) + (
    ("7", "claimed as maj7"),
    ("maj7", "claimed as 7"),
)


def notes_control(found, rules):
    """False labels that the notes confirm too often. Cells with few pieces are only reported."""
    return [
        " ".join(key)
        for key in FALSE_ONES
        if key in found
        and found[key]["pieces"] >= rules["minimum_pieces"]
        and found[key]["share"] > rules["maximum_false"]
    ]


def type_verdicts(found, sound, blind, rules, sound_rules):
    """{type: verdicts and whether it stays} for the five types that the notes rule can judge.

    found: pooled claims. sound: {type: separation over pieces} where the sound counts as well.
    """
    wrong, result = notes_control(found, rules), {}
    for quality in played.THIRD:
        third = "inconclusive" if wrong else claim_verdict(found, quality, "third", rules)
        entry = dict(third=third)
        verdicts = []
        if quality in played.SEVENTH:
            verdicts.append(
                "inconclusive" if wrong else claim_verdict(found, quality, "seventh", rules)
            )
            entry["seventh_by_notes"] = verdicts[0]
            if quality in sound:
                verdicts.append(meters.sound_verdict(sound[quality], sound_rules, quality in blind))
                entry["seventh_by_sound"] = verdicts[1]
        entry["kept"] = third == "pass" and (not verdicts or meters.kept(verdicts))
        entry["failed"] = "fail" in (third, *verdicts)
        result[quality] = entry
    return result, wrong


def plain(found):
    return {
        " ".join(key): dict(
            share=None if entry["share"] is None else round(entry["share"], 4),
            hours=hours(entry["seconds"]),
            pieces=entry["pieces"],
        )
        for key, entry in found.items()
    }


def played_part(cfg, dataset, clock, workers=None):
    receipts = common.gate(cfg, "F", dataset)
    data, old, spec = opened(cfg, dataset, receipts), cfg["v3"], cfg["datasets"][dataset]
    rules, sound_types = cfg["parts"]["F"], spec["sevenths_by_sound"]
    workers = workers or v3_common.worker_count(cfg)
    ids = usable(receipts, "C", "D", "E")
    sealed, timed = (common.table_rows(receipts[part]) for part in "CD")
    tasks = []
    for rid in ids:
        x, facts = chroma_of(cfg, dataset, sealed[rid])
        move = float(timed[rid]["move"])
        tasks.append((data, rid, x, facts, move, old["parts"]["B"], sound_types))
    results = pooled(played_task, tasks, workers, "third and seventh", clock)
    pieces = [data.piece(rid) for rid in ids]
    found = played.pool([r["tally"] for r in results], pieces)
    sound = {}
    for quality in sound_types:
        values = {}
        for piece, r in zip(pieces, results):
            if r["sound"][quality] is not None:
                values.setdefault(piece, []).append(r["sound"][quality])
        means = [float(np.mean(v)) for _, v in sorted(values.items())]
        sound[quality] = meters.interval(means, old["parts"]["F"]["draws"], old["shared"]["seed"])
    blind = [q for q in sound_types if not receipts["B"]["valid"]["sound: " + q]]
    types, wrong = type_verdicts(found, sound, blind, rules, old["parts"]["F"]["sound"])
    parts = {}
    for name in sorted({name for r in results for name in r["parts"]}):
        parts[name] = plain(played.pool([r["parts"].get(name, {}) for r in results], pieces))
    confirmed = {}
    for quality in played.THIRD:
        entry = found.get((quality, "both" if quality in played.SEVENTH else "third"))
        whole = found.get((quality, "time"))
        if entry and whole:
            confirmed[quality] = dict(
                all_hours=hours(whole["seconds"]),
                confirmed_hours=hours(entry["seconds"] * entry["share"]),
            )
    rows = []
    for rid, r in zip(ids, results):
        row = dict(recording=rid)
        for quality in played.SEVENTH:
            seconds, judged = r["tally"].get((quality, "time"), (0.0, 0.0))
            row.update({f"{quality} seconds": round(seconds, 3)})
            row.update({f"{quality} judged": round(judged, 3)})
            for claim in ("third", "seventh"):
                right = r["tally"].get((quality, claim), (0.0, 0.0))[1]
                row[f"{quality} {claim} right"] = round(right, 3)
        rows.append(row)
    return common.write_receipt(
        cfg,
        "F",
        "complete",
        dataset,
        clock,
        rows=rows,
        recordings=len(ids),
        pieces=len(set(pieces)),
        types=types,
        control=dict(maximum=rules["maximum_false"], too_often_confirmed=wrong, valid=not wrong),
        sevenths_by_sound=sound,
        shares=plain(found),
        reported_only=dict(by_part=parts, if_only_confirmed_segments_were_used=confirmed),
    )
