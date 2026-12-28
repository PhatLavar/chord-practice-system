"""AUX-AUDIT-v3 parts A and C to F on RWC-Pop. The audio ZIP is read one member at a time.

Parts C to F need the finished receipts of the parts before them and the tagged code. Chroma, pitch
vectors and label times stay in the Git-ignored work folder; receipts hold numbers and song ids.
"""

from pathlib import Path
import re

import librosa
import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data import nnls
from acr.data.auxaudit import meters, pitch, rwc
from acr.data.auxaudit.archive import file_digests
from acr.data.auxaudit.labels import TONES
from acr.data.auxaudit.midi import coverage_grid, grid_classes
from acr.data.clip_cache import FRAME_SECONDS
from acr.experiments.auxaudit import pitch_check
from acr.experiments.auxaudit import v3_common as common
from acr.experiments.f_aam import mixes
from acr.experiments.f_aam import run as stage
from acr.experiments.f_aux.check import gate
from acr.experiments.f_aux.protocol import check_tools, pinned
from acr.vocabulary import QUALITIES

SONG_NAME = re.compile(r"(RWC_P\d{3})")
KINDS = ("N", *QUALITIES)
SEVENTHS = tuple(meters.SEVENTHS)


def song_ids(cfg):
    return [f"RWC_P{n:03d}" for n in range(1, cfg["shared"]["rwc"]["songs"] + 1)]


class Annotations:
    """The published text and MIDI files, after a check of every hash."""

    def __init__(self, cfg):
        spec = cfg["shared"]["rwc"]
        self.root = Path(spec["annotations"])
        for name, pin in spec["pins"].items():
            if name.endswith(".csv"):
                found = sha256_file(self.root / name)
            else:
                found = rwc.folder_digest(self.root / name, "*")
            if found != pin:
                raise common.Stopped("Annotations differ from their pin: " + name)
        self.metadata = rwc.read_metadata(self.root / "metadata.csv")
        if sorted(self.metadata) != song_ids(cfg):
            raise common.Stopped("metadata.csv does not list exactly RWC_P001 to RWC_P100")

    def path(self, kind, sid, suffix=".csv"):
        return self.root / "01_annotations_preprocessed" / kind / "RWC-P" / (sid + suffix)

    def duration(self, sid):
        return self.metadata[sid]["duration"]

    def chords(self, sid):
        return rwc.read_chords(self.path("chords", sid))

    def beats(self, sid):
        return rwc.read_beats(self.path("beats", sid))

    def band(self, sid):
        """MIDI notes without drums and the voice track."""
        folder = self.root / "01_annotations_preprocessed/MIDI_aligned"
        voices = rwc.voice_tracks(folder / "metadata_mapping_vocals.csv")
        notes, names = rwc.read_midi(folder / "RWC-P" / (sid + ".mid"))
        return rwc.band_notes(notes, names, voices.get(sid, []))


# A. Labels and overlap -----------------------------------------------------------------------


def hours_by_kind(segments):
    """Seconds per N, X and chord type of [(start, end, label as written)]."""
    result = dict.fromkeys((*KINDS, "X"), 0.0)
    for start, end, label in segments:
        result[rwc.kind(label)] += end - start
    return result


def labels_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "A")
    notes = Annotations(cfg)
    rows, written, outside = [], dict.fromkeys((*KINDS, "X"), 0.0), dict(segments=0, seconds=0.0)
    for sid in song_ids(cfg):
        chords, end = notes.chords(sid), notes.duration(sid)
        inside = [(a, min(b, end), label) for a, b, label in chords if a < end]
        for kind, seconds in hours_by_kind(chords).items():
            written[kind] += seconds
        for a, b, label in inside:
            if rwc.bass_outside_triad(label):
                outside["segments"] += 1
                outside["seconds"] += b - a
        seconds = hours_by_kind(inside)
        rows.append(
            dict(
                song=sid,
                segments=len(chords),
                audio_seconds=round(end, 3),
                seconds_after_the_audio=round(
                    sum(b - max(a, end) for a, b, _ in chords if b > end), 3
                ),
                **{kind: round(value, 3) for kind, value in seconds.items()},
            )
        )
    songs = {sid: (r["Title"], r["Artist"]) for sid, r in notes.metadata.items()}
    billboard = common.billboard_split(cfg)
    full, title_only = rwc.overlap(songs, {r["id"]: (r["title"], r["artist"]) for r in billboard})
    dropped = {sid for sid, _ in full}
    used = {k: sum(r[k] for r in rows if r["song"] not in dropped) for k in written}
    return common.write_receipt(
        cfg,
        "A",
        "complete",
        clock,
        rows=rows,
        songs=len(rows),
        segments=sum(r["segments"] for r in rows),
        hours_as_written={k: round(v / 3600, 3) for k, v in written.items()},
        hours_inside_the_audio={k: round(v / 3600, 3) for k, v in used.items()},
        labelled_hours=round(sum(v for k, v in used.items() if k != "X") / 3600, 3),
        sevenths_hours=round(sum(used[q] for q in SEVENTHS) / 3600, 3),
        hours_after_the_audio=round(sum(r["seconds_after_the_audio"] for r in rows) / 3600, 4),
        plain_chords_with_a_bass_outside=dict(
            segments=outside["segments"], hours=round(outside["seconds"] / 3600, 3)
        ),
        compared_billboard_titles=len(billboard),
        dropped_same_title_and_artist=[list(pair) for pair in full],
        same_title_only=[list(pair) for pair in title_only],
    )


# C. Files and features -----------------------------------------------------------------------


def work_folder(cfg, name):
    folder = Path(cfg["layout"]["work"]) / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def recipe(cfg):
    """(plan with F's normalization and tool pins, tools.json) of F's own chroma route."""
    plan = read_json(pinned(cfg["parts"]["C"]["recipe"]))
    tools = read_json(Path(plan["tools"]["root"]) / "tools.json")
    check_tools(plan, tools)
    return plan, tools


def normalized_peaks(x, normalization):
    x = ((x - normalization["mean"]) / normalization["std"]).astype(np.float32)
    return x.max(axis=1)


def training_peaks(task):
    songs, rid, normalization = task
    return normalized_peaks(songs[rid][1][::2], normalization)


def allowed_level(cfg, normalization, workers, clock):
    """1st and 99th percentile of the frame peaks of F's training songs, train role only."""
    spec, tasks = cfg["parts"]["C"]["level"], []
    for corpus in common.CORPORA:
        songs = common.TrainSongs(cfg, corpus)
        tasks += [(songs, rid, normalization) for rid in songs.ids]
    peaks = np.concatenate(common.pooled(training_peaks, tasks, workers, "song levels", clock))
    allowed = [float(v) for v in np.percentile(peaks, spec["percentiles"])]
    if not np.allclose(allowed, spec["expected"], rtol=0, atol=spec["tolerance"]):
        raise common.Stopped(f"The level of F's training songs is {allowed}, not the earlier one")
    return allowed


def frame_times(count):
    return np.arange(count) * nnls.STEP / nnls.RATE


def label_frames(times, segments):
    """Project id per frame, by the frame's start time; -100 outside every segment."""
    y = np.full(len(times), rwc.IGNORE, dtype=np.int64)
    for start, end, label in segments:
        lo, hi = np.searchsorted(times, [start, end], side="left")
        y[lo:hi] = label
    return y


def every_second(x, segments):
    """F's frames: (chroma, labels) without labels on chord frames that have all-zero chroma."""
    x = x[::2]
    y = label_frames(np.arange(len(x)) * FRAME_SECONDS, segments)
    empty = (x == 0).all(axis=1) & meters.is_chord(y)
    chords = int(meters.is_chord(y).sum())
    share = float(empty.sum() / chords) if chords else 0.0
    return x, np.where(empty, rwc.IGNORE, y), share


def kept_seconds(y):
    """Labelled seconds per N and chord type on F's frames."""
    result = {"N": float((y == 0).sum() * FRAME_SECONDS)}
    for index, quality in enumerate(QUALITIES):
        frames = (meters.is_chord(y) & ((y - 1) % len(QUALITIES) == index)).sum()
        result[quality] = float(frames * FRAME_SECONDS)
    return result


def file_reasons(facts, expected_seconds, rules):
    """Why a song is REJECTed by the file rules; an empty list means that it passes."""
    if "error" in facts:
        return [facts["error"]]
    if not facts["finite"]:
        return ["non-finite samples"]
    reasons = []
    if abs(facts["duration"] - expected_seconds) > rules["length_seconds"]:
        reasons.append(f"{facts['duration']:.2f} s of audio, {expected_seconds:.2f} s listed")
    if facts["peak"] < rules["minimum_peak"]:
        reasons.append("silent")
    if facts["full_scale_share"] > rules["maximum_full_scale_share"]:
        reasons.append("clipped")
    return reasons


def open_archive(cfg):
    """{song: member} after size, md5 and inventory; anything else stops the audit."""
    spec, path = cfg["shared"]["rwc"]["archive"], Path(cfg["shared"]["rwc"]["archive"]["path"])
    if not path.is_file():
        raise ValueError(f"The finished ZIP is not there yet: {path.as_posix()}")
    if path.stat().st_size != spec["bytes"]:
        raise common.Stopped("size differs from the publisher's; download the ZIP again")
    md5, sha256 = file_digests(path)
    if md5 != spec["md5"]:
        raise common.Stopped("md5 differs from the publisher's; download the ZIP again")
    found, listing = mixes.inventory(path, song_ids(cfg), SONG_NAME)
    problems = listing["layout"] + listing["problems"]
    problems += [n for n in found.values() if not n.lower().endswith(".wav")]
    if problems:
        raise common.Stopped("inventory: " + "; ".join(problems[:5]))
    return found, dict(
        bytes=spec["bytes"],
        md5=md5,
        sha256=sha256,
        songs=len(found),
        other_members=len(listing["ignored_members"]),
    )


def source(cfg, members, sid):
    return (cfg["shared"]["rwc"]["archive"]["path"], members[sid])


def read_songs(cfg, members, ids, tools, label, workers, clock):
    """Decode and extract native-rate chroma; finished songs are kept on disk."""
    folder = work_folder(cfg, "songs")
    tasks = [
        dict(
            songs=[(str(folder / sid), source(cfg, members, sid))],
            tools=tools,
            extract=dict(stride=1),
        )
        for sid in ids
        if not stage.done(folder / sid)
    ]
    stage.work(stage.read_task, tasks, workers, label, clock)


def pitch_groups(cfg, notes, moves):
    """{song: segments of the v1.2.1 check}: every encodable chord segment, labels moved."""
    result = {}
    for sid, move in moves.items():
        end, group = notes.duration(sid), []
        for index, (a, b, label) in enumerate(notes.chords(sid)):
            a, b = max(a + move, 0.0), min(b + move, end)
            if b > a and rwc.target(label) > 0:
                key = f"{sid}#{index:03d}"
                group.append(pitch_check.segment(key, sid, "song", label, label, a, b))
        if group:
            result[sid] = group
    return result


def trial(cfg, notes, members, tools, workers, clock):
    """Five songs through features and pitch measurement: seconds only, no score is kept."""
    path = work_folder(cfg, ".") / "trial.json"
    if path.is_file():
        return read_json(path)
    count = cfg["compute"]["trial_songs"]
    chosen = song_ids(cfg)[:: cfg["shared"]["rwc"]["songs"] // count][:count]
    read_songs(cfg, members, chosen, tools, "trial features", workers, clock)
    songs, folder = work_folder(cfg, "songs"), work_folder(cfg, "trial")
    usable = [sid for sid in chosen if stage.record(songs / sid).get("finite")]
    groups = pitch_groups(cfg, notes, dict.fromkeys(usable, 0.0))
    tasks = [
        dict(pitch_check.make_task(sid, source(cfg, members, sid), group), path=str(folder / sid))
        for sid, group in groups.items()
    ]
    stage.work(stage.pitch_task, tasks, workers, "trial pitch", clock)
    if not groups:
        raise common.Stopped("none of the five trial songs can be read")
    length = sum(notes.duration(sid) for sid in groups)
    everything = sum(notes.duration(sid) for sid in song_ids(cfg))
    features = sum(stage.record(songs / sid)["seconds"] for sid in groups) / length
    pitch_rate = sum(stage.record(folder / sid)["seconds"] for sid in groups) / length
    guitar, _, _ = pitch_check.load_guitarset(cfg)
    shifted = cfg["parts"]["E"]["K1_songs"] / cfg["shared"]["rwc"]["songs"]
    meter = common.require(cfg, "B")["B"]["meter_seconds_per_song"]
    seconds = dict(
        spent=clock.spent(),
        features=features * everything / workers,
        timing=meter * cfg["shared"]["rwc"]["songs"] / workers,
        pitch=pitch_rate * everything / workers,
        K1=pitch_rate * everything * shifted / workers,
        K3=pitch_rate * sum(s["end"] - s["start"] for s in guitar) / workers,
    )
    found = dict(
        songs=chosen,
        predicted_seconds={k: round(v) for k, v in seconds.items()},
        predicted_hours=round(sum(seconds.values()) / 3600, 3),
        limit_hours=cfg["compute"]["cap_seconds"] / 3600,
    )
    write_json(path, found)
    return found


def features_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "C")
    receipts = common.require(cfg, "A", "B")
    rules, notes = cfg["parts"]["C"], Annotations(cfg)
    workers = workers or common.worker_count(cfg)
    members, archive = open_archive(cfg)
    plan, tools = recipe(cfg)
    tested = trial(cfg, notes, members, tools, workers, clock)
    print(f"trial: about {tested['predicted_hours']:.2f} h in total", flush=True)
    if tested["predicted_hours"] > tested["limit_hours"]:
        raise common.Halt("TOO SLOW", f"{tested['predicted_hours']} h predicted")
    allowed = allowed_level(cfg, plan["normalization"], workers, clock)
    dropped = {pair[0] for pair in receipts["A"]["dropped_same_title_and_artist"]}
    ids = [sid for sid in song_ids(cfg) if sid not in dropped]
    read_songs(cfg, members, ids, tools, "features", workers, clock)

    rows, folder = [], work_folder(cfg, "songs")
    for sid in ids:
        facts, row = stage.record(folder / sid), dict(song=sid)
        reasons, doubts, seconds = file_reasons(facts, notes.duration(sid), rules), [], {}
        if not reasons:
            segments = rwc.segments(notes.chords(sid), notes.duration(sid))
            x, y, empty = every_second(stage.arrays(folder / sid)["x"], segments)
            peaks, seconds = normalized_peaks(x, plan["normalization"]), kept_seconds(y)
            groups = dict(all_frames=peaks, chord_frames=peaks[meters.is_chord(y)])
            medians = {k: float(np.median(v)) if len(v) else np.inf for k, v in groups.items()}
            finite = bool(np.isfinite(x).all())
            if not all(gate("rwc", v, *allowed, finite)["passed"] for v in medians.values()):
                doubts.append("level")
            if empty > rules["maximum_empty_chroma_share"]:
                doubts.append("empty chroma")
            row.update(empty_share=round(empty, 5))
            row.update({"median_peak_" + k: round(v, 4) for k, v in medians.items()})
        names = ("rate", "channels", "duration", "peak", "full_scale_share", "sha256")
        rows.append(
            dict(
                song=sid,
                result="REJECT" if reasons else "INCONCLUSIVE" if doubts else "ok",
                reasons="; ".join(reasons + doubts),
                **{k: facts.get(k, "") for k in names},
                empty_share=row.get("empty_share", ""),
                median_peak_all=row.get("median_peak_all_frames", ""),
                median_peak_chords=row.get("median_peak_chord_frames", ""),
                chroma_sha256=sha256_file(folder / (sid + ".npz")),
                **{k: round(seconds.get(k, 0.0), 3) for k in KINDS},
            )
        )
    return common.write_receipt(
        cfg,
        "C",
        "complete",
        clock,
        needs=("A", "B"),
        rows=rows,
        archive=archive,
        trial=tested,
        allowed_level=allowed,
        results={name: sum(r["result"] == name for r in rows) for name in RESULTS},
    )


RESULTS = ("ok", "REJECT", "INCONCLUSIVE")


def table_rows(receipts, part):
    return {row["song"]: row for row in common.read_table(receipts[part]["table"]["path"])}


def song_chroma(cfg, row):
    """Native-rate chroma of one song, as sealed by part C."""
    path = work_folder(cfg, "songs") / row["song"]
    if sha256_file(path.with_name(path.name + ".npz")) != row["chroma_sha256"]:
        raise common.Stopped("Chroma differs from part C: " + row["song"])
    return stage.arrays(path)["x"]


# D. Timing -----------------------------------------------------------------------------------


def timing_task(task):
    x, segments, minimum = task
    times = frame_times(len(x))
    return meters.timing(times, meters.shape(x), label_frames(times, segments), minimum)


def set_move(median, references, rules):
    """0 when RWC's median offset is in the range of F's sets, else the move of the whole set."""
    low, high = min(references), max(references)
    if low - rules["set_margin"] <= median <= high + rules["set_margin"]:
        return 0.0
    return median - (low + high) / 2


def planned_move(found, median, whole, limits):
    """What the first measurement says about one song: (OK or None, seconds to move)."""
    if found["offset"] is None or found["drift"] is None:
        return None, None
    near, steady = meters.within(found, median, limits)
    if not steady:
        return None, None
    if near:  # a song like the rest moves only with the whole set
        return ("OK", 0.0) if whole == 0 else (None, whole)
    return None, whole + found["offset"] - median


def after_move(found, distance, move, centre, limits, rules):
    """SHIFTED when the size is allowed and both meters agree after the move."""
    allowed = rules["move_seconds"][0] <= abs(move) <= rules["move_seconds"][1]
    both = all(meters.within(found, centre, limits))
    on_beat = distance is not None and distance <= limits["beat"]
    return "SHIFTED" if allowed and both and on_beat else "INCONCLUSIVE"


def timing_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "D")
    receipts = common.require(cfg, "A", "B", "C")
    rules, valid = cfg["parts"]["D"], receipts["B"]["valid"]
    limits = dict(cfg["parts"]["B"]["timing_limits"], beat=rules["beat_distance"])
    minimum = cfg["parts"]["B"]["minimum_changes_per_third"]
    workers, notes = workers or common.worker_count(cfg), Annotations(cfg)
    sealed = {s: r for s, r in table_rows(receipts, "C").items() if r["result"] == "ok"}
    chroma = {sid: song_chroma(cfg, row) for sid, row in sealed.items()}

    def segments(sid, move):
        return rwc.segments(notes.chords(sid), notes.duration(sid), move)

    def measured(moves, label):
        tasks = [(chroma[sid], segments(sid, move), minimum) for sid, move in moves.items()]
        return dict(zip(moves, common.pooled(timing_task, tasks, workers, label, clock)))

    first = measured(dict.fromkeys(sealed, 0.0), "timing")
    offsets = [found["offset"] for found in first.values() if found["offset"] is not None]
    median = float(np.median(offsets)) if offsets else None
    references = list(receipts["B"]["median_offsets"].values())
    whole = set_move(median, references, rules) if offsets else 0.0
    results, moves = {}, {}
    for sid, found in first.items():
        result, move = planned_move(found, median, whole, limits)
        results[sid] = result or "INCONCLUSIVE"
        if result is None and move is not None and valid["beats"]:
            moves[sid] = move
    centre = median if whole == 0 else (min(references) + max(references)) / 2
    second = measured(moves, "after the move") if moves else {}
    distance = {}
    for sid in sealed:
        changed = meters.change_times(segments(sid, 0.0))
        distance[sid] = [meters.beat_distance(changed, notes.beats(sid)), None]
    for sid, found in second.items():
        changed = meters.change_times(segments(sid, moves[sid]))
        distance[sid][1] = meters.beat_distance(changed, notes.beats(sid))
        results[sid] = after_move(found, distance[sid][1], moves[sid], centre, limits, rules)
    if not valid["timing"]:
        results = dict.fromkeys(results, "INCONCLUSIVE")

    def shown(value):
        return "" if value is None else round(value, 4)

    rows, disagree = [], []
    for sid, found in first.items():
        move = moves[sid] if results[sid] == "SHIFTED" else 0.0
        _, y, _ = every_second(chroma[sid], segments(sid, move))
        if results[sid] == "OK" and not (distance[sid][0] or 0.0) <= limits["beat"]:
            disagree.append(sid)
        again = second.get(sid, {})
        rows.append(
            dict(
                song=sid,
                result=results[sid],
                move=round(move, 6),
                offset=shown(found["offset"]),
                drift=shown(found["drift"]),
                changes_first_third=found["changes"][0],
                changes_last_third=found["changes"][1],
                beat_distance=shown(distance[sid][0]),
                tried_move=shown(moves.get(sid)),
                offset_after=shown(again.get("offset")),
                drift_after=shown(again.get("drift")),
                beat_distance_after=shown(distance[sid][1]),
                **{k: round(v, 3) for k, v in kept_seconds(y).items()},
            )
        )
    return common.write_receipt(
        cfg,
        "D",
        "complete",
        clock,
        needs=("A", "B", "C"),
        rows=rows,
        sound_meter_valid=valid["timing"],
        beat_meter_valid=valid["beats"],
        median_offset=median,
        reference_medians=receipts["B"]["median_offsets"],
        move_of_the_whole_set=whole,
        results={
            name: sum(r == name for r in results.values())
            for name in ("OK", "SHIFTED", "INCONCLUSIVE")
        },
        sound_ok_but_off_the_beat=disagree,
    )


# E. Pitch ------------------------------------------------------------------------------------


def tuning_task(task):
    """One tuning offset in cents for the whole song (v2's rule: 12 bins, 0.01 resolution)."""
    path, song_source = task
    samples, rate = mixes.decode(mixes.read(song_source))
    offset = librosa.estimate_tuning(
        y=samples.mean(axis=1), sr=rate, resolution=0.01, bins_per_octave=12
    )
    stage.save(path, {}, dict(cents=float(offset) * 100))


def chroma_wins(x, y, frame_seconds):
    """(chord segments, segments won) of the v1.2.1 scoring on F's chroma."""
    sound, count, wins = meters.energy(x), 0, 0
    edge = pitch.EDGE_SECONDS
    for a, b, label in meters.runs(y):
        if not 0 < label <= meters.LAST_CHORD:
            continue
        lo = a + int(np.ceil(edge / frame_seconds - 1e-6))
        hi = b - int(np.ceil(edge / frame_seconds - 1e-6))
        total = sound[lo:hi].mean(axis=0) if hi > lo else np.zeros(12)
        vector = total / total.sum() if total.sum() > 0 else None
        root, quality = divmod(label - 1, len(QUALITIES))
        chord = frozenset((root + t) % 12 for t in TONES[QUALITIES[quality]])
        count += 1
        wins += pitch.judge(vector, chord)["win"]
    return count, int(wins)


def billboard_wins(task):
    songs, rid = task
    _, x, y = songs[rid]
    return chroma_wins(x[::2], y[::2], FRAME_SECONDS)


def share_of(results):
    count, wins = (sum(values) for values in zip(*results)) if results else (0, 0)
    return dict(segments=count, wins=wins, win_share=wins / count if count else None)


def measure_pitch(folder, groups, sources, label, workers, clock, shifts=None):
    """{file: [(vector, kept frames)]} by the unchanged v1.2.1 measurement."""
    tasks, paths = [], {}
    for name, group in groups.items():
        shift = (shifts or {}).get(name, 0)
        paths[name] = folder / (f"{name}.shift{shift:+d}" if shift else name)
        if not stage.done(paths[name]):
            task = pitch_check.make_task(name, sources(name), group, shift)
            tasks.append(dict(task, path=str(paths[name])))
    tasks.sort(key=lambda task: -sum(end - start for start, end in task["spans"]))
    stage.work(stage.pitch_task, tasks, workers, label, clock)
    result = {}
    for name, path in paths.items():
        data = stage.arrays(path)
        result[name] = [
            (None if np.isnan(vector).any() else vector, int(count))
            for vector, count in zip(data["vectors"], data["kept"])
        ]
    return result


def attach(groups, measured):
    for name, group in groups.items():
        for s, (vector, count) in zip(group, measured[name], strict=True):
            s["vector"], s["kept"] = vector, count


def pitch_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "E")
    receipts = common.require(cfg, "A", "B", "C", "D")
    rules, notes = cfg["parts"]["E"], Annotations(cfg)
    workers = workers or common.worker_count(cfg)
    timed, sealed = table_rows(receipts, "D"), table_rows(receipts, "C")
    moves = {s: float(r["move"]) for s, r in timed.items() if r["result"] in ("OK", "SHIFTED")}
    if not moves:
        return common.write_receipt(
            cfg, "E", "complete", clock, needs=("A", "B", "C", "D"), songs=0, controls_valid=None
        )
    members, _ = open_archive(cfg)
    # The vectors depend on the moves, so another receipt of part D gets another folder.
    mark = sha256_file(common.receipt_path(cfg, "D"))[:12]
    folder = work_folder(cfg, "pitch-" + mark)

    def rwc_source(sid):
        return source(cfg, members, sid)

    tasks = [
        (str(folder / f"{sid}.tuning"), rwc_source(sid))
        for sid in moves
        if not stage.done(folder / f"{sid}.tuning")
    ]
    stage.work(tuning_task, tasks, workers, "tuning", clock)
    cents = {sid: stage.record(folder / f"{sid}.tuning")["cents"] for sid in moves}
    groups = pitch_groups(cfg, notes, moves)
    attach(groups, measure_pitch(folder, groups, rwc_source, "pitch check", workers, clock))
    detuned = sorted(sid for sid, value in cents.items() if abs(value) > rules["maximum_cents"])
    scored = [s for sid, group in groups.items() if sid not in detuned for s in group]
    conflicts = pitch_check.deduplicate(scored, {sid: sealed[sid]["sha256"] for sid in moves})
    pool = pitch_check.p2_pool(scored, 1)
    first = pitch_check.p1(pitch_check.scored_rows(scored), rules["P1_minimum_win_share"])
    flagged = [sid for sid, group in pool.items() if pitch_check.group_flagged(group)]

    seed, wanted = rules["seed"], rules["K1_songs"]
    plan = pitch_check.shift_plan(pool, wanted, seed)
    moved = measure_pitch(
        folder, {sid: pool[sid] for sid in plan}, rwc_source, "control K1", workers, clock, plan
    )
    shifted = {sid: [vector for vector, _ in found] for sid, found in moved.items()}
    k1 = pitch_check.k1(plan, pool, None, shifted, rules["K1_minimum_followed"] / wanted)
    k1["valid"] = sum(r["followed"] for r in k1["rows"]) >= rules["K1_minimum_followed"]
    k2 = pitch_check.k2(scored, seed, rules["P1_minimum_win_share"])
    guitar, files, recordings = pitch_check.load_guitarset(cfg)
    by_recording = pitch_check.by_file(guitar)
    sources = work_folder(cfg, "guitarset")
    attach(
        by_recording,
        measure_pitch(sources, by_recording, files.get, "control K3", workers, clock),
    )
    pitch_check.deduplicate(guitar, pitch_check.hash_files(files))
    k3 = dict(
        recordings=recordings,
        P1=pitch_check.p1(pitch_check.scored_rows(guitar), rules["P1_minimum_win_share"]),
        P2=pitch_check.p2(pitch_check.p2_pool(guitar, 1), rules["K3_maximum_flagged_share"]),
    )
    k3["valid"] = k3["P1"]["holds"] and k3["P2"]["holds"]

    frames = {}
    for sid in pool:
        segments = rwc.segments(notes.chords(sid), notes.duration(sid), moves[sid])
        x, y, _ = every_second(song_chroma(cfg, sealed[sid]), segments)
        frames[sid] = chroma_wins(x, y, FRAME_SECONDS)
    billboard = common.TrainSongs(cfg, "billboard")
    reference = common.pooled(
        billboard_wins, [(billboard, rid) for rid in billboard.ids], workers, "Billboard", clock
    )
    view = dict(rwc=share_of(list(frames.values())), billboard_train=share_of(reference))
    close = (
        view["rwc"]["win_share"] is not None
        and view["rwc"]["win_share"]
        >= view["billboard_train"]["win_share"] - rules["chroma_margin"]
    )
    rows = [
        dict(
            song=sid,
            result=("INCONCLUSIVE" if sid in detuned else "REJECT" if sid in flagged else "ok"),
            cents=round(cents[sid], 1),
            segments=len(groups.get(sid, [])),
            wins=sum(pitch.judge(s["vector"], s["set"])["win"] for s in groups.get(sid, [])),
            chroma_wins=frames.get(sid, ("", ""))[1],
        )
        for sid in moves
    ]
    return common.write_receipt(
        cfg,
        "E",
        "complete",
        clock,
        needs=("A", "B", "C", "D"),
        rows=rows,
        songs=len(moves),
        P1=first,
        P1_excused_by_chroma=not first["holds"] and close,
        P2=dict(
            songs=len(pool),
            flagged=flagged,
            maximum=rules["P2_maximum_songs"],
            holds=len(flagged) <= rules["P2_maximum_songs"],
        ),
        detuned=detuned,
        controls=dict(K1=k1, K2=k2, K3=k3),
        controls_valid=k1["valid"] and k2["valid"] and k3["valid"],
        on_f_chroma=view,
        same_audio_with_other_labels=len(conflicts),
    )


# F. Sevenths ---------------------------------------------------------------------------------


def sevenths_task(task):
    """Sound ratios and MIDI seconds of one song; one record per type."""
    x, segments, notes, duration, rules = task
    times = frame_times(len(x))
    found = meters.profiles(
        meters.energy(x),
        label_frames(times, segments),
        nnls.STEP / nnls.RATE,
        rules["segment_seconds"],
    )
    sound = {
        quality: meters.separation(meters.pairs(found, quality, rules["segments_per_side"]))
        for quality in (*meters.SEVENTHS, *meters.REPORTED)
    }
    grid, midi = coverage_grid(notes, duration), {}
    for start, end, label in segments:
        if not 0 < label <= meters.LAST_CHORD:
            continue
        root, quality = divmod(label - 1, len(QUALITIES))
        sounding = grid_classes(grid, start, end, rules["sounding_share"])
        entry = midi.setdefault(
            QUALITIES[quality], dict(seconds=0.0, notes=dict.fromkeys(range(12), 0.0))
        )
        entry["seconds"] += end - start
        for pc in sounding:
            entry["notes"][(pc - root) % 12] += end - start
    return dict(sound=sound, midi=midi)


def midi_share(results, quality, note):
    """Share of the labelled time of `quality` in which the note `note` above the root sounds."""
    entries = [r["midi"][quality] for r in results if quality in r["midi"]]
    seconds = sum(e["seconds"] for e in entries)
    return sum(e["notes"][note] for e in entries) / seconds if seconds else None


def sevenths_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "F")
    receipts = common.require(cfg, "A", "B", "C")
    rules, valid = cfg["parts"]["F"], receipts["B"]["valid"]
    settings = dict(cfg["parts"]["B"], sounding_share=rules["sounding_share"])
    workers, notes = workers or common.worker_count(cfg), Annotations(cfg)
    sealed = {s: r for s, r in table_rows(receipts, "C").items() if r["result"] == "ok"}
    tasks = [
        (
            song_chroma(cfg, row),
            rwc.segments(notes.chords(sid), notes.duration(sid)),
            notes.band(sid),
            notes.duration(sid),
            settings,
        )
        for sid, row in sealed.items()
    ]
    results = common.pooled(sevenths_task, tasks, workers, "sevenths", clock)
    found = {}
    for quality, (triad, note) in (meters.SEVENTHS | meters.REPORTED).items():
        values = [r["sound"][quality] for r in results if r["sound"][quality] is not None]
        sound = meters.interval(values, rules["draws"], cfg["shared"]["seed"])
        share = midi_share(results, quality, note)
        found[quality] = dict(sound=sound, midi_share=share)
        if quality in meters.SEVENTHS:
            verdicts = [
                meters.sound_verdict(sound, rules["sound"], not valid[quality]),
                meters.midi_verdict(share, rules["midi"]),
            ]
            pop = receipts["B"]["sevenths"]["real"][quality]["separation"]
            found[quality].update(
                blind=not valid[quality],
                sound_verdict=verdicts[0],
                midi_verdict=verdicts[1],
                kept=meters.kept(verdicts),
                failed="fail" in verdicts,
                difference_to_billboard=sound["separation"] - pop if values else None,
            )
    rows = [
        dict(
            song=sid,
            **{
                "separation " + q: "" if value is None else round(value, 4)
                for q, value in r["sound"].items()
            },
        )
        for sid, r in zip(sealed, results)
    ]
    missed = {
        triad: {
            name: midi_share(results, triad, note)
            for name, note in (("minor seventh", 10), ("major seventh", 11))
        }
        for triad in ("maj", "min")
    }
    return common.write_receipt(
        cfg,
        "F",
        "complete",
        clock,
        needs=("A", "B", "C"),
        rows=rows,
        songs=len(sealed),
        types={q: found[q] for q in SEVENTHS},
        reported_only=dict(maj6=found["maj6"], plain_triads_with_a_sounding_seventh=missed),
    )
