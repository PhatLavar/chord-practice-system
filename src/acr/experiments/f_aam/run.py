"""F-AAM-v1 section 3: AAM's 1,000 mixes from the downloaded ZIP to one PRIVATE training input.

    python -I -m acr.experiments.f_aam.run --archive <0001-1000-audio-mixes.zip>
    python -I -m acr.experiments.f_aam.run --rehearsal     # the same on the 20 local mixes

Nothing is downloaded here. The eight steps run in the note's order and end at the first STOP. Every
finished song is kept on disk, so an interrupted run continues where it was. The receipt is
rewritten after each step. The rehearsal changes only counts, size and md5, and is marked as such.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from importlib import metadata as versions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

import acr
from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit.archive import file_digests
from acr.data.clip_cache import section_sha256
from acr.experiments.auxaudit import pitch_check
from acr.experiments.auxaudit.common import load as load_audit
from acr.experiments.f_aam import inputs, labels, mixes
from acr.experiments.f_aux.cache import extract_waves, single_threaded
from acr.experiments.f_aux.check import load_songs
from acr.experiments.f_aux.protocol import PLAN_AAM, check_tools, load_plan, pinned
from acr.vocabulary import encode

STEPS = {
    1: "File",
    2: "Inventory",
    3: "Same songs as audited",
    4: "Bad files",
    5: "Pitch check",
    6: "Controls",
    7: "Enough left",
    8: "Level",
}
STOPPED = "AAM not usable as tested"
CHUNK = 5  # songs per WSL launch
SOURCES = ("f_aam/run.py", "f_aam/labels.py", "f_aam/mixes.py", "f_aux/cache.py")
SOURCES = tuple("src/acr/experiments/" + name for name in SOURCES) + (
    "src/acr/data/auxaudit/pitch.py",
    "src/acr/data/chroma.py",
    "src/acr/data/nnls.py",
    "src/acr/experiments/auxaudit/pitch_check.py",
)


class Stop(Exception):
    """A locked STOP rule: the study ends without training."""


class Halt(Exception):
    """Stop and report. This is no verdict on AAM; `status` goes into the receipt."""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


# Settings ------------------------------------------------------------------------------------


def song_ids(spec):
    songs = spec["songs"]
    return songs.get("ids") or [f"{n:04d}" for n in range(songs["first"], songs["last"] + 1)]


def rehearsal_plan(plan):
    """The locked plan for the 20 local mixes: every count is scaled, no other limit changes."""
    spec, count = copy.deepcopy(plan["aam"]), 1000
    small = Path(spec["same_songs"]["small_pack"])
    ids = sorted(path.name[:4] for path in small.glob("*_mix.mp3"))
    share = len(ids) / count
    spec["songs"] = dict(ids=ids)
    spec["archive"].update(name="rehearsal-mixes.zip", bytes=None, md5=None)
    spec["labels"]["sha256"] = None
    spec["bad_files"]["maximum_songs"] = int(spec["bad_files"]["maximum_songs"] * share)
    spec["controls"]["K1_songs"] = len(ids)
    spec["minimum_labelled_hours"] *= share
    spec["rehearsal"] = f"{len(ids)} local mixes; never the real data stage"
    root = plan["data_stage"]["rehearsal_root"]
    name = plan["inputs_name"] + inputs.MARK + ".zip"
    paths = dict(work=f"{root}/work", reports=root, input=f"{root}/{name}")
    return dict(plan, aam=spec, data_stage=dict(plan["data_stage"], **paths))


def rehearsal_archive(plan, output):
    """The 20 local mixes in one ZIP without a top folder, like the publisher's other ZIPs.

    The audited songs become 16-bit FLAC, the format of the full mixes, so step 3 compares two
    encodings there. The others stay the small pack's mp3 files, byte for byte.
    """
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        part = output.with_name(output.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as archive:
            for sid in song_ids(plan["aam"]):
                raw, suffix = small_mix(plan["aam"], sid).read_bytes(), "mp3"
                if sid in plan["aam"]["same_songs"]["ids"]:
                    samples, rate = mixes.decode(raw)
                    raw, suffix = mixes.encode_flac(samples, rate), "flac"
                info = zipfile.ZipInfo(f"{sid}_mix.{suffix}", date_time=(*inputs.SEALED, 0, 0, 0))
                archive.writestr(info, raw)
        part.replace(output)
    return output


def small_mix(spec, sid):
    return Path(spec["same_songs"]["small_pack"]) / f"{sid}_mix.mp3"


def git(*arguments):
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.returncode, result.stdout.strip()


def require_source(tag):
    """The real run uses exactly the tagged code and configs of this checkout."""
    if Path("src").resolve() not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    if git("rev-parse", "--verify", tag + "^{commit}")[0]:
        raise ValueError(f"The data stage runs at the tag {tag}, which does not exist here")
    code, changed = git("diff", "--name-only", tag, "--", "src", "configs")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "src", "configs")[1]
    if code or changed or untracked:
        raise ValueError(f"src/ or configs/ differs from {tag}: {changed or untracked}")


# Work kept on disk ---------------------------------------------------------------------------


class Clock:
    """Computing seconds of all sessions together, against the local limit."""

    def __init__(self, path, cap):
        self.path, self.cap, self.started = path, cap, time.monotonic()
        self.before = read_json(path)["seconds"] if path.exists() else 0.0

    def spent(self):
        return self.before + time.monotonic() - self.started

    def check(self):
        write_json(self.path, dict(seconds=self.spent()))
        if self.spent() > self.cap:
            raise Halt("TOO SLOW", f"the local limit of {self.cap / 3600:g} h is used up")


def save(path, arrays, record):
    """Arrays first, then the JSON that marks the item as finished."""
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path.with_name(path.name + ".npz"))
    write_json(path.with_name(path.name + ".json"), record)


def done(path):
    return Path(path).with_name(Path(path).name + ".json").is_file()


def record(path):
    return read_json(Path(path).with_name(Path(path).name + ".json"))


def arrays(path):
    with np.load(Path(path).with_name(Path(path).name + ".npz"), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def read_task(task):
    """Decode a few songs and extract their chroma; every song is saved with its facts.

    Every second frame is kept, as F reads them, unless `extract` in the task says otherwise.
    """
    started, found = time.perf_counter(), {}

    def waves():
        for path, source in task["songs"]:
            try:
                raw = mixes.read(source)
                samples, rate = mixes.decode(raw)
            except ValueError as error:
                found[path] = dict(error=str(error))
                continue
            found[path] = mixes.facts(raw, samples, rate)
            if found[path]["finite"]:
                yield path, samples.mean(axis=1), rate

    chromas = dict(extract_waves(waves(), task["tools"], **task.get("extract", {})))
    seconds = (time.perf_counter() - started) / len(task["songs"])
    for path, facts in found.items():
        chroma = {"x": chromas[path]} if path in chromas else {}
        save(path, chroma, dict(facts, seconds=seconds))


def pitch_task(task):
    """The unchanged v1.2.1 measurement of one file. A mix is handed over as a temporary file."""
    if isinstance(task["source"], tuple):  # an AAM mix; v1.2.1's own reader refuses songs 04xx
        with tempfile.TemporaryDirectory(prefix="f-aam-") as folder:
            path = Path(folder) / "mix"
            path.write_bytes(mixes.read(task["source"]))
            _, measured, seconds = pitch_check.measure(dict(task, source=str(path)))
    else:
        _, measured, seconds = pitch_check.measure(task)
    empty = np.full(12, np.nan)
    vectors = np.array([empty if v is None else v for v, _ in measured]).reshape(-1, 12)
    kept = np.array([count for _, count in measured], dtype=np.int64)
    save(task["path"], dict(vectors=vectors, kept=kept), dict(seconds=seconds))


def work(function, tasks, workers, label, clock):
    """Every task saves its own result; the clock is checked after each one."""
    started, step = time.monotonic(), max(1, len(tasks) // 20)

    def progress(count):
        clock.check()
        if count % step == 0 or count == len(tasks):
            elapsed = time.monotonic() - started
            left = elapsed / count * (len(tasks) - count) / 60
            print(f"{label}: {count}/{len(tasks)}, about {left:.0f} min left", flush=True)

    if workers <= 1:
        for count, task in enumerate(tasks, 1):
            function(task)
            progress(count)
        return
    with single_threaded(), ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, task) for task in tasks]
        try:
            for count, future in enumerate(as_completed(futures), 1):
                future.result()
                progress(count)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


# The data stage ------------------------------------------------------------------------------


class Stage:
    def __init__(self, plan, archive, rehearsal, workers=None, again=False):
        self.plan, self.spec, self.rehearsal = plan, plan["aam"], rehearsal
        self.archive, self.again = Path(archive), again
        paths = plan["data_stage"]
        self.folder, self.reports = Path(paths["work"]), Path(paths["reports"])
        self.output = Path(paths["input"])
        self.workers = workers or max(
            1, min(self.spec["compute"]["workers"], (os.cpu_count() or 1) - 2)
        )
        self.receipt_path = self.reports / "data-stage.json"
        self.audit = load_audit(pinned(self.spec["pitch_config"]))
        self.facts, self.reasons, self.receipt = {}, {}, {}

    # Receipt

    def write(self, **values):
        self.receipt.update(values, compute_seconds=round(self.clock.spent(), 1))
        write_json(self.receipt_path, self.receipt)

    def step(self, number, holds, reason, **values):
        """Record one step. A failed one ends the study with the locked wording."""
        row = dict(step=number, name=STEPS[number], status="pass" if holds else "STOP", **values)
        self.receipt["steps"].append(row)
        self.write()
        print(f"step {number} ({STEPS[number]}): {row['status']}", flush=True)
        if not holds:
            raise Stop(f"step {number} ({STEPS[number]}): {reason}")

    def run(self):
        """Every step to the sealed input. Returns the receipt."""
        if self.receipt_path.exists():
            earlier = read_json(self.receipt_path)
            if earlier["status"] in ("STOP", "complete"):
                raise FileExistsError(f"The data stage has ended: {self.receipt_path}")
        for path in (self.folder, self.reports):
            path.mkdir(parents=True, exist_ok=True)
        self.clock = Clock(self.folder / "clock.json", self.spec["compute"]["cap_seconds"])
        self.receipt = dict(
            protocol=self.plan["protocol"],
            stage="data",
            rehearsal=self.rehearsal,
            status="running",
            aam_sha256=section_sha256(self.spec),
            revision=git("rev-parse", "HEAD")[1],
            code_tag=None if self.rehearsal else self.plan["data_stage"]["tag"],
            isolated_python=bool(sys.flags.isolated),
            workers=self.workers,
            timings={},  # of this session; compute_seconds counts all of them
            steps=[],
        )
        try:
            self.steps()
        except Stop as stop:
            self.write(status="STOP", verdict=STOPPED, reason=str(stop))
            print(f"STOP: {STOPPED}. {stop}", flush=True)
        except Halt as halt:
            self.write(status=halt.status, reason=str(halt))
            print(f"{halt.status}: {halt}", flush=True)
        return self.receipt

    def steps(self):
        jobs = (
            ("file", self.check_file),
            ("inventory", self.check_inventory),
            ("labels", self.read_labels),
            ("smoke", self.smoke),
            ("same_songs", self.check_same_songs),
            ("features", self.read_songs),
            ("bad_files", self.check_bad_files),
            ("pitch", self.check_pitch),
            ("controls", self.check_controls),
            ("hours", self.check_hours),
            ("level", self.check_level),
            ("input", self.seal),
        )
        for name, job in jobs:
            started = time.monotonic()
            job()
            self.receipt["timings"][name] = round(time.monotonic() - started, 1)
            self.write()
        self.write(status="complete")

    # Steps 1 and 2

    def check_file(self):
        locked, size = self.spec["archive"], self.archive.stat().st_size
        md5, sha256 = file_digests(self.archive)
        found = dict(name=self.archive.name, bytes=size, md5=md5, sha256=sha256)
        self.write(archive=found)
        if self.rehearsal:
            self.step(1, True, "", found=found, note="rehearsal: size and md5 have no pin")
            return
        holds = (size, md5) == (locked["bytes"], locked["md5"])
        if not holds and not self.again:
            raise Halt(
                "DOWNLOAD ONCE MORE",
                f"size or md5 differs from the lock: {size}, {md5}. The note allows one repeated "
                "download; run again on it with --repeated-download",
            )
        self.step(1, holds, "size or md5 differs after one repeated download", found=found)

    def check_inventory(self):
        self.ids = song_ids(self.spec)
        self.members, found = mixes.inventory(self.archive, self.ids)
        if found["layout"]:
            self.write(inventory=found)
            raise Halt("UNKNOWN LAYOUT", "; ".join(found["layout"][:5]))
        self.step(2, not found["problems"], "; ".join(found["problems"]), **found)

    def read_labels(self):
        """Annotations, MIDI support and N rules; the same numbers as when the code was written."""
        self.songs = labels.read_songs(self.spec, self.ids)
        found, locked = labels.digest(self.songs), self.spec["labels"]["sha256"]
        if locked and found != locked:
            raise ValueError("Annotations or MIDI give other labels than the pinned ones")
        self.tools = read_json(Path(self.plan["tools"]["root"]) / "tools.json")
        check_tools(self.plan, self.tools)
        identity = dict(
            archive_sha256=self.receipt["archive"]["sha256"],
            aam_sha256=section_sha256(self.spec),
            labels_sha256=found,
            source_sha256_lf={path: lf_sha256(path) for path in SOURCES},
            nnls=self.tools["plugin_sha256"],
            python=platform.python_version(),
            libraries={name: versions.version(name) for name in pitch_check.LIBRARIES},
        )
        path = self.folder / "identity.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError(f"{self.folder} belongs to another archive, recipe or code")
        write_json(path, identity)
        self.write(identity=identity)
        for name in ("songs", "pitch"):
            (self.folder / name).mkdir(exist_ok=True)

    # Work items

    def song(self, sid):
        return self.folder / "songs" / sid

    def pitch(self, name, shift=0):
        return self.folder / "pitch" / (f"{name}.shift{shift:+d}" if shift else name)

    def source(self, sid):
        return (str(self.archive), self.members[sid])

    def extract(self, sources, label, chunk):
        """sources: [(path without suffix, ZIP member or file)]; finished ones are kept."""
        open_ones = [(str(path), source) for path, source in sources if not done(path)]
        chunks = [open_ones[i : i + chunk] for i in range(0, len(open_ones), chunk)]
        tasks = [dict(songs=part, tools=self.tools) for part in chunks]
        work(read_task, tasks, self.workers, label, self.clock)

    def segments(self, ids):
        """The chord segments of v1.2.1: every encodable label, supported by the MIDI or not."""
        return [
            pitch_check.segment(f"{sid}#{index:03d}", sid, "song", raw, harte, start, end)
            for sid in ids
            for index, (raw, harte, start, end) in enumerate(self.songs[sid]["segments"])
            if encode(harte) > 0
        ]

    def measure(self, groups, source, label, shifts=None):
        """groups: {file: segments}. Longest files first, one result per file on disk."""
        tasks = []
        for name, group in groups.items():
            shift = (shifts or {}).get(name, 0)
            path = self.pitch(name, shift)
            if not done(path):
                task = pitch_check.make_task(name, source(name), group, shift)
                tasks.append(dict(task, path=str(path)))
        tasks.sort(key=lambda task: -sum(end - start for start, end in task["spans"]))
        work(pitch_task, tasks, self.workers, label, self.clock)

    def vectors(self, name, shift=0):
        data = arrays(self.pitch(name, shift))
        return [
            (None if np.isnan(vector).any() else vector, int(kept))
            for vector, kept in zip(data["vectors"], data["kept"])
        ]

    def attach(self, groups):
        for name, group in groups.items():
            for s, (vector, kept) in zip(group, self.vectors(name), strict=True):
                s["vector"], s["kept"] = vector, kept

    # Smoke

    def smoke(self):
        """12 songs through features and pitch check. They are kept; no score is printed."""
        kept = self.folder / "smoke.json"
        if kept.exists():  # an earlier session measured it on an empty folder
            self.judge_smoke(read_json(kept))
            return
        count, cap = self.spec["compute"]["smoke_songs"], self.spec["compute"]["cap_seconds"]
        chosen = self.ids[:: max(1, len(self.ids) // count)][:count]
        items = [(self.song(sid), self.source(sid)) for sid in chosen]
        chunk = max(1, len(items) // max(1, self.workers))
        self.extract(items, "smoke features", chunk)
        readable = [sid for sid in chosen if record(self.song(sid)).get("finite")]
        groups = pitch_check.by_file(self.segments(readable))
        self.measure(groups, self.source, "smoke pitch")

        def length(ids):
            return sum(self.songs[sid]["end"] for sid in ids)

        rate = dict(
            features=sum(record(self.song(sid))["seconds"] for sid in chosen) / length(chosen),
            pitch=sum(record(self.pitch(sid))["seconds"] for sid in groups)
            / max(length(groups), 1),
        )
        guitar, _, _ = self.guitarset()
        share = self.spec["controls"]["K1_songs"] / len(self.ids)
        seconds = dict(
            preparation=sum(self.receipt["timings"].values()),
            features=rate["features"] * length(self.ids) / self.workers,
            pitch=rate["pitch"] * length(self.ids) / self.workers,
            K1=rate["pitch"] * length(self.ids) * share / self.workers,
            K3=rate["pitch"] * sum(s["end"] - s["start"] for s in guitar) / self.workers,
        )
        found = dict(
            songs=chosen,
            predicted_seconds={k: round(v) for k, v in seconds.items()},
            predicted_hours=sum(seconds.values()) / 3600,
            limit_hours=cap / 3600,
        )
        write_json(kept, found)
        self.judge_smoke(found)

    def judge_smoke(self, found):
        self.write(smoke=found)
        hours, limit = found["predicted_hours"], found["limit_hours"]
        print(f"smoke: about {hours:.1f} h of computing in total", flush=True)
        if hours > limit:
            raise Halt("TOO SLOW", f"{hours:.1f} h predicted, {limit:g} h allowed")

    # Steps 3 and 4

    def chroma(self, name):
        return arrays(self.song(name)).get("x")

    def check_same_songs(self):
        limits, rows = self.spec["same_songs"], []
        items = [(self.song(sid), self.source(sid)) for sid in limits["ids"]]
        items += [
            (self.song(f"{sid}-small"), str(small_mix(self.spec, sid))) for sid in limits["ids"]
        ]
        self.extract(items, "audited songs", 2)
        for sid in limits["ids"]:
            small, full = record(self.song(f"{sid}-small")), record(self.song(sid))
            chromas = self.chroma(sid), self.chroma(f"{sid}-small")
            row = dict(song=sid, error=full.get("error"), holds=False)
            if chromas[0] is not None:
                row["length_difference"] = full["duration"] - small["duration"]
                row["similarity"] = similarity(*chromas)
                row["holds"] = (
                    abs(row["length_difference"]) <= limits["length_seconds"]
                    and row["similarity"] >= limits["minimum_similarity"]
                )
            rows.append(row)
        failed = [row["song"] for row in rows if not row["holds"]]
        self.step(3, not failed, "not the audited songs: " + ", ".join(failed), songs=rows)

    def read_songs(self):
        items = [(self.song(sid), self.source(sid)) for sid in self.ids]
        self.extract(items, "features", CHUNK)
        self.facts = {sid: record(self.song(sid)) for sid in self.ids}

    def check_bad_files(self):
        limits = self.spec["bad_files"]
        self.empty, clipped = {}, []
        for sid in self.ids:
            facts, song, x = self.facts[sid], self.songs[sid], self.chroma(sid)
            if x is not None:
                self.empty[sid] = empty_share(x, song["chords"])
                if facts["full_scale_share"] > limits["report_full_scale_share"]:
                    clipped.append(sid)
            reasons = file_problems(facts, song["end"], self.empty.get(sid), limits)
            if reasons:
                self.reasons[sid] = "; ".join(reasons)
        bad = dict(sorted(self.reasons.items()))
        self.left = [sid for sid in self.ids if sid not in bad]
        self.step(
            4,
            len(bad) <= limits["maximum_songs"],
            f"{len(bad)} bad files, at most {limits['maximum_songs']} allowed",
            excluded=bad,
            maximum_songs=limits["maximum_songs"],
            songs_above_0_1_percent_full_scale=clipped,
            songs_left=len(self.left),
        )

    # Steps 5 and 6

    def check_pitch(self):
        gates = self.spec["pitch_check"]
        self.scored = self.segments(self.left)
        groups = pitch_check.by_file(self.scored)
        self.measure(groups, self.source, "pitch check")
        self.attach(groups)
        hashes = {sid: self.facts[sid]["sha256"] for sid in self.left}
        conflicts = pitch_check.deduplicate(self.scored, hashes)
        self.pool = pitch_check.p2_pool(self.scored, 1)
        first = pitch_check.p1(pitch_check.scored_rows(self.scored), gates["minimum_win_share"])
        second = pitch_check.p2(self.pool, gates["maximum_flagged_share"])
        table = self.folder / "pitch-segments.csv"
        pitch_check.write_table(table, pitch_check.segment_rows(self.scored))
        self.step(
            5,
            first["holds"] and second["holds"],
            f"win share {first['win_share']}, flagged share {second['flagged_share']}",
            P1=first,
            P2=second,
            identical_audio_with_other_labels=conflicts,
            songs_without_chord_segment=sorted(set(self.left) - set(groups)),
            segments_table=dict(path=table.as_posix(), sha256=sha256_file(table)),
        )
        for sid in pitch_check.twins(second["flagged_files"], self.scored):
            self.reasons[sid] = "flagged by the pitch check"
        self.left = [sid for sid in self.left if sid not in self.reasons]

    def guitarset(self):
        """K3: the train recordings of players 00 to 03, as in v1.2.1."""
        return pitch_check.load_guitarset(self.audit)

    def check_controls(self):
        """v1.2.1's three controls on the songs that went through the pitch check."""
        gates, controls = self.spec["pitch_check"], self.spec["controls"]
        seed = controls["seed"]
        plan = pitch_check.shift_plan(self.pool, controls["K1_songs"], seed)
        self.measure({sid: self.pool[sid] for sid in plan}, self.source, "control K1", plan)
        shifted = {sid: [v for v, _ in self.vectors(sid, k)] for sid, k in plan.items()}
        minimum = controls["K1_minimum_followed_share"]
        first = pitch_check.k1(plan, self.pool, None, shifted, minimum)
        second = pitch_check.k2(self.scored, seed, gates["minimum_win_share"])

        guitar, files, recordings = self.guitarset()
        groups = pitch_check.by_file(guitar)
        self.measure(groups, lambda name: files[name], "control K3")
        self.attach(groups)
        pitch_check.deduplicate(guitar, pitch_check.hash_files(files))
        third = dict(
            recordings=recordings,
            P1=pitch_check.p1(pitch_check.scored_rows(guitar), gates["minimum_win_share"]),
            P2=pitch_check.p2(pitch_check.p2_pool(guitar, 1), gates["maximum_flagged_share"]),
        )
        third["valid"] = third["P1"]["holds"] and third["P2"]["holds"]
        found = dict(K1=first, K2=second, K3=third)
        failed = [name for name, control in found.items() if not control["valid"]]
        self.step(6, not failed, "control not valid: " + ", ".join(failed), seed=seed, **found)

    # Steps 7 and 8

    def check_hours(self):
        self.training = {}
        for sid in self.left:
            x = self.chroma(sid)
            y = labels.frames(len(x), self.songs[sid]["spans"])
            self.training[sid] = dict(x=x, y=labels.mask_empty_chords(x, y))
        found = labels.account({sid: song["y"] for sid, song in self.training.items()})
        masked = sum(
            int((labels.frames(len(song["x"]), self.songs[sid]["spans"]) != song["y"]).sum())
            for sid, song in self.training.items()
        )
        minimum = self.spec["minimum_labelled_hours"]
        self.step(
            7,
            found["labelled_hours"] >= minimum,
            f"{found['labelled_hours']:.2f} labelled hours, at least {minimum:g} needed",
            minimum_hours=minimum,
            songs=len(self.left),
            chord_frames_ignored_for_empty_chroma=masked,
            **found,
        )

    def check_level(self):
        data, _ = load_songs(self.plan)
        songs = inputs.training_songs(self.training)
        songs = inputs.normalized(songs, self.plan["normalization"])
        found = inputs.level(self.plan, data["train"], songs)
        self.step(8, found.pop("passed"), "AAM is louder or quieter than the songs", **found)

    # Input

    def table(self):
        """One row per song of the archive."""
        rows = []
        for sid in self.ids:
            facts, y = self.facts[sid], self.training.get(sid, dict(y=np.zeros(0)))["y"]
            rows.append(
                dict(
                    song=sid,
                    member=self.members[sid],
                    status="excluded" if sid in self.reasons else "used",
                    reason=self.reasons.get(sid, ""),
                    labelled_frames=int((y >= 0).sum()),
                    label_end_s=self.songs[sid]["end"],
                    empty_chroma_share=self.empty.get(sid, ""),
                    **{
                        name: facts.get(name, "")
                        for name in ("duration", "rate", "channels", "peak", "full_scale_share")
                    },
                    audio_sha256=facts.get("sha256", ""),
                )
            )
        return rows

    def seal(self):
        cache, table = self.folder / "cache", self.table()
        if cache.exists():  # left by an interruption; its content is computed again
            discard(cache)
        origin = dict(
            rehearsal=self.rehearsal,
            archive={k: v for k, v in self.receipt["archive"].items()},
            labels_sha256=self.receipt["identity"]["labels_sha256"],
        )
        meta = inputs.write_cache(cache, self.plan, self.training, table, origin)
        write_rows(self.reports / "data-songs.csv", table)
        excerpts = {}
        for sid in inputs.excerpt_songs(self.plan, inputs.training_songs(self.training)):
            samples, rate = mixes.decode(mixes.read(self.source(sid)))
            seconds = self.spec["excerpts"]["seconds"]
            excerpts[sid] = inputs.excerpt(samples, rate, seconds)
        # Built in the work folder first: a file already at the target must be the same input.
        draft = self.folder / self.output.name
        draft.unlink(missing_ok=True)
        sealed = inputs.package(cache, excerpts, self.tools, self.plan, draft)
        if not self.output.exists():
            self.output.parent.mkdir(parents=True, exist_ok=True)
            draft.replace(self.output)
        elif sha256_file(self.output) != sealed["sha256"]:
            raise FileExistsError(f"Refusing to overwrite {self.output}")
        counts = {k: meta[k] for k in ("songs", "windows", "labelled_frames", "labelled_hours")}
        sealed = dict(sealed, path=self.output.as_posix(), **counts)
        self.write(input=sealed, excerpts=sorted(excerpts))


# Pure rules ----------------------------------------------------------------------------------


def similarity(a, b):
    """Median over frames of the cosine similarity of two chromas; two empty frames are skipped."""
    count = min(len(a), len(b))
    a, b = (np.asarray(x[:count], dtype=np.float64) for x in (a, b))
    lengths = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    either = (lengths[0] > 0) | (lengths[1] > 0)
    if not either.any():
        return 0.0
    product = np.maximum(lengths[0] * lengths[1], np.finfo(float).tiny)
    return float(np.median(((a * b).sum(axis=1) / product)[either]))


def empty_share(x, chords):
    """Share of the frames under a chord label whose chroma is empty. N may be silent."""
    y = labels.frames(len(x), chords)
    named = y > 0
    return float((np.asarray(x)[named] == 0).all(axis=1).mean()) if named.any() else 0.0


def file_problems(facts, end, empty, limits):
    """Step 4 for one song: every reason to exclude it."""
    if "error" in facts:
        return [facts["error"]]
    if not facts["finite"]:
        return ["non-finite samples"]
    problems = []
    if facts["duration"] < end - limits["end_seconds"]:
        problems.append(f"audio ends {end - facts['duration']:.2f} s before the last label")
    if facts["peak"] < limits["minimum_peak"]:
        problems.append(f"peak {facts['peak']:.4f}")
    if facts["full_scale_share"] > limits["maximum_full_scale_share"]:
        problems.append(f"{facts['full_scale_share']:.1%} of samples at full scale")
    if empty > limits["maximum_empty_chroma_share"]:
        problems.append(f"{empty:.1%} of labelled frames with empty chroma")
    return problems


def discard(folder):
    """Remove this run's own half-written cache, file by file."""
    for path in sorted(folder.iterdir()):
        path.unlink()
    folder.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_AAM)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--repeated-download", action="store_true")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("the archive is untrusted: run python with -I")
    plan = load_plan(args.plan)
    if args.rehearsal:
        if args.archive or args.repeated_download:
            parser.error("the rehearsal builds its own archive from the 20 local mixes")
        plan = rehearsal_plan(plan)
        root = Path(plan["data_stage"]["reports"])
        args.archive = rehearsal_archive(plan, root / plan["aam"]["archive"]["name"])
    else:
        args.archive = args.archive or Path(plan["aam"]["archive"]["path"])
        require_source(plan["data_stage"]["tag"])
    stage = Stage(plan, args.archive, args.rehearsal, again=args.repeated_download)
    receipt = stage.run()
    print(json.dumps({k: receipt.get(k) for k in ("status", "reason", "input")}, indent=2))
    print("receipt:", stage.receipt_path)
    if receipt["status"] != "complete":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
