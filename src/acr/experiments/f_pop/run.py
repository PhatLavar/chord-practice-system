"""F-POP-v1 stage 1: POP909-CL's MIDI files to one PRIVATE training input, in 13 checks.

    python -I -m acr.experiments.f_pop.run --trial --until 5   # labels and presets, minutes
    python -I -m acr.experiments.f_pop.run --until 6           # at the data tag: with the pilot
    python -I -m acr.experiments.f_pop.run                     # goes on to the sealed input

Nothing is downloaded. The checks run in the note's order and end at the first failure. Finished
songs stay on disk, so an interrupted run continues where it was; no rendered audio is kept.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import meters
from acr.data.auxaudit.archive import members, safe_unpack, unsafe_reason
from acr.data.clip_cache import section_sha256
from acr.experiments.auxaudit import pitch_check
from acr.experiments.auxaudit.common import load as load_audit
from acr.experiments.auxaudit.common import sample
from acr.experiments.auxaudit.v3_common import pooled
from acr.experiments.f_aam import inputs
from acr.experiments.f_aam.run import (
    Clock,
    Halt,
    Stop,
    arrays,
    discard,
    done,
    file_problems,
    git,
    record,
    require_source,
    work,
)
from acr.experiments.f_aux.check import levels
from acr.experiments.f_aux.protocol import check_tools, pinned
from acr.experiments.f_pop import labels, render, sealing
from acr.experiments.f_pop.protocol import CONFIG, load
from acr.experiments.f_pop.sealing import SOURCE
from acr.experiments.f_pop.song import BEAT
from acr.experiments.f_pop.tasks import preset_task, read_song, song_task, timing_task
from acr.vocabulary import QUALITIES

CHECKS = {
    1: "Files",
    2: "Inventory",
    3: "Label code",
    4: "Labels against the played notes",
    5: "Presets",
    6: "Pilot",
    7: "Bad songs",
    8: "Timing",
    9: "Pitch in the sound",
    10: "Controls",
    11: "Level",
    12: "Enough left",
    13: "ZIP",
}
ENDED = "NOT ADMITTED: POP909-CL is not used and the recipe stays songs + RWC-Pop"
REPAIR = "REPAIR THE CODE"
HERE, DATA = "src/acr/experiments/", "src/acr/data/"
SOURCES = (
    *(
        HERE + "f_pop/" + name + ".py"
        for name in ("run", "song", "labels", "relabel", "render", "tasks")
    ),
    HERE + "f_aam/run.py",
    HERE + "f_aux/cache.py",
    HERE + "auxaudit/pitch_check.py",
    *(DATA + "auxaudit/" + name + ".py" for name in ("meters", "pitch", "played")),
    DATA + "nnls.py",
)


# The data stage ------------------------------------------------------------------------------


class Stage:
    def __init__(self, plan, trial=False, until=13, workers=None, again=False):
        self.plan, self.spec, self.trial, self.until = plan, plan[SOURCE], trial, until
        self.again, self.name = again, plan["inputs_name"]
        paths = plan["data_stage"]
        self.folder, self.reports = Path(paths["work"]), Path(paths["reports"])
        self.output = Path(paths["input"])
        if trial:
            root = Path(paths["trial_root"])
            self.name += inputs.MARK
            self.folder, self.reports, self.output = (
                root / "work",
                root,
                root / (self.name + ".zip"),
            )
        self.receipt_path = self.reports / "data-stage.json"
        self.workers = workers or max(
            1, min(self.spec["compute"]["workers"], (os.cpu_count() or 1) - 2)
        )
        self.reasons, self.receipt = {}, {}

    # Receipt

    def write(self, **values):
        self.receipt.update(values, compute_seconds=round(self.clock.spent(), 1))
        write_json(self.receipt_path, self.receipt)

    def step(self, number, problems, otherwise=None, **values):
        """Record one check. A failed one ends the trial, or stops for a repair (`otherwise`)."""
        status = "pass" if not problems else otherwise or "END"
        self.receipt["checks"].append(
            dict(check=number, name=CHECKS[number], status=status, **values)
        )
        self.write()
        print(f"check {number} ({CHECKS[number]}): {status}", flush=True)
        if problems:
            more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
            reason = f"check {number} ({CHECKS[number]}): " + "; ".join(problems[:5]) + more
            raise Halt(otherwise, reason) if otherwise else Stop(reason)

    def run(self):
        """Every check up to `until`. Returns the receipt."""
        if self.receipt_path.exists():
            if read_json(self.receipt_path)["status"] in ("END", "complete"):
                raise FileExistsError(f"The data stage has ended: {self.receipt_path}")
        for path in (self.folder / "songs", self.folder / "presets", self.reports):
            path.mkdir(parents=True, exist_ok=True)
        self.clock = Clock(self.folder / "clock.json", self.spec["compute"]["cap_seconds"])
        self.receipt = dict(
            protocol=self.plan["protocol"],
            stage="data",
            rehearsal=self.trial,
            status="running",
            pop909_sha256=section_sha256(self.spec),
            revision=git("rev-parse", "HEAD")[1],
            code_tag=None if self.trial else self.plan["data_stage"]["tag"],
            isolated_python=bool(sys.flags.isolated),
            workers=self.workers,
            timings={},  # of this session; compute_seconds counts all of them
            checks=[],
        )
        try:
            self.steps()
        except Stop as stop:
            self.write(status="END", verdict=ENDED, reason=str(stop))
            print(f"{ENDED}. {stop}", flush=True)
        except Halt as halt:
            self.write(status=halt.status, reason=str(halt))
            print(f"{halt.status}: {halt}", flush=True)
        return self.receipt

    def steps(self):
        jobs = (
            self.check_files,
            self.check_inventory,
            self.check_label_code,
            self.check_notes,
            self.check_presets,
            self.check_pilot,
            self.check_bad_songs,
            self.check_timing,
            self.check_pitch,
            self.check_controls,
            self.check_level,
            self.check_hours,
            self.check_zip,
        )
        for number, job in enumerate(jobs[: self.until], 1):
            started = time.monotonic()
            job()
            self.receipt["timings"][CHECKS[number]] = round(time.monotonic() - started, 1)
            self.write()
        self.write(
            status="complete" if self.until == len(jobs) else f"paused after check {self.until}"
        )

    # Checks 1 to 3

    def check_files(self):
        """Sizes and hashes of section 4; each archive goes once into a new folder of its own."""
        problems, found = [], {}
        for name, pin in self.spec["files"].items():
            path = Path(pin["path"])
            row = file_identity(path) if path.is_file() else dict(bytes=None)
            found[name] = row
            problems += [
                f"{name}: another {key}" for key, value in row.items() if value != pin[key]
            ]
        if problems and not self.again:
            self.write(files=found)
            text = "; ".join(problems)
            raise Halt("DOWNLOAD ONCE MORE", text + "; then run with --repeated-download")
        if not problems:
            problems = self.unpack()
        self.write(files=found)
        self.step(1, problems, found=found)

    def unpack(self):
        """Every unpacked file that we use has its own pin."""
        for name in ("fluidsynth", "fluidr3"):
            target = Path(self.spec["unpacked"][name]["folder"])
            if not target.exists():
                safe_unpack(self.spec["files"][name]["path"], target)
        wrong = []
        for part in self.spec["unpacked"].values():
            for name, sha in part["files"].items():
                path = Path(part["folder"]) / name
                if not path.is_file() or sha256_file(path) != sha:
                    wrong.append("unpacked file differs from its pin: " + name)
        self.tools = dict(
            fluidsynth=str(Path(self.spec["tools"]["fluidsynth"]).resolve()),
            soundfonts={
                k: str(Path(v).resolve()) for k, v in self.spec["tools"]["soundfonts"].items()
            },
        )
        return wrong

    def check_inventory(self):
        """The MIDI files are read from their ZIP and never written to disk."""
        rules, archive = self.spec["inventory"], self.spec["files"]["pop909-cl"]["path"]
        listing = members(archive)
        problems = [f"unsafe member: {n}" for n, kind, _ in listing if unsafe_reason(n, kind)]
        files = [name for name, kind, _ in listing if kind == "file"]
        midi = {Path(name).stem: name for name in files if name.endswith(".mid")}
        others = sorted(set(files) - set(midi.values()))
        if len(midi) != rules["songs"] or len(files) != len(set(files)):
            problems.append(f"{len(midi)} MIDI files")
        if others != rules["other_members"]:
            problems.append(f"other members: {others[:3]}")
        self.ids = sorted(midi)
        tempos = render.tempos(self.ids, self.recipe_rules(self.spec["rendering"]["instruments"]))
        with zipfile.ZipFile(archive) as stream:
            self.raw = {sid: stream.read(midi[sid]) for sid in self.ids}
        tasks = [(sid, self.raw[sid], tempos[sid]) for sid in self.ids]
        rows = pooled(read_song, tasks, self.workers, "songs", self.clock)
        self.songs = {row["sid"]: row for row in rows}
        problems += [
            f"{row['sid']}: {'; '.join(row['problems'])}" for row in rows if row["problems"]
        ]
        meters_found = Counter(
            " then ".join(f"{top}/{low}" for _, top, low in row["song"].meters)
            for row in rows
            if row["song"]
        )
        other_beat = [
            row["sid"] for row in rows if row["song"] and row["song"].tempos[:1] != [BEAT]
        ]
        self.step(
            2,
            problems,
            midi_files=len(midi),
            other_members=others,
            meters=dict(meters_found),
            beat_is_no_quarter=other_beat,
        )

    def check_label_code(self):
        rules, rows = self.spec["label_code"], self.songs.values()
        made = labels.hand_made()
        wrong = [
            pitches
            for pitches, answer in made
            if labels.name({p % 12 for p in pitches}, pitches[0] % 12)[0] != answer
        ]
        different = {row["sid"]: row["different"] for row in rows if row["different"]}
        marked = sum(row["marked"] for row in rows)
        unlike = {row["sid"]: row["unlike"] for row in rows if row["unlike"]}
        share = 1 - sum(map(len, unlike.values())) / marked if marked else 0.0
        problems = [f"a: {len(wrong)} hand-made groups, first {wrong[0]}"] if wrong else []
        if sum(different.values()) != rules["different_frames"]:
            problems.append(f"b: {sum(different.values())} frames differ in {len(different)} songs")
        if share < rules["minimum_marker_share"]:
            problems.append(f"c: our notes equal {share:.4%} of the marked groups")
        self.step(
            3,
            problems,
            REPAIR if problems else None,
            hand_made_groups=len(made),
            hand_made_wrong=len(wrong),
            compared_frames=sum(row["frames"] for row in rows),
            different_frames=sum(different.values()),
            songs_with_different_frames=different,
            marked_groups=marked,
            equal_note_sets=share,
            unlike_groups={sid: found[:5] for sid, found in unlike.items()},
        )

    # Check 4

    def check_notes(self):
        rules = self.spec["note_check"]
        vectors = {sid: row["vectors"] for sid, row in self.songs.items()}
        self.write(
            hours_before_check_4=dict(zip(("labelled", "ignored"), self.hours(self.ids, ())))
        )
        other = [sid for sid in self.ids if labels.other_pitch(sid, vectors[sid])]
        for sid in other:
            self.reasons[sid] = "labels fit the played notes better at another pitch"
        self.left = [sid for sid in self.ids if sid not in self.reasons]
        vectors = {sid: vectors[sid] for sid in self.left}
        found = labels.shares(vectors)
        verdicts = labels.type_verdicts(found, rules)
        self.dropped = sorted(q for q, reason in verdicts.items() if reason)
        problems = [
            f"{q}: {verdicts.get(q, 'no segment')}"
            for q in rules["must_pass"]
            if verdicts.get(q, "x")
        ]
        if len(other) > rules["maximum_songs_at_another_pitch"]:
            problems.append(f"{len(other)} songs fit better at another pitch")
        errors = self.note_errors(vectors, rules["errors"])
        problems += [
            f"put-in error not caught: {name}" for name, row in errors.items() if not row["caught"]
        ]
        labelled, ignored = self.hours(self.left, self.dropped)
        self.step(
            4,
            problems,
            types={q: dict(row, fails=verdicts[q]) for q, row in found.items()},
            types_left_out=self.dropped,
            types_without_a_claim=[q for q in found if q not in labels.TESTED],
            songs_at_another_pitch=other,
            errors_put_in=errors,
            songs_left=len(self.left),
            hours=labelled,
            labelled_hours=sum(labelled.values()),
            sus_hours=labelled.get("sus2", 0.0) + labelled.get("sus4", 0.0),
            ignored_hours=ignored,
        )

    def hours(self, ids, dropped):
        """By the length of the segments at the tempo each song is played in."""
        return labels.hours(
            [
                (
                    labels.without(self.songs[sid]["segments"], dropped),
                    self.songs[sid]["song"].ppq,
                    self.songs[sid]["pace"],
                )
                for sid in ids
            ]
        )

    def note_errors(self, vectors, rules):
        """Section 5.4: the check must fail on labels that we made wrong."""

        def both_fall(change, types):
            found = labels.shares({s: labels.relabelled(v, change) for s, v in vectors.items()})
            now = {q: found[q]["share"] if q in found else None for q in types}
            caught = all(v is not None and v < rules["below_share"] for v in now.values())
            return dict(shares=now, limit=rules["below_share"], caught=caught)

        chosen = sample(sorted(vectors), rules["moved_songs"], self.spec["seed"])
        change = labels.moved(rules["moved_semitones"])
        named = [s for s in chosen if labels.other_pitch(s, labels.relabelled(vectors[s], change))]
        return {
            "all roots one semitone up": both_fall(labels.moved(rules["roots_up"]), ("maj", "min")),
            "sus2 and sus4 exchanged": both_fall(labels.exchange("sus2", "sus4"), ("sus2", "sus4")),
            "7 and maj7 exchanged": both_fall(labels.exchange("7", "maj7"), ("7", "maj7")),
            "songs moved 3 semitones": dict(
                songs=len(chosen),
                named=len(named),
                minimum=rules["minimum_named"],
                missed=sorted(set(chosen) - set(named)),
                caught=len(named) >= rules["minimum_named"],
            ),
        }

    # Check 5

    def recipe_rules(self, instruments):
        spec = dict(self.spec["rendering"], seed=self.spec["seed"], instruments=instruments)
        return dict(spec, soundfonts=list(self.spec["tools"]["soundfonts"]))

    def settings(self):
        return self.spec["rendering"]["settings"]

    def bind_work(self):
        """Files of another recipe or other code are never continued."""
        self.nnls = read_json(Path(self.plan["tools"]["root"]) / "tools.json")
        check_tools(self.plan, self.nnls)
        identity = dict(
            pop909_sha256=section_sha256(self.spec),
            source_sha256_lf={path: lf_sha256(path) for path in SOURCES},
            nnls=self.nnls["plugin_sha256"],
            python=platform.python_version(),
            libraries={name: pitch_check.metadata.version(name) for name in pitch_check.LIBRARIES},
        )
        path = self.folder / "identity.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError(f"{self.folder} belongs to another recipe or code")
        write_json(path, identity)
        self.write(identity=identity)

    def check_presets(self):
        self.bind_work()
        rules, lists = self.spec["rendering"]["probe"], self.spec["rendering"]["instruments"]
        listed = {font: render.presets(path) for font, path in self.tools["soundfonts"].items()}
        wanted = {
            (role, program)
            for role, groups in lists.items()
            for group in groups.values()
            for program in group["programs"]
        }
        tasks, rows = [], []
        for role, program in sorted(wanted):
            midi_pitch = rules["bass_midi" if role == "BASS" else "midi"]
            for font in listed:
                path = self.folder / "presets" / f"{font}-{program:03d}-{midi_pitch}"
                rows.append(dict(role=role, program=program, soundfont=font, path=path))
                if (
                    (0, program) in listed[font]
                    and not done(path)
                    and str(path) not in {t["path"] for t in tasks}
                ):
                    midi = render.probe_midi(program, midi_pitch, rules)
                    shared = dict(
                        tools=self.tools, settings=self.settings(), seconds=rules["seconds"]
                    )
                    tasks.append(dict(shared, path=str(path), midi=midi, soundfont=font))
        work(preset_task, tasks, self.workers, "presets", self.clock)
        failed, table = set(), []
        for row in rows:
            path, name = row.pop("path"), listed[row["soundfont"]].get((0, row["program"]))
            found = record(path) if name else dict(error="not in the SoundFont", strongest=None)
            passed = found["strongest"] == 0
            failed |= set() if passed else {(row["role"], row["program"])}
            heard = "" if found["strongest"] is None else pitch_name(found["strongest"])
            share = round(found.get("share", 0.0), 4)
            table.append(
                dict(
                    row,
                    name=name,
                    strongest=heard,
                    share=share,
                    passed=passed,
                    error=found["error"],
                )
            )
        self.instruments, short = {}, []
        for role, groups in lists.items():
            self.instruments[role] = {}
            for group, part in groups.items():
                programs = [p for p in part["programs"] if (role, p) not in failed]
                self.instruments[role][group] = dict(part, programs=programs)
                if len(programs) < self.spec["preset_check"]["minimum_per_role"]:
                    short.append(f"{role}, {group}: {len(programs)} presets left")
        kit = render.DRUM_BANK, self.spec["rendering"]["drums"]["program"]
        short += [f"no drum kit in {font}" for font, names in listed.items() if kit not in names]
        path = self.reports / "presets.csv"
        write_rows(path, table)
        self.step(
            5,
            short,
            presets=len(wanted),
            renders=len(table),
            left_the_list=[f"{role} {program}" for role, program in sorted(failed)],
            instruments={
                r: {g: p["programs"] for g, p in groups.items()}
                for r, groups in self.instruments.items()
            },
            table=dict(path=path.as_posix(), sha256_lf=lf_sha256(path)),
        )

    # Check 6

    def song(self, sid, shift=0):
        return self.folder / "songs" / (f"{sid}.shift{shift:+d}" if shift else sid)

    def spans(self, sid):
        """[(start_s, end_s, id)] of all labelled time after check 4."""
        found, pace = self.songs[sid]["song"], self.songs[sid]["pace"]
        return [
            (found.seconds(a, pace), found.seconds(b, pace), y)
            for a, b, y, _ in labels.without(self.songs[sid]["segments"], self.dropped)
            if y >= 0
        ]

    def scored(self, ids):
        """The chord segments in the form of v1.2.1's pitch check."""
        return [
            pitch_check.segment(
                f"{sid}#{index:03d}", sid, "song", labels.written(y), labels.written(y), a, b
            )
            for sid in ids
            for index, (a, b, y) in enumerate(s for s in self.spans(sid) if s[2] > 0)
        ]

    def render_songs(self, ids, label, twice=False, shifts=None):
        """Render and measure; finished songs are kept."""
        tasks = []
        for sid in ids:
            shift = (shifts or {}).get(sid, 0)
            path, recipe = self.song(sid, shift), self.recipes[sid]
            if done(path):
                continue
            task = dict(
                path=str(path),
                midi=render.song_midi(
                    self.songs[sid]["song"], recipe, self.recipe_rules(self.instruments)
                ),
                soundfont=recipe["soundfont"],
                tools=self.tools,
                settings=self.settings(),
                nnls=self.nnls,
                spans=[(a, b) for a, b, y in self.spans(sid) if y > 0],
                shift=shift,
                twice=twice,
            )
            if shift:
                task["expected_sha256"] = record(self.song(sid))["sha256"]
            tasks.append(task)
        tasks.sort(key=lambda task: -len(task["midi"]))
        work(song_task, tasks, self.workers, label, self.clock)

    def draw(self):
        """The recipe of every song, in one table. All 906 are drawn, so exclusions move nothing."""
        rules = self.recipe_rules(self.instruments)
        found = {sid: row["song"] for sid, row in self.songs.items()}
        eligible = render.drum_songs(found, rules["drums"]["meters"])
        self.recipes = render.recipes(self.ids, eligible, rules)
        path = self.reports / "renders.csv"
        write_rows(
            path, [{k: "" if v is None else v for k, v in r.items()} for r in self.recipes.values()]
        )
        self.write(
            renders=dict(
                path=path.as_posix(),
                sha256_lf=lf_sha256(path),
                songs_with_a_drum_meter=len(eligible),
            )
        )

    def length(self, sid):
        found = self.songs[sid]["song"]
        return found.seconds(found.end, self.songs[sid]["pace"])

    def check_pilot(self):
        """12 songs, twice; the forecast is measured on an empty folder once and then kept."""
        self.draw()
        rules, kept = self.spec["pilot"], self.folder / "pilot.json"
        chosen = self.left[:: max(1, len(self.left) // rules["songs"])][: rules["songs"]]
        if not kept.exists():
            self.render_songs(chosen, "pilot", twice=True)
            write_json(kept, self.forecast(chosen))
        found = read_json(kept)
        facts = {sid: record(self.song(sid)) for sid in chosen}
        problems = [f"{sid}: {f['error']}" for sid, f in facts.items() if "error" in f]
        problems += [
            f"{sid}: two renders differ"
            for sid, f in facts.items()
            if not f.get("same_twice", True)
        ]
        if found["predicted_hours"] > rules["maximum_hours"]:
            problems.append(f"{found['predicted_hours']:.1f} h predicted")
        level, loud = {}, []
        if not problems:
            level = self.level_of(chosen)
            loud = self.level_problems(level)
        if loud and not self.settings()["gain_correction_db"]:
            self.write(pilot=dict(found, level=level))
            raise Halt("ONE GAIN CORRECTION", "check 6 (Pilot): " + "; ".join(loud))
        self.step(6, problems + loud, songs=chosen, **found, level=level)

    def forecast(self, chosen):
        """Seconds of the whole stage from the pilot's rates per second of music."""
        seconds = Counter()
        for sid in chosen:
            seconds.update(record(self.song(sid)).get("seconds", {}))
        music = sum(self.length(sid) for sid in chosen)
        whole = sum(self.length(sid) for sid in self.left)
        rate = {name: value / music for name, value in seconds.items()}
        guitar, _, _ = self.guitarset()
        shifted = whole * self.spec["controls"]["K1_songs"] / len(self.left)
        parts = dict(
            so_far=self.clock.spent(),
            songs=sum(rate.values()) * whole / self.workers,
            K1=(rate.get("render", 0) + rate.get("pitch", 0)) * shifted / self.workers,
            K3=rate.get("pitch", 0) * sum(s["end"] - s["start"] for s in guitar) / self.workers,
            meters_and_input=self.spec["compute"]["allowance_seconds"],
        )
        return dict(
            seconds_per_second_of_music={k: round(v, 5) for k, v in rate.items()},
            predicted_seconds={k: round(v) for k, v in parts.items()},
            predicted_hours=sum(parts.values()) / 3600,
            hours_of_music=whole / 3600,
        )

    # Checks 7 and 8

    def training(self, sid):
        """(chroma, ids, reason index) on F's training frames, every second native frame."""
        x, found = arrays(self.song(sid))["x"][::2], self.songs[sid]
        parts = labels.without(found["segments"], self.dropped)
        return (x, *labels.training_labels(x, parts, found["song"].ppq, found["pace"]))

    def check_bad_songs(self):
        limits, bad = self.spec["bad_files"], {}
        self.render_songs(self.left, "songs")
        self.facts, self.empty = {}, {}
        for sid in self.left:
            facts = self.facts[sid] = record(self.song(sid))
            if "error" not in facts and facts["finite"]:
                _, y, why = self.training(sid)
                blank = int((why == labels.REASONS.index(labels.EMPTY)).sum())
                self.empty[sid] = blank / max(1, blank + int((y > 0).sum()))
            found = file_problems(facts, self.length(sid), self.empty.get(sid), limits)
            if found:
                bad[sid] = "; ".join(found)
        self.reasons |= bad
        self.left = [sid for sid in self.left if sid not in bad]
        text = f"{len(bad)} bad songs, at most {limits['maximum_songs']} allowed"
        self.step(
            7,
            [text] if len(bad) > limits["maximum_songs"] else [],
            excluded=bad,
            songs_left=len(self.left),
        )

    def check_timing(self):
        rules, audit = self.spec["timing"], read_json(pinned(self.spec["timing_meter"]["config"]))
        receipt = read_json(pinned(self.spec["timing_meter"]["receipt"]))
        references, part = receipt["median_offsets"], audit["parts"]["B"]
        limits = dict(part["timing_limits"], offset=rules["within"])
        tasks = [
            (str(self.song(s)), self.spans(s), part["minimum_changes_per_third"]) for s in self.left
        ]
        found = pooled(timing_task, tasks, self.workers, "timing", self.clock)
        problems, values = timing_verdict(found, references, rules, limits)
        self.step(8, problems, **values)

    # Checks 9 and 10

    def vectors(self, sid, shift=0):
        data = arrays(self.song(sid, shift))
        return [
            (None if np.isnan(vector).any() else vector, int(kept))
            for vector, kept in zip(data["vectors"], data["kept"])
        ]

    def check_pitch(self):
        gates = self.spec["pitch_check"]
        self.pieces = self.scored(self.left)
        for sid, group in pitch_check.by_file(self.pieces).items():
            for s, (vector, kept) in zip(group, self.vectors(sid), strict=True):
                s["vector"], s["kept"] = vector, kept
        pitch_check.deduplicate(self.pieces, {sid: self.facts[sid]["sha256"] for sid in self.left})
        self.pool = pitch_check.p2_pool(self.pieces, 1)
        first = pitch_check.p1(pitch_check.scored_rows(self.pieces), gates["minimum_win_share"])
        second = pitch_check.p2(self.pool, gates["maximum_flagged_share"])
        problems = [] if first["holds"] else [f"labels win {first['win_share']} of the segments"]
        if not second["holds"]:
            problems.append(f"{second['flagged_share']} of the songs fit another pitch better")
        self.step(9, problems, wins=first, songs=second)
        for sid in second["flagged_files"]:
            self.reasons[sid] = "another pitch fits the sound better"
        self.left = [sid for sid in self.left if sid not in self.reasons]

    def guitarset(self):
        """K3: the train recordings of players 00 to 03; player 04 is refused by the reader."""
        return pitch_check.load_guitarset(load_audit(pinned(self.spec["pitch_config"])))

    def guitar_control(self):
        """Win share and flagged recordings of GuitarSet train, by the same measurement."""
        gates, (guitar, files, count) = self.spec["pitch_check"], self.guitarset()
        groups = pitch_check.by_file(guitar)
        tasks = [pitch_check.make_task(name, files[name], group) for name, group in groups.items()]
        measured = pooled(pitch_check.measure, tasks, self.workers, "control K3", self.clock)
        for name, vectors, _ in measured:
            for s, (vector, kept) in zip(groups[name], vectors, strict=True):
                s["vector"], s["kept"] = vector, kept
        pitch_check.deduplicate(guitar, pitch_check.hash_files(files))
        first = pitch_check.p1(pitch_check.scored_rows(guitar), gates["minimum_win_share"])
        second = pitch_check.p2(pitch_check.p2_pool(guitar, 1), gates["maximum_flagged_share"])
        valid = first["holds"] and second["holds"]
        return dict(recordings=count, P1=first, P2=second, valid=valid)

    def check_controls(self):
        rules, seed = self.spec["controls"], self.spec["seed"]
        plan = pitch_check.shift_plan(self.pool, rules["K1_songs"], seed)
        self.render_songs(plan, "control K1", shifts=plan)
        errors = [
            f"{s}: {e}" for s, k in plan.items() if (e := record(self.song(s, k)).get("error"))
        ]
        if errors:
            raise Halt(REPAIR, "check 10 (Controls): K1: " + "; ".join(errors[:5]))
        shifted = {sid: [v for v, _ in self.vectors(sid, k)] for sid, k in plan.items()}
        found = dict(
            K1=pitch_check.k1(plan, self.pool, None, shifted, rules["K1_minimum_followed_share"]),
            K2=pitch_check.k2(self.pieces, seed, self.spec["pitch_check"]["minimum_win_share"]),
            K3=self.guitar_control(),
        )
        self.step(
            10,
            [f"{name} is not valid" for name, c in found.items() if not c["valid"]],
            seed=seed,
            **found,
        )

    # Checks 11 to 13

    def level_of(self, ids):
        """Median frame peak in F's own normalization, all frames and chord frames."""
        parts = {sid: dict(zip(("x", "y"), self.training(sid))) for sid in ids}
        parts = inputs.normalized(parts, self.plan["normalization"])
        x = np.concatenate([part["x"] for part in parts.values()])
        chords = np.concatenate([part["y"] for part in parts.values()]) > 0
        peaks = x.max(axis=1)
        medians = dict(
            all_frames=float(np.median(peaks)), chord_frames=float(np.median(peaks[chords]))
        )
        return dict(allowed=self.spec["allowed_level"], median_peak=medians, frame_peaks=levels(x))

    def level_problems(self, found):
        low, high = found["allowed"]
        return [f"{k}: {v:.3f}" for k, v in found["median_peak"].items() if not low <= v <= high]

    def check_level(self):
        found = self.level_of(self.left)
        self.step(11, self.level_problems(found), **found)

    def check_hours(self):
        minimum, frames, ignored = self.spec["minimum_hours"], Counter(), Counter()
        self.data = {}
        for sid in self.left:
            x, y, why = self.training(sid)
            self.data[sid] = dict(x=x, y=y)
            frames.update(
                "N" if v == 0 else QUALITIES[(v - 1) % len(QUALITIES)] for v in y[y >= 0].tolist()
            )
            ignored.update(labels.REASONS[k] for k in why[why >= 0].tolist())
        hours = {q: labels.frame_hours(frames[q]) for q in ("N", *QUALITIES) if frames[q]}
        found = dict(
            labelled=labels.frame_hours(sum(frames.values())),
            maj7=hours.get("maj7", 0.0),
            sus=hours.get("sus2", 0.0) + hours.get("sus4", 0.0),
        )
        self.step(
            12,
            [
                f"{k}: {found[k]:.3f} h, at least {v:g} needed"
                for k, v in minimum.items()
                if found[k] < v
            ],
            minimum_hours=minimum,
            found=found,
            hours=hours,
            ignored_hours={r: labels.frame_hours(ignored[r]) for r in labels.REASONS if ignored[r]},
            songs=len(self.left),
        )

    def table(self):
        """One row per song; the reason says why it is left out."""
        rows = []
        for sid in self.ids:
            facts, used = record(self.song(sid)) if done(self.song(sid)) else {}, sid in self.data
            recipe = {k: "" if v is None else v for k, v in self.recipes[sid].items()}
            y = self.data[sid]["y"] if used else np.zeros(0)
            rows.append(
                dict(
                    recipe,
                    status="used" if used else "excluded",
                    reason=self.reasons.get(sid, ""),
                    labelled_frames=int((y >= 0).sum()) if used else 0,
                    empty_chroma_share=self.empty.get(sid, ""),
                    **{k: facts.get(k, "") for k in ("duration", "peak", "full_scale_share")},
                    audio_sha256=facts.get("sha256", ""),
                )
            )
        return rows

    def check_zip(self):
        cache = self.folder / "cache"
        if cache.exists():  # left by an interruption; its content is computed again
            discard(cache)
        table = self.table()
        write_rows(self.reports / "data-songs.csv", table)
        meta = sealing.write_cache(cache, self.plan, self.data, table, self.trial)
        # Built and checked in the work folder first: nothing unchecked reaches the export folder.
        draft = self.folder / self.output.name
        try:
            sealed, problems = sealing.build(cache, self.plan, self.name, self.trial, draft)
        except ValueError as error:
            sealed, problems = dict(bytes=None), [str(error)]
        self.step(13, problems, REPAIR if problems else None, audio_files=10, bytes=sealed["bytes"])
        if not self.output.exists():
            self.output.parent.mkdir(parents=True, exist_ok=True)
            draft.replace(self.output)
        elif sha256_file(self.output) != sealed["sha256"]:
            raise FileExistsError(f"Refusing to overwrite {self.output}")
        counts = {k: meta[k] for k in ("songs", "windows", "labelled_frames", "labelled_hours")}
        self.write(input=dict(sealed, path=self.output.as_posix(), **counts))


# Pure rules ----------------------------------------------------------------------------------


def pitch_name(number):
    return labels.chord_label(1 + number * len(QUALITIES)).split(":")[0]


def file_identity(path):
    """Size, sha256 and git's own hash of a file (`blob <size>` and a zero byte before it)."""
    raw = Path(path).read_bytes()
    blob = hashlib.sha1(b"blob %d\x00" % len(raw) + raw).hexdigest()
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), git_blob=blob)


def timing_verdict(found, references, rules, limits):
    """(problems, receipt values) of check 8. found: `timing_task` of every song."""
    offsets = [row["as labelled"]["offset"] for row in found]
    known = [value for value in offsets if value is not None]
    if not known:
        return ["no song has an offset"], {}
    median = float(np.median(known))
    low, high = (f(references.values()) for f in (min, max))
    allowed = [low - rules["margin"], high + rules["margin"]]
    near = float(np.mean([meters.within(row["as labelled"], median, limits)[0] for row in found]))
    caught = {
        name: 1 - float(np.mean([all(meters.within(row[name], median, limits)) for row in found]))
        for name in found[0]
        if name != "as labelled"
    }
    problems = []
    if not allowed[0] <= median <= allowed[1]:
        problems.append(f"median offset {median:.3f} s")
    if near < rules["minimum_share"]:
        problems.append(f"{near:.1%} of the songs near the median")
    problems += [
        f"put-in error not caught: {k}" for k, v in caught.items() if v < rules["minimum_caught"]
    ]
    without = sum(row["as labelled"]["drift"] is None for row in found)
    return problems, dict(
        songs=len(found),
        median_offset=median,
        allowed_median=allowed,
        share_within=near,
        errors_caught=caught,
        songs_without_a_drift_value=without,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=CONFIG)
    parser.add_argument("--until", type=int, choices=range(1, 14), default=13)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--repeated-download", action="store_true")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("the downloads are untrusted: run python with -I")
    plan = load(args.plan)
    if not args.trial:
        require_source(plan["data_stage"]["tag"])
    stage = Stage(plan, args.trial, args.until, again=args.repeated_download)
    receipt = stage.run()
    print(json.dumps({k: receipt.get(k) for k in ("status", "reason", "input")}, indent=2))
    print("receipt:", stage.receipt_path)
    if receipt["status"] != "complete" and not receipt["status"].startswith("paused"):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
