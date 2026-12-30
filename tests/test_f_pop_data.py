"""F-POP-v1 data stage: all 13 checks on synthetic songs, each outcome, resuming and the ZIP.

FluidSynth, the NNLS plugin and the CQT are replaced by small stand-ins; reading, labelling, the
note check, the recipes, the MIDI writer, both sound meters and packaging are the real ones.
"""

from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf

from test_f_pop_labels import PPQ, chord, midi

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit.labels import TONES
from acr.data.clip_cache import validate
from acr.experiments.auxaudit import pitch_check
from acr.experiments.f_aam import inputs
from acr.experiments.f_pop import labels, render, run, sealing, song, tasks
from acr.experiments.f_pop.protocol import load

RATE = 22050
IDS = [f"{i:03d}" for i in range(1, 13)]
TYPES = ("maj", "min", "7", "maj7", "sus4", "sus2", "min7", "dim")
MARKS = dict(zip(TYPES, ("M", "m", "D7", "M7", "sus4", "sus2", "m7", "o")))
NAMES = "C C# D D# E F F# G G# A A# B".split()
REAL = pitch_check.measure


def quiet():
    return redirect_stdout(io.StringIO())


# (ppq, microseconds per quarter) of files whose beat of 0.6 s is an eighth or a dotted quarter.
OTHER_BEATS = {3: (960, 1_200_000), 4: (320, 400_000)}


def pop_song(index, move=0, wrong_marker=False):
    """30 chords of two beats; the last one is followed by a rest. `move`: labels off by semitones."""
    rng = np.random.default_rng(index)
    chords, piano, markers = [], [], []
    for step in range(30):
        root, quality = int(rng.integers(12)), TYPES[(step + index) % len(TYPES)]
        start, end = step * 2 * PPQ, (step + 1) * 2 * PPQ
        shape = TONES[quality]
        named = (root + move) % 12
        chords += chord(start, end, [48 + named + t for t in shape])
        piano += [(start, end, 36 + root, 90), *((start, end, 60 + root + t, 80) for t in shape)]
        markers.append((start, f"{NAMES[named]}:{'M' if wrong_marker else MARKS[quality]}"))
    end = 60 * PPQ
    melody = [(0, PPQ, 84, 20), (end + PPQ, end + 2 * PPQ, 84, 20)]
    ppq, own = OTHER_BEATS.get(index, (PPQ, 600_000))  # a beat has 480 ticks in all of them
    return midi(melody, [], piano, chords, markers, ppq=ppq, own=own)


def tones(notes, seconds):
    """[(start_s, end_s, MIDI pitch, velocity)] as sines, stereo."""
    samples = np.zeros(round(seconds * RATE))
    for start, end, pitch, velocity in notes:
        lo, hi = round(start * RATE), round(end * RATE)
        time = np.arange(hi - lo) / RATE
        samples[lo:hi] += velocity / 900 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time)
    return np.stack([samples, samples], axis=1).astype(np.float32)


def synth(raw, soundfont, tools, settings, folder):
    """Stands in for FluidSynth: every key but the drums as a sine."""
    chunks, position, ppq = [], 14, int.from_bytes(raw[12:14], "big")
    while position < len(raw):
        size = int.from_bytes(raw[position + 4 : position + 8], "big")
        chunks.append(song._track(raw[position + 8 : position + 8 + size]))
        position += 8 + size
    beat = int.from_bytes(chunks[0].metas[0][2], "big") / 1e6 / ppq
    keys = [
        (a * beat, b * beat, p, v)
        for part in chunks[1:]
        if part.events and part.events[0][1] & 15 != 9
        for a, b, p, v in part.notes()
    ]
    return tones(keys, max(k[1] for k in keys) + 1)


def classes(blocks):
    """[blocks, 12] energy per pitch class from C."""
    size = blocks.shape[1]
    power = np.abs(np.fft.rfft(blocks * np.hanning(size), axis=1)) ** 2
    bins = np.round(12 * np.log2(np.fft.rfftfreq(size, 1 / RATE)[1:] / 440) + 9).astype(int) % 12
    return np.stack([power[:, 1:][:, bins == pc].sum(axis=1) for pc in range(12)], axis=1)


def spectrum(waves, tools, stride=2):
    """Stands in for the NNLS plugin: 24 values per 2048/44100 s, from A, zeros in silence."""
    result = []
    for name, samples, rate in waves:
        step, size = round(2048 / 44100 * rate), 4096
        samples = np.concatenate([samples, np.zeros(size)])
        x = classes(np.lib.stride_tricks.sliding_window_view(samples, size)[:-1:step])
        x = np.where(x.sum(axis=1, keepdims=True) > 1e-3, np.log1p(x), 0)
        x = np.roll(x, -9, axis=1)
        result.append((name, np.concatenate([x, x], axis=1).astype(np.float32)[::stride]))
    return result


def quick(task):
    """`pitch_check.measure` without its CQT."""
    samples, _ = sf.read(task["source"], always_2d=True)
    measured = []
    for start, end in task["spans"]:
        vector = classes(samples[None, round(start * RATE) : round(end * RATE), 0])[0]
        measured.append((np.roll(vector / vector.sum(), task["shift"]), 5))
    return task["id"], measured, 0.01


class DataStage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.songs = {sid: pop_song(i) for i, sid in enumerate(IDS)}
        self.plan = self.small_plan()
        self.archive()
        guitar, files = self.guitar()
        self.listed = {(0, p): "x" for p in range(128)} | {(128, 0): "Kit"}
        for target, name, value in (
            (render, "synthesize", synth),
            (render, "presets", lambda path: self.listed),
            (tasks, "extract_waves", spectrum),
            (run, "check_tools", lambda *_: None),
            (run.Stage, "guitarset", lambda stage: (copy.deepcopy(guitar), files, 1)),
            (pitch_check, "measure", quick),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def guitar(self):
        """K3's stand-in: one recording with eight chords."""
        keys, segments = [], []
        for i in range(8):
            root, quality = i * 5 % 12, ("maj", "min")[i % 2]
            keys += [(i, i + 1, 48 + root + t, 80) for t in TONES[quality]]
            name = f"{NAMES[root]}:{quality}"
            segments.append(
                pitch_check.segment(f"00_a#{i}", "00_a", "recording", name, name, i, i + 1)
            )
        path = self.root / "00_a.wav"
        sf.write(path, tones(keys, 9), RATE)
        return segments, {"00_a": str(path)}

    def small_plan(self):
        plan = copy.deepcopy(load())
        spec = plan["pop909"]
        spec["inventory"]["songs"] = len(IDS)
        # Twelve songs of half a minute: the sizes shrink, the shares stay as locked.
        spec["note_check"].update(minimum_hours=0.005, maximum_songs_at_another_pitch=1)
        spec["note_check"]["errors"].update(moved_songs=8, minimum_named=7)
        spec["pilot"]["songs"] = 2
        spec["bad_files"]["maximum_songs"] = 1
        spec["pitch_check"]["maximum_flagged_share"] = 0.1
        spec["controls"]["K1_songs"] = 3
        spec["allowed_level"] = [-0.6, 20]
        spec["minimum_hours"] = dict(labelled=0.05, maj7=0.005, sus=0.01)
        spec["timing"]["margin"] = 0.12
        for groups in spec["rendering"]["instruments"].values():
            for name, part in groups.items():
                part["programs"] = part["programs"][: 3 if name == "voice_like" else 2]
        spec["rendering"]["instruments"]["MELODY"]["lead"]["programs"] = [73, 80, 81]
        spec["rendering"]["settings"]["options"]["synth.sample-rate"] = RATE
        spec["earlier_input"] = self.earlier(spec["earlier_input"])
        for name in ("fluidsynth", "fluidr3", "generaluser-gs"):
            path = self.root / name
            path.write_bytes(name.encode())
            spec["files"][name] = dict(run.file_identity(path), path=str(path))
        binary = self.root / "bin"
        binary.mkdir()
        (binary / "tool").write_bytes(b"tool")
        pin = dict(folder=str(binary), files={"tool": sha256_file(binary / "tool")})
        spec["unpacked"] = dict(fluidsynth=pin, fluidr3=dict(pin))
        spec["tools"] = dict(fluidsynth="f.exe", soundfonts=dict(one="1.sf2", two="2.sf2"))
        write_json(self.root / "tools.json", dict(plugin_sha256="p"))
        plan["tools"]["root"] = str(self.root)
        plan["data_stage"].update(
            work=str(self.root / "work"),
            reports=str(self.root / "reports"),
            input=str(self.root / "out/f-pop-v1-inputs.zip"),
            trial_root=str(self.root / "trial"),
        )
        return plan

    def earlier(self, pins):
        """A small F-MIX-v1 ZIP: RWC, BPSD, the excerpts, their chroma and the manifest."""
        path = self.root / "f-mix-v1-inputs.zip"
        excerpts = {f"{i:04d}": b"RIFF\0\0\0\0WAVE" + bytes([i]) for i in range(10)}
        files = {f"probes/aam/{sid}.wav": raw for sid, raw in excerpts.items()}
        files["probes/reference.npz"] = b"reference"
        for source in ("rwc", "bpsd"):
            for name in (*sealing.CACHE_NAMES, source + ".npz"):
                files[f"cache/{source}/{name}"] = (source + name).encode()
        files["manifest.json"] = json.dumps(dict(reference_tools=dict(step=2048))).encode()
        with zipfile.ZipFile(path, "w") as stream:
            for name, raw in files.items():
                stream.writestr("f-mix-v1-inputs/" + name, raw)
        return dict(
            pins,
            path=str(path),
            sha256=sha256_file(path),
            excerpts={sid: hashlib.sha256(raw).hexdigest() for sid, raw in excerpts.items()},
            reference_sha256=hashlib.sha256(b"reference").hexdigest(),
        )

    def archive(self, extra=()):
        path = self.root / "songs.zip"
        with zipfile.ZipFile(path, "w") as stream:
            stream.writestr("POP909_processed/metadata.csv", "piece_id\n")
            for sid, raw in self.songs.items():
                stream.writestr(f"POP909_processed/{sid}.mid", raw)
            for name in extra:
                stream.writestr(name, b"x")
        self.plan["pop909"]["files"]["pop909-cl"] = dict(run.file_identity(path), path=str(path))

    def stage(self, **options):
        with quiet():
            return run.Stage(self.plan, workers=1, **options).run()

    def ended(self, receipt, number, text, status="END"):
        self.assertEqual(receipt["status"], status, receipt.get("reason"))
        self.assertIn(f"check {number} ({run.CHECKS[number]})", receipt["reason"])
        self.assertIn(text, receipt["reason"])
        self.assertEqual(receipt.get("verdict"), run.ENDED if status == "END" else None)
        self.assertFalse(Path(self.plan["data_stage"]["input"]).exists())

    # The whole stage

    def test_complete_run(self):
        with mock.patch.object(pitch_check, "measure", REAL):
            receipt = self.stage()
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        self.assertEqual([c["status"] for c in receipt["checks"]], ["pass"] * 13)
        by = {c["check"]: c for c in receipt["checks"]}
        self.assertEqual(by[2]["beat_is_no_quarter"], ["004", "005"])
        self.assertEqual(by[3]["marked_groups"], 360)
        self.assertEqual(by[4]["types_left_out"], [])
        self.assertTrue(all(e["caught"] for e in by[4]["errors_put_in"].values()))
        self.assertEqual(by[10]["K1"]["followed_share"], 1.0)
        with zipfile.ZipFile(receipt["input"]["path"]) as archive:
            names = {n.removeprefix("f-pop-v1-inputs/") for n in archive.namelist()}
            rwc = archive.read("f-pop-v1-inputs/cache/rwc/rwc.npz")
            text = archive.read("f-pop-v1-inputs/ATTRIBUTION.txt").decode()
        self.assertEqual(rwc, b"rwcrwc.npz")
        self.assertIn("POP909-CL", text)
        caches = {
            f"cache/{s}/{n}" for s in ("rwc", "pop909") for n in (*sealing.CACHE_NAMES, s + ".npz")
        }
        probes = {f"probes/aam/{i:04d}.wav" for i in range(10)} | {"probes/reference.npz"}
        self.assertEqual(names, caches | probes | {"ATTRIBUTION.txt", "manifest.json"})
        # No sound is left anywhere in the work folder.
        kept = {p.suffix for p in (self.root / "work").rglob("*") if p.is_file()}
        self.assertLessEqual(kept, {".json", ".npz", ".csv"})
        # Training reads the same labels that the rules give at the song's own tempo.
        cache = self.root / "work/cache"
        self.assertFalse(validate(cache)["rehearsal"])
        songs, _ = inputs.read_cache(cache, "pop909")
        found = song.read(self.songs["005"])
        bpm = render.tempos(IDS, dict(self.plan["pop909"]["rendering"], seed=20330100))["005"]
        expected = labels.frames(
            len(songs["005"]["y"]), labels.segments(found), found.ppq, found.pace(bpm)
        )
        np.testing.assert_array_equal(songs["005"]["y"], expected)
        with self.assertRaisesRegex(FileExistsError, "has ended"):
            self.stage()

    def test_interrupted_run_ends_with_the_same_bytes(self):
        whole = self.stage()["input"]["sha256"]
        self.plan["data_stage"].update(
            {k: str(self.root / "again" / k) for k in ("work", "reports")}
        )
        self.plan["data_stage"]["input"] = str(self.root / "again/f-pop-v1-inputs.zip")
        real, calls = tasks.song_task, []

        def breaks(task):
            calls.append(task)
            if len(calls) == 6:
                raise KeyboardInterrupt
            real(task)

        with mock.patch.object(run, "song_task", breaks), self.assertRaises(KeyboardInterrupt):
            self.stage()
        paused = self.stage(until=8)
        self.assertEqual(paused["status"], "paused after check 8")
        self.assertEqual(self.stage()["input"]["sha256"], whole)

    def test_other_recipe_does_not_continue_the_work(self):
        self.stage(until=5)
        self.plan["pop909"]["rendering"]["settings"]["gain_correction_db"] = 1.0
        with self.assertRaisesRegex(ValueError, "another recipe or code"):
            self.stage()

    def test_trial_is_marked_and_stays_out_of_the_real_folders(self):
        receipt = self.stage(trial=True, until=5)
        self.assertEqual(receipt["status"], "paused after check 5")
        self.assertIs(receipt["rehearsal"], True)
        self.assertIsNone(receipt["code_tag"])
        self.assertFalse((self.root / "work").exists() or (self.root / "reports").exists())
        receipt = self.stage(trial=True)
        self.assertTrue(receipt["input"]["path"].endswith(inputs.MARK + ".zip"))
        self.assertTrue(validate(self.root / "trial/work/cache")["rehearsal"])
        self.assertFalse((self.root / "out").exists())

    def test_checks_1_to_5_render_no_song(self):
        with mock.patch.object(run, "song_task", side_effect=AssertionError):
            self.stage(until=5)
        self.assertEqual(list((self.root / "work/songs").iterdir()), [])

    # Checks 1 to 5

    def test_check_1_downloads_once_more_then_ends(self):
        (self.root / "fluidr3").write_bytes(b"other")
        receipt = self.stage()
        self.assertEqual(receipt["status"], "DOWNLOAD ONCE MORE")
        self.assertNotIn("verdict", receipt)
        self.ended(self.stage(again=True), 1, "fluidr3: another sha256")

    def test_check_1_unpacked_file_changed(self):
        (self.root / "bin/tool").write_bytes(b"evil")
        self.ended(self.stage(), 1, "unpacked file differs from its pin: tool")

    def test_check_2(self):
        for name, change, text in (
            ("count", lambda: self.songs.pop("012"), "11 MIDI files"),
            ("tempo", lambda: self.songs.update({"012": midi(tempos=2)}), "012: 2 tempo events"),
            (
                "broken",
                lambda: self.songs.update({"012": b"MThd"}),
                "012: Not a Standard MIDI File",
            ),
        ):
            with self.subTest(name):
                change()
                self.archive()
                self.plan["data_stage"]["reports"] = str(self.root / name)
                self.ended(self.stage(), 2, text)

    def test_check_2_unknown_member(self):
        self.archive(extra=["POP909_processed/readme.exe"])
        self.ended(self.stage(), 2, "other members")

    def test_check_3_asks_for_a_repair(self):
        self.songs["003"] = pop_song(2, wrong_marker=True)
        self.archive()
        self.ended(self.stage(), 3, "c: our notes equal", run.REPAIR)
        with mock.patch.object(tasks.relabel, "frame_labels", lambda raw, n, bpm: np.zeros(n)):
            self.ended(self.stage(), 3, "frames differ in 12 songs", run.REPAIR)
        with mock.patch.dict(labels.TONES, maj=(0, 4, 8)):
            self.ended(self.stage(), 3, "a: ", run.REPAIR)

    def test_check_4_excludes_a_moved_song_and_ends_above_the_limit(self):
        self.songs["003"] = pop_song(2, move=3)
        self.archive()
        receipt = self.stage(until=4)
        self.assertEqual(receipt["checks"][3]["songs_at_another_pitch"], ["003"])
        self.assertEqual(receipt["checks"][3]["songs_left"], 11)
        self.songs["004"] = pop_song(3, move=5)
        self.archive()
        self.ended(self.stage(), 4, "2 songs fit better at another pitch")

    def test_check_4_types(self):
        real = labels.holds
        # A failing type becomes X; a failing `min` ends the trial.
        with mock.patch.object(labels, "holds", lambda v, q: q != "dim" and real(v, q)):
            receipt = self.stage(until=4)
        check = receipt["checks"][3]
        self.assertEqual((check["status"], check["types_left_out"]), ("pass", ["dim"]))
        self.assertNotIn("dim", check["hours"])
        self.assertGreater(check["ignored_hours"][labels.DROPPED], 0)
        with mock.patch.object(labels, "holds", lambda v, q: q != "min" and real(v, q)):
            self.ended(self.stage(), 4, "min: holds in 0.0%")

    def test_check_4_must_see_put_in_errors(self):
        with mock.patch.object(labels, "holds", lambda v, q: True):
            receipt = self.stage()
        self.ended(receipt, 4, "put-in error not caught: all roots one semitone up")
        for name in ("sus2 and sus4 exchanged", "7 and maj7 exchanged"):
            self.assertIn(name, receipt["reason"])

    def test_check_5_drops_presets(self):
        def off(raw, *others):
            if bytes([0xC0, 52]) in raw or bytes([0xC0, 0, 0, 0x90, 60]) in raw:
                raise ValueError("no sound")
            return synth(raw, *others)

        with mock.patch.object(render, "synthesize", off):
            receipt = self.stage(until=5)
        self.ended(receipt, 5, "PIANO, piano: 1 presets left")
        self.assertEqual(receipt["checks"][4]["left_the_list"], ["MELODY 52", "PIANO 0"])
        self.assertNotIn(52, receipt["checks"][4]["instruments"]["MELODY"]["voice_like"])

    def test_check_5_wrong_pitch_missing_preset_and_kit(self):
        del self.listed[128, 0], self.listed[0, 81]
        receipt = self.stage(until=5)
        self.ended(receipt, 5, "no drum kit in one")
        self.assertEqual(receipt["checks"][4]["left_the_list"], ["MELODY 81"])
        self.assertIn("not in the SoundFont", (self.root / "reports/presets.csv").read_text())

    # Checks 6 to 13

    def test_check_6(self):
        noise = iter(range(10**6))

        def restless(*args):
            return synth(*args) * (1 + (next(noise) % 7) / 5) + 0.001 * (next(noise) % 5)

        self.stage(until=5)
        with mock.patch.object(render, "synthesize", restless):
            self.ended(self.stage(until=6), 6, "two renders differ")

    def test_check_6_time_and_level(self):
        self.plan["pop909"]["allowed_level"] = [30, 40]
        receipt = self.stage(until=6)
        self.assertEqual(receipt["status"], "ONE GAIN CORRECTION")
        self.assertNotIn("verdict", receipt)
        # The one correction is a new recipe; when it does not help, the trial ends.
        self.plan["pop909"]["rendering"]["settings"]["gain_correction_db"] = 2.0
        self.plan["data_stage"]["work"] = str(self.root / "corrected")
        self.ended(self.stage(until=6), 6, "all_frames")
        self.plan["pop909"]["pilot"]["maximum_hours"] = 0
        self.plan["data_stage"].update(work=str(self.root / "slow"), reports=str(self.root / "r3"))
        self.ended(self.stage(until=6), 6, "h predicted")

    def test_check_7(self):
        real = tasks.mixes.facts
        bad = {"n": 1}

        def facts(raw, samples, rate):
            found = real(raw, samples, rate)
            bad["n"] += 1
            return dict(found, full_scale_share=0.02) if bad["n"] in bad["songs"] else found

        self.stage(until=6)
        with mock.patch.object(tasks.mixes, "facts", facts):
            bad["songs"] = {3}
            receipt = self.stage(until=7)
        self.assertEqual(len(receipt["checks"][6]["excluded"]), 1)
        self.assertIn("full scale", str(receipt["checks"][6]["excluded"]))
        self.plan["data_stage"].update(work=str(self.root / "w2"), reports=str(self.root / "r2"))
        with mock.patch.object(tasks.mixes, "facts", facts):
            bad.update(n=0, songs={5, 6})
            self.ended(self.stage(), 7, "2 bad songs, at most 1 allowed")

    def test_check_7_render_error_and_empty_chroma(self):
        self.stage(until=6)
        real = tasks.extract_waves

        def silent(waves, tools, stride):
            ((name, x),) = real(waves, tools, stride)
            return [(name, x * (np.arange(len(x)) > len(x) // 10)[:, None])]

        with mock.patch.object(tasks, "extract_waves", silent):
            self.ended(self.stage(), 7, "10 bad songs")

    def test_check_8_keeps_its_numbers(self):
        check = self.stage(until=8)["checks"][7]
        self.assertEqual((check["check"], check["status"]), (8, "pass"))
        self.assertEqual(check["songs"], len(IDS))
        low, high = check["allowed_median"]
        self.assertTrue(low <= check["median_offset"] <= high)
        self.assertEqual(check["share_within"], 1.0)
        self.assertTrue(check["errors_caught"])
        self.assertEqual(check["songs_without_a_drift_value"], 0)

    def test_check_8_ends_the_trial(self):
        self.plan["pop909"]["timing"]["margin"] = -1.0  # no median can pass
        receipt = self.stage()
        self.ended(receipt, 8, "median offset")
        check = receipt["checks"][-1]
        self.assertEqual((check["check"], check["status"]), (8, "END"))
        self.assertEqual(check["songs"], len(IDS))

    def test_check_9(self):
        self.stage(until=8)
        real = run.Stage.vectors

        def moved(names):
            def vectors(stage, sid, shift=0):
                found = real(stage, sid, shift)
                return [(np.roll(v, 4), k) for v, k in found] if sid in names else found

            return mock.patch.object(run.Stage, "vectors", vectors)

        with moved(["003"]):
            receipt = self.stage(until=9)
        self.assertEqual(receipt["checks"][8]["songs"]["flagged_files"], ["003"])
        with moved(IDS[:2]):
            self.ended(self.stage(until=9), 9, "fit another pitch better")

    def test_check_10(self):
        self.stage(until=9)
        with mock.patch.object(pitch_check, "k2", return_value=dict(valid=False)):
            self.ended(self.stage(), 10, "K2 is not valid")

    def test_check_11_and_12(self):
        self.stage(until=10)
        low = dict(allowed=[0, 1], median_peak=dict(all_frames=2.0, chord_frames=0.5))
        with mock.patch.object(run.Stage, "level_of", lambda stage, ids: low):
            self.stage(until=6)
        receipt = read_json(self.root / "reports/data-stage.json")
        self.assertEqual(receipt["status"], "ONE GAIN CORRECTION")
        real = run.Stage.level_of
        full = lambda stage, ids: low if len(ids) > 2 else real(stage, ids)  # noqa: E731
        with mock.patch.object(run.Stage, "level_of", full):
            self.ended(self.stage(), 11, "all_frames: 2.000")

    def test_check_12(self):
        self.plan["pop909"]["minimum_hours"]["sus"] = 1.0
        self.ended(self.stage(), 12, "sus: 0.0")

    def test_check_13_asks_for_a_repair(self):
        self.stage(until=12)
        real = sealing.write_cache

        def extra(folder, *args):
            meta = real(folder, *args)
            (Path(folder) / "song.wav").write_bytes(b"RIFF\0\0\0\0WAVE")
            return meta

        with mock.patch.object(sealing, "write_cache", extra):
            self.ended(self.stage(), 13, "audio that is not one of the ten", run.REPAIR)
        earlier = Path(self.plan["pop909"]["earlier_input"]["path"])
        raw = earlier.read_bytes()
        earlier.write_bytes(raw + b"x")
        self.ended(self.stage(), 13, "differs from its pin", run.REPAIR)
        earlier.write_bytes(raw)
        self.assertEqual(self.stage()["status"], "complete")


class Rules(unittest.TestCase):
    def test_zip_names_changed_rwc_files_and_midi(self):
        kept = {f"cache/rwc/{n}": b"a" for n in (*sealing.CACHE_NAMES, "rwc.npz")}
        pins = dict(excerpts={}, reference_sha256=hashlib.sha256(b"r").hexdigest())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.zip"
            with zipfile.ZipFile(path, "w") as stream:
                for name in kept:
                    stream.writestr("n/" + name, b"b" if name.endswith("npz") else b"a")
                for name in (*sealing.CACHE_NAMES, "pop909.npz"):
                    stream.writestr("n/cache/pop909/" + name, b"MThd" if "npz" in name else b"a")
                for name, raw in (
                    ("manifest.json", b"m"),
                    ("ATTRIBUTION.txt", b"t"),
                    ("probes/reference.npz", b"r"),
                ):
                    stream.writestr("n/" + name, raw)
            found = sealing.problems(path, "n", pins, kept)
        self.assertEqual(len(found), 2, found)
        self.assertIn("RWC's file differs from F-MIX-v1's: cache/rwc/rwc.npz", found)
        self.assertIn("audio that is not one of the ten", found[0])  # MIDI counts as audio

    def test_timing_verdict(self):
        references = dict(a=-0.10, b=-0.05)
        rules = dict(margin=0.05, within=0.1, minimum_share=0.8, minimum_caught=0.9)
        limits = dict(offset=0.1, drift=0.15)
        row = lambda offset, drift=0.0: dict(offset=offset, drift=drift)  # noqa: E731

        def songs(offset, late=0.15, jump=0.5, far=0):
            good = {
                "as labelled": row(offset),
                "shift 0.2 s": row(late),
                "jump 0.5 s": row(offset, jump),
            }
            return [good] * (10 - far) + [dict(good, **{"as labelled": row(9.0)})] * far

        self.assertEqual(run.timing_verdict(songs(-0.1), references, rules, limits)[0], [])
        self.assertEqual(run.timing_verdict(songs(-0.1, far=2), references, rules, limits)[0], [])
        for found, text in (
            (songs(-0.16), "median offset"),
            (songs(0.01, late=0.3), "median offset"),
            (songs(-0.1, far=3), "70.0% of the songs"),
            (songs(-0.1, late=-0.05), "shift 0.2 s"),
            (songs(-0.1, jump=0.1), "jump 0.5 s"),
        ):
            problems, _ = run.timing_verdict(found, references, rules, limits)
            self.assertEqual(len(problems), 1, problems)
            self.assertIn(text, problems[0])
        self.assertTrue(
            run.timing_verdict([{"as labelled": row(None)}], references, rules, limits)[0]
        )

    def test_file_identity_is_gits_own_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a"
            path.write_bytes(b"hello\n")
            found = run.file_identity(path)
        self.assertEqual(found["git_blob"], "ce013625030ba8dba906f756967f9e9ca394464a")
        self.assertEqual(found["bytes"], 6)


class Command(unittest.TestCase):
    def test_needs_isolated_python(self):
        with mock.patch("sys.argv", ["run", "--trial"]), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                run.main()

    def test_nothing_downloads(self):
        for path in Path(run.__file__).parent.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for word in ("urllib", "requests", "http://", "https://", "kagglehub"):
                self.assertNotIn(word, text, path.name)


if __name__ == "__main__":
    unittest.main()
