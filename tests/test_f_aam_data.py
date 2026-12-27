"""F-AAM-v1 data stage: every STOP, resuming, the rehearsal mark and the pins.

Synthetic songs only. The NNLS extraction, which needs its Linux tools, is replaced by a small
spectrum in the same shape; ZIP reading, decoding, the v1.2.1 pitch check and packaging are real.
"""

from contextlib import redirect_stdout
import copy
import hashlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import FRAME_SECONDS, validate
from acr.experiments.auxaudit import pitch_check
from acr.experiments.f_aam import inputs, labels, mixes
from acr.experiments.f_aam import run as data
from acr.experiments.f_aux import run
from acr.experiments.f_aux.protocol import PLAN_AAM, load_plan

RATE = 22050
SONGS = ("0001", "0002", "0003", "0400")  # v1.2.1's own reader refuses names that start with 04
GUITAR = {"00_a": "0001", "01_b": "0002"}  # stand-ins for K3's GuitarSet recordings
ROOTS = dict(zip(SONGS, (0, 5, 3, 8)))
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SECONDS = 1.5  # one chord
REAL = pitch_check.measure


def quiet():
    return redirect_stdout(io.StringIO())


def song(sid):
    """I, V, vi, IV in the song's key, then half a chord of silence labelled N."""
    root = ROOTS[sid]
    chords = [(root, "maj"), (root + 7, "maj"), (root + 9, "min"), (root + 5, "maj")]
    segments = [
        [f"{NAMES[pc % 12]}{q}", f"{NAMES[pc % 12]}:{q}", i * SECONDS, (i + 1) * SECONDS]
        for i, (pc, q) in enumerate(chords)
    ]
    end = len(chords) * SECONDS
    segments.append(["N", "N", end, end + SECONDS / 2])
    spans = [[s[2], s[3], labels.encode(s[1])] for s in segments]
    return dict(segments=segments, chords=spans[:-1], spans=spans, end=segments[-1][3])


def tones(sid, shift=0, seconds=None):
    """The song as sines, two octaves, with a silent end."""
    described = song(sid)
    samples = np.zeros(round((seconds or described["end"] + 0.5) * RATE), dtype=np.float32)
    for _, harte, start, end in described["segments"][:-1]:
        name, quality = harte.split(":")
        third = 4 if quality == "maj" else 3
        lo, hi = round(start * RATE), min(round(end * RATE), len(samples))
        time = np.arange(max(hi - lo, 0)) / RATE
        for step in (0, third, 7, 12):
            frequency = 440 * 2 ** ((NAMES.index(name) + step + shift - 9) / 12)
            samples[lo:hi] += 0.2 * np.sin(2 * np.pi * frequency * time).astype(np.float32)
    return samples


def wave(samples, kind="WAV", rate=RATE):
    stream = io.BytesIO()
    sf.write(stream, samples, rate, format=kind, subtype="PCM_16")
    return stream.getvalue()


def spectrum(waves, tools):
    """Stands in for the NNLS plugin: 24 pitch-class energies per frame, zeros in silence."""
    result = []
    for name, samples, rate in waves:
        size = round(FRAME_SECONDS * rate)
        blocks = samples[: len(samples) // size * size].reshape(-1, size)
        power = np.abs(np.fft.rfft(blocks * np.hanning(size), axis=1)) ** 2
        frequency = np.fft.rfftfreq(size, 1 / rate)[1:]
        bins = np.round(12 * np.log2(frequency / 440) + 9).astype(int) % 12
        x = np.stack([power[:, 1:][:, bins == pc].sum(axis=1) for pc in range(12)], axis=1)
        x = np.log1p(np.where(power.sum(axis=1, keepdims=True) > 1e-3, x, 0))
        result.append((name, np.concatenate([x, x], axis=1).astype(np.float32)))
    return result


def quick(task):
    """`pitch_check.measure` without its CQT: the vector of the label itself, moved by K1."""
    group, shift = song(GUITAR.get(task["id"], task["id"]))["chords"], task["shift"]
    measured = []
    for _, _, label in group:
        vector = np.full(12, 0.01)
        root, quality = (label - 1) // 14, (label - 1) % 14
        vector[[(root + s + shift) % 12 for s in (0, 3 if quality else 4, 7)]] = 1
        measured.append((vector / vector.sum(), 5))
    return task["id"], measured, 0.01


class DataStage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audio = {sid: wave(tones(sid), "FLAC") for sid in SONGS}
        small = self.root / "small"
        small.mkdir()
        (small / "0001_mix.mp3").write_bytes(wave(tones("0001") * 0.5))
        (small / "0400_mix.mp3").write_bytes(self.audio["0400"])
        write_json(self.root / "tools.json", dict(plugin_sha256="p", host="h", plugin="q"))
        self.plan = self.small_plan(small)
        guitar = []
        for name, sid in GUITAR.items():
            path = self.root / f"{name}.wav"
            path.write_bytes(wave(tones(sid)))
            guitar += [
                pitch_check.segment(f"{name}#{i}", name, "recording", s[0], s[1], s[2], s[3])
                for i, s in enumerate(song(sid)["segments"][:-1])
            ]
        files = {name: str(self.root / f"{name}.wav") for name in GUITAR}
        rng = np.random.default_rng(0)
        train = {c: dict(a=dict(x=rng.normal(0, 8, (200, 24)))) for c in chroma.CORPORA}
        for target, name, value in (
            (data, "extract_waves", spectrum),
            (data, "check_tools", lambda *_: None),
            (data, "load_songs", lambda plan: (dict(train=train), None)),
            (data.labels, "read_songs", lambda spec, ids: {sid: song(sid) for sid in ids}),
            (data.Stage, "guitarset", lambda stage: (copy.deepcopy(guitar), files, 2)),
            (inputs, "probe_chroma", lambda raw, tools: spectrum([("p", *read(raw))], None)[0][1]),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def small_plan(self, small):
        plan = copy.deepcopy(load_plan(PLAN_AAM))
        plan["inputs"] = dict.fromkeys(plan["inputs"])  # empty, also after the real pins are filled
        spec = plan["aam"]
        spec["songs"] = dict(ids=list(SONGS))
        spec["same_songs"].update(ids=["0001", "0400"], small_pack=str(small))
        spec["labels"]["sha256"] = None
        spec["bad_files"]["maximum_songs"] = 1
        spec["controls"]["K1_songs"] = 2
        spec["minimum_labelled_hours"] = 3 * 6.0 / 3600
        spec["excerpts"].update(count=2, seconds=2)
        spec["compute"].update(smoke_songs=2)
        plan["parity"]["probes"]["aam"] = 2
        plan["tools"]["root"] = str(self.root)
        plan["data_stage"].update(
            work=str(self.root / "work"),
            reports=str(self.root / "reports"),
            input=str(self.root / f"out/{plan['inputs_name']}.zip"),
        )
        return plan

    def archive(self, audio=None, names="{}_mix.flac", name="mixes.zip"):
        """A ZIP of the songs; its size and md5 become the lock."""
        path = self.root / name
        with zipfile.ZipFile(path, "w") as stream:
            for sid, raw in (audio or self.audio).items():
                stream.writestr(zipfile.ZipInfo(names.format(sid)), raw)
        raw = path.read_bytes()
        self.plan["aam"]["archive"].update(bytes=len(raw), md5=hashlib.md5(raw).hexdigest())
        return path

    def stage(self, archive=None, again=False, rehearsal=False, measure=quick, plan=None):
        stage = data.Stage(plan or self.plan, archive or self.archive(), rehearsal, 1, again)
        with mock.patch.object(pitch_check, "measure", measure), quiet():
            return stage.run()

    def stopped(self, receipt, number, text):
        self.assertEqual((receipt["status"], receipt["verdict"]), ("STOP", data.STOPPED))
        self.assertEqual(receipt["verdict"], "AAM not usable as tested")
        self.assertEqual([s["step"] for s in receipt["steps"]], list(range(1, number + 1)))
        states = [s["status"] for s in receipt["steps"]]
        self.assertEqual(states, ["pass"] * (number - 1) + ["STOP"])
        self.assertIn(f"step {number} ({data.STEPS[number]})", receipt["reason"])
        self.assertIn(text, receipt["reason"])
        self.assertFalse(Path(self.plan["data_stage"]["input"]).exists())
        with self.assertRaisesRegex(FileExistsError, "has ended"):
            self.stage()

    # The whole stage

    def test_complete_run_and_its_pins(self):
        audio = dict(self.audio, **{"0002": wave(tones("0002"))})  # one WAV among FLAC files
        receipt = self.stage(self.archive(audio, "top/audio-mixes/{}_mix.wav"), measure=REAL)
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        self.assertEqual([s["status"] for s in receipt["steps"]], ["pass"] * 8)
        self.assertEqual(receipt["steps"][4]["P1"]["win_share"], 1.0)
        controls = receipt["steps"][5]
        self.assertEqual(controls["K1"]["followed_share"], 1.0)
        self.assertFalse(controls["K2"]["p1_on_wrong_labels"]["holds"])
        output = Path(receipt["input"]["path"])
        with zipfile.ZipFile(output) as archive:
            names = {n.removeprefix("f-aam-v1-inputs/") for n in archive.namelist()}
        cache = {f"cache/{n}" for n in ("aam.npz", "windows.json", "songs.csv", "metadata.json")}
        probes = {f"probes/aam/{sid}.wav" for sid in receipt["excerpts"]} | {"probes/reference.npz"}
        self.assertEqual(names, cache | probes | {"ATTRIBUTION.txt", "manifest.json"})

        config = self.root / "plan.json"
        write_json(config, self.plan)
        with mock.patch.object(inputs, "load_plan", read_json):
            path = self.root / "reports/data-stage.json"
            pins = inputs.pin(config, path, output)
            self.assertEqual(inputs.pin(config, path, output), pins)  # nothing left to fill
            filled = read_json(config)
            self.assertEqual(filled, dict(self.plan, inputs=pins))
            self.assertEqual((pins["songs"], pins["windows"]), (4, 4))
            write_json(config, dict(filled, inputs=dict(pins, songs=5)))
            with self.assertRaisesRegex(ValueError, "already holds other pins"):
                inputs.pin(config, path, output)

        # What the notebook receives is what training loads.
        cache = self.root / "work/cache"
        windows, metadata = inputs.load(cache, filled)
        self.assertEqual(metadata, pins["cache_metadata_sha256"])
        x, y = windows["aam"][3]
        truth = labels.frames(int((y != -100).sum()), song("0400")["spans"])
        self.assertEqual(y[: len(truth)].tolist(), truth.tolist())
        self.assertEqual(int((y == 0).sum()), int((truth == 0).sum()))  # silent N stays N
        for name, change, error in (
            ("windows", 5, "pinned counts: windows"),
            ("labelled_frames", 1, "pinned counts: labelled_frames"),
            ("windows_sha256", "x", "windows differ from their pin"),
            ("cache_metadata_sha256", "x", "metadata differs from its pin"),
        ):
            with self.subTest(pin=name), self.assertRaisesRegex(ValueError, error):
                inputs.load(cache, dict(filled, inputs=dict(pins, **{name: change})))
        other = copy.deepcopy(filled)
        other["aam"]["minimum_labelled_hours"] = 0
        with self.assertRaisesRegex(ValueError, "another recipe"):
            inputs.load(cache, other)

    def test_interrupted_run_ends_with_the_same_bytes(self):
        whole = self.stage()
        first = Path(whole["input"]["path"]).read_bytes()
        table = (self.root / "reports/data-songs.csv").read_bytes()
        for name in ("work", "reports", "out"):
            shutil.move(self.root / name, self.root / f"first-{name}")
        archive, calls, original = self.root / "mixes.zip", [], pitch_check.measure

        def breaks(task):
            calls.append(task["id"])
            if len(calls) == 4:
                raise KeyboardInterrupt
            return quick(task)

        with mock.patch.object(pitch_check, "measure", breaks), quiet():
            with self.assertRaises(KeyboardInterrupt):
                data.Stage(self.plan, archive, False, 1).run()
            self.assertEqual(read_json(self.root / "reports/data-stage.json")["status"], "running")
            with mock.patch.object(inputs, "package", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    data.Stage(self.plan, archive, False, 1).run()
            again = data.Stage(self.plan, archive, False, 1).run()
        self.assertIs(pitch_check.measure, original)
        self.assertEqual(len(calls), len(set(calls)) + 1 + 2)  # K1 reuses 2 names, 1 was repeated
        self.assertEqual(Path(again["input"]["path"]).read_bytes(), first)
        self.assertEqual((self.root / "reports/data-songs.csv").read_bytes(), table)
        self.assertEqual(again["steps"], whole["steps"])
        with self.assertRaisesRegex(FileExistsError, "has ended"):
            self.stage(archive)

    def test_work_of_another_archive_is_refused(self):
        with mock.patch.object(data.Stage, "smoke", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.stage()
        other = self.archive(dict(self.audio, **{"0002": self.audio["0001"]}))
        with self.assertRaisesRegex(ValueError, "belongs to another archive"):
            self.stage(other)

    # One made-up bad case per step

    def test_step_1_short_file_and_wrong_md5(self):
        archive = self.archive()
        raw = archive.read_bytes()
        for changed in (raw[:-7], raw[:100] + b"x" + raw[101:]):
            archive.write_bytes(changed)
            receipt = self.stage(archive)
            self.assertEqual((receipt["status"], receipt["steps"]), ("DOWNLOAD ONCE MORE", []))
            self.assertNotIn("verdict", receipt)
        self.stopped(self.stage(archive, again=True), 1, "after one repeated download")

    def test_step_2_missing_extra_and_double_songs(self):
        cases = (
            ({k: v for k, v in self.audio.items() if k != "0002"}, "1 songs missing: 0002"),
            (dict(self.audio, **{"1001": b"x"}), "1 songs not annotated: 1001"),
            (dict(self.audio, **{"copy/0003": b"x"}), "1 songs double: 0003"),
        )
        for audio, text in cases:
            with self.subTest(text=text):
                self.stopped(self.stage(self.archive(audio)), 2, text)
                shutil.rmtree(self.root / "reports")

    def test_unknown_names_stop_without_a_verdict_on_aam(self):
        for name in ("0002_drums.wav", "../0002.wav", "song two.mp3", "0002.ogg"):
            with self.subTest(name=name):
                archive = self.archive(dict(self.audio, x=b"x"))
                with zipfile.ZipFile(archive, "w") as stream:
                    stream.writestr(name, b"x")
                raw = archive.read_bytes()
                self.plan["aam"]["archive"].update(bytes=len(raw), md5=hashlib.md5(raw).hexdigest())
                receipt = self.stage(archive)
                self.assertEqual(receipt["status"], "UNKNOWN LAYOUT")
                self.assertNotIn("verdict", receipt)

    def test_step_3_swapped_late_and_broken_audited_song(self):
        cases = dict(
            swapped=self.audio["0003"],
            shifted=wave(tones("0001", shift=1)),
            longer=wave(np.r_[tones("0001"), np.zeros(round(0.12 * RATE), dtype=np.float32)]),
            broken=self.audio["0001"][:30],
        )
        for name, raw in cases.items():
            with self.subTest(case=name):
                archive = self.archive(dict(self.audio, **{"0001": raw}))
                self.stopped(self.stage(archive), 3, "not the audited songs: 0001")
                for folder in ("reports", "work"):
                    shutil.rmtree(self.root / folder)

    def test_step_4_excludes_bad_files_and_stops_above_the_limit(self):
        silent = wave(np.zeros(8 * RATE, dtype=np.float32))
        clipped = wave(np.clip(tones("0003") * 9, -1, 1))
        receipt = self.stage(self.archive(dict(self.audio, **{"0002": silent})))
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        reasons = receipt["steps"][3]["excluded"]
        self.assertEqual(list(reasons), ["0002"])
        self.assertIn("peak 0.0000", reasons["0002"])
        self.assertIn("100.0% of labelled frames with empty chroma", reasons["0002"])
        self.assertEqual(receipt["input"]["songs"], 3)
        self.assertNotIn("0002", receipt["excerpts"])
        for folder in ("reports", "work", "out"):
            shutil.rmtree(self.root / folder)
        archive = self.archive(dict(self.audio, **{"0002": silent, "0003": clipped}))
        receipt = self.stage(archive)
        self.stopped(receipt, 4, "2 bad files, at most 1 allowed")
        self.assertIn("samples at full scale", receipt["steps"][3]["excluded"]["0003"])
        self.assertEqual(receipt["steps"][3]["songs_above_0_1_percent_full_scale"], ["0003"])

    def test_damaged_member_of_the_locked_archive_is_a_bad_file(self):
        archive = self.archive()
        raw = bytearray(archive.read_bytes())
        raw[raw.index(self.audio["0003"]) + 5000] ^= 255
        archive.write_bytes(raw)
        lock = dict(bytes=len(raw), md5=hashlib.md5(raw).hexdigest())
        self.plan["aam"]["archive"].update(lock)
        receipt = self.stage(archive)
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        excluded = receipt["steps"][3]["excluded"]
        self.assertEqual(list(excluded), ["0003"])
        self.assertIn("does not read from the ZIP", excluded["0003"])

    def test_non_finite_and_short_audio(self):
        """0003 is one of the smoke's songs, so the smoke meets the bad file first."""
        self.plan["aam"]["bad_files"]["maximum_songs"] = 2
        self.plan["aam"]["minimum_labelled_hours"] = 6.0 / 3600
        samples = tones("0003")
        samples[5000] = np.nan
        stream = io.BytesIO()
        sf.write(stream, samples, RATE, format="WAV", subtype="FLOAT")
        short = wave(tones("0002", seconds=song("0002")["end"] - 0.15))
        receipt = self.stage(
            self.archive(dict(self.audio, **{"0003": stream.getvalue(), "0002": short}))
        )
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        expected = {"0002": "audio ends 0.15 s before the last label", "0003": "non-finite samples"}
        self.assertEqual(receipt["steps"][3]["excluded"], expected)

    def test_step_5_flagged_songs_and_a_low_win_share(self):
        def moved(names):
            def measure(task):
                shift = 2 if task["id"] in names else 0
                name, measured, seconds = quick(dict(task, shift=task["shift"] + shift))
                return name, measured, seconds

            return measure

        self.plan["aam"]["pitch_check"].update(minimum_win_share=0.7, maximum_flagged_share=0.25)
        receipt = self.stage(measure=moved({"0003"}))
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        self.assertEqual(receipt["steps"][4]["P2"]["flagged_files"], ["0003"])
        self.assertEqual(receipt["input"]["songs"], 3)  # exactly at the limit: excluded, no STOP
        for share, flagged in ((0.8, 1.0), (0.0, 0.24)):
            for folder in ("reports", "work", "out"):
                shutil.rmtree(self.root / folder, ignore_errors=True)
            self.plan["aam"]["pitch_check"].update(
                minimum_win_share=share, maximum_flagged_share=flagged
            )
            receipt = self.stage(measure=moved({"0003"}))
            self.stopped(receipt, 5, "win share 0.75, flagged share 0.25")

    def test_step_6_failed_controls(self):
        def still(task):  # K1 songs do not follow their shift
            return quick(dict(task, shift=0))

        def poor_guitar(task):
            return quick(dict(task, shift=3) if "_" in task["id"] else task)

        self.stopped(self.stage(measure=still), 6, "control not valid: K1")
        for folder in ("reports", "work"):
            shutil.rmtree(self.root / folder)
        with mock.patch.object(pitch_check, "k2", return_value=dict(valid=False)):
            receipt = self.stage(measure=poor_guitar)
        self.stopped(receipt, 6, "control not valid: K2, K3")

    def test_step_7_too_few_hours(self):
        self.plan["aam"]["minimum_labelled_hours"] = 5 * 6.75 / 3600
        self.stopped(self.stage(), 7, "labelled hours, at least")

    def test_step_8_level_outside(self):
        archive = self.archive({sid: wave(tones(sid) * 0.1) for sid in SONGS})
        low = dict(self.plan["normalization"], mean=1e9)
        self.plan["normalization"] = low
        self.stopped(self.stage(archive), 8, "louder or quieter than the songs")

    def test_too_slow_stops_and_reports_without_a_verdict(self):
        self.plan["aam"]["compute"]["cap_seconds"] = 1e-3
        with mock.patch.object(data.Clock, "check"):
            receipt = self.stage()
        self.assertEqual(receipt["status"], "TOO SLOW")
        self.assertIn("predicted", receipt["reason"])
        self.assertNotIn("verdict", receipt)
        self.assertEqual(len(receipt["steps"]), 2)
        receipt = self.stage()  # the limit also counts the seconds of earlier sessions
        self.assertEqual(receipt["status"], "TOO SLOW")

    # Rehearsal

    def test_rehearsal_can_not_pass_as_the_real_run(self):
        real = load_plan(PLAN_AAM)
        small = self.root / "small"
        for sid in ("0002", "0003"):
            (small / f"{sid}_mix.mp3").write_bytes(self.audio[sid])
        plan = copy.deepcopy(self.plan)
        plan["data_stage"]["rehearsal_root"] = str(self.root / "rehearsal")
        plan["aam"]["minimum_labelled_hours"] = 1.0
        changed = data.rehearsal_plan(plan)
        for key in set(plan["aam"]) - {"songs", "archive", "labels", "bad_files", "controls"}:
            if key != "minimum_labelled_hours":
                self.assertEqual(changed["aam"][key], plan["aam"][key], key)
        self.assertEqual(changed["aam"]["minimum_labelled_hours"], 4 / 1000)
        archive = data.rehearsal_archive(changed, self.root / "rehearsal/mixes.zip")
        with zipfile.ZipFile(archive) as stream:
            suffixes = {name[:4]: name[4:] for name in stream.namelist()}
            self.assertEqual(stream.read("0002_mix.mp3"), self.audio["0002"])
        expected = dict.fromkeys(SONGS, "_mix.mp3") | {"0001": "_mix.flac", "0400": "_mix.flac"}
        self.assertEqual(suffixes, expected)
        receipt = self.stage(archive, rehearsal=True, plan=changed)
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        self.assertIs(receipt["rehearsal"], True)
        output = Path(receipt["input"]["path"])
        self.assertEqual(output.name, "f-aam-v1-inputs-REHEARSAL-NOT-FOR-TRAINING.zip")
        self.assertFalse((self.root / "out").exists())

        # Not as pins, even with a doctored receipt, and not as training input.
        with self.assertRaisesRegex(ValueError, "never from the rehearsal"):
            inputs.pins_from(receipt, output, changed)
        doctored = dict(receipt, rehearsal=False, aam_sha256=inputs.section_sha256(real["aam"]))
        with self.assertRaisesRegex(ValueError, "not about the locked archive"):
            inputs.pins_from(doctored, output, real)
        doctored["archive"] = real["aam"]["archive"]
        with self.assertRaises((ValueError, KeyError)):
            inputs.pins_from(doctored, output, real)
        cache = self.root / "rehearsal/work/cache"
        meta = validate(cache)
        self.assertIs(meta["rehearsal"], True)
        pins = dict.fromkeys(real["inputs"], 1)
        pins["cache_metadata_sha256"] = sha256_file(cache / "metadata.json")
        with self.assertRaisesRegex(ValueError, "rehearsal input"):
            inputs.load(cache, dict(changed, inputs=pins))
        # Nor through the real command: its archive has another size and md5.
        receipt = self.stage(archive, plan=dict(self.plan, aam=real["aam"]))
        self.assertEqual(receipt["status"], "DOWNLOAD ONCE MORE")

    def test_null_pins_refuse_to_train(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            plan = load_plan(PLAN_AAM)
            write_json(path, dict(plan, inputs=dict.fromkeys(plan["inputs"])))
            with mock.patch.object(run, "load_songs") as opened:
                with self.assertRaisesRegex(ValueError, "not filled these pins: zip_sha256"):
                    run.prepare(path, folder, False)
                opened.assert_not_called()


class Command(unittest.TestCase):
    def test_real_run_needs_isolated_python_and_the_tag(self):
        with mock.patch("sys.argv", ["data"]), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):  # this test process does not run with -I
                data.main()
        with self.assertRaisesRegex(ValueError, "does not exist here"):
            data.require_source("exp/no-such-tag")

    def test_no_code_downloads_anything(self):
        for module in (data, inputs, labels, mixes):
            text = Path(module.__file__).read_text(encoding="utf-8")
            for word in ("urllib", "requests", "urlretrieve", "http", "curl", "wget"):
                self.assertNotIn(word, text)


def read(raw):
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


if __name__ == "__main__":
    unittest.main()
