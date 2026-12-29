"""F-MIX-v1's data stage: BPSD's second label reader, every STOP, the ZIP rules and the pins."""

import contextlib
import copy
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.experiments.auxaudit import v3_common, v4_data
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux.protocol import PLAN_MIX, PLAN_RWC, load_plan
from acr.experiments.f_mix import relabel, run
from acr.experiments.f_mix.draws import piece_of

PLAN = load_plan(PLAN_MIX)
OLD = Path(load_plan(PLAN_RWC)["data_stage"]["input"])
LOCAL = (
    OLD.is_file()
    and Path(PLAN["bpsd"]["archive"]["path"]).is_file()
    and Path(PLAN["bpsd"]["chroma"]["folder"]).is_dir()
)
# One work with inserted silence and the empty measure, one with an absent version.
read_table = run.base.read_table
SILENT, SHORT = "Beethoven_Op002No3-01", "Beethoven_Op049No2-01"
WAVE = b"RIFF....WAVE"
STEP = 4096 / 44100


WORKS = (SILENT, SHORT)


def first_reader(files):
    """The locked numbers of these recordings, from the audit's reader and F's own windows."""
    spec, seconds, songs, lost = PLAN["bpsd"], {}, {}, 0
    dataset = v4_data.Bpsd(run.v4_common.load())
    receipt = read_json(spec["audit"]["C"]["path"])
    heard = {row["recording"]: row["in_the_audio"] for row in receipt["inserted_silence"]}
    lengths = {
        r["recording"]: float(r["duration"]) for r in read_table(spec["audit"]["C"]["table"])
    }
    for rid in files:
        with np.load(Path(spec["chroma"]["folder"]) / (rid + ".npz")) as data:
            native = data["x"]
        facts = dict(zero_runs=[heard[rid]] if rid in heard else [])
        x, y, _ = run.every_second(native, dataset.segments(rid, 0.0, lengths[rid], facts))
        y, count = run.ignore_type(y, "maj7")
        songs[rid], seconds[rid], lost = dict(x=x, y=y), run.kept_seconds(y), lost + count
    hours = run.each_work_once(seconds)
    return dict(
        windows=len(inputs.Windows(songs, 108, 0)),
        labelled_frames=sum(int((song["y"] >= 0).sum()) for song in songs.values()),
        ignored=dict(type="maj7", frames=lost),
        hours_each_work_once=dict(
            labelled=round(sum(hours.values()), 3), dominant=round(hours["7"], 3)
        ),
    )


class SecondReader(unittest.TestCase):
    def test_labels(self):
        cases = {"C:maj": 1, "C:dim7": 14, "B:maj/3": 155, "Cb:maj": 155, "A:7/b7": 135}
        cases |= {"D##:min": 1 + 14 * 4 + 1, "C:maj7": -100, "Bb:maj7/3": -100, "F#:hdim7": 97}
        cases |= {"G:(1,4,5,b7)": -100, "G:(b3, 5)/b3": -100}
        for label, number in cases.items():
            with self.subTest(label=label):
                self.assertEqual(relabel.number_of(label), number)
        for label in ("H:maj", "C", "", "C:", "N", "C:9", "C:(x)"):
            with self.assertRaises(ValueError):
                relabel.number_of(label)

    def tables(self, folder, **texts):
        path = Path(folder) / "x.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for table, text in texts.items():
                name, recording = table.split("__")
                archive.writestr(f"root/2_Annotations/ann_audio_{name}/{recording}.csv", text)
        tables = relabel.Tables(path)
        self.addCleanup(tables.close)
        return tables

    def test_frame_rule(self):
        """A frame takes the label at its start; the later chord wins where two rows overlap."""
        chords = "start;end;shorthand\n"
        chords += f"{STEP};{3 * STEP + 1e-6};C:maj\n{3 * STEP};{4 * STEP};C:min\n"
        chords += f"{5 * STEP};99;C:maj7\n{100};{101};C:maj\n"
        x = np.ones((8, 24))
        x[2] = 0
        with tempfile.TemporaryDirectory() as folder:
            tables = self.tables(folder, chord__A_X=chords)
            found = tables.frame_labels("A_X", 7 * STEP, x, {})
            tables.close()
        self.assertEqual(found.tolist(), [-100, 1, -100, 2, -100, -100, -100, -100])

    def test_silence_after_a_copy_and_the_empty_measure(self):
        changes = "modification;start;end;insert_point;silence_duration\n"
        changes += "copy;1;3;3;\ncut;4;5;;\nsilence;;;10;0.5\n"
        measures = "time;measure\n5;321\n6;322\n8;323\n"
        name = SILENT + "_X"
        with tempfile.TemporaryDirectory() as folder:
            texts = {"modifications__" + name: changes, "measure__" + name: measures}
            tables = self.tables(folder, **texts)
            # 10 s in the source is 10 + 2 - 1 = 11 s here; the longer of list and audio counts.
            for heard, silence in (
                ((10.9, 11.4), (10.9, 11.5)),
                ((11.1, 11.7), (11.0, 11.7)),
            ):
                spans = tables.unlabelled(name, {name: heard})
                self.assertEqual(spans, [silence, (6.0, 8.0)])
            self.assertEqual(tables.unlabelled(SHORT + "_X", {}), [])
            tables.close()

    def test_shares_no_code_with_the_first_reader(self):
        text = Path(relabel.__file__).read_text(encoding="utf-8")
        self.assertNotIn("from acr", text)
        self.assertNotIn("import acr", text)

    @unittest.skipUnless(LOCAL, "needs the local BPSD files")
    def test_every_real_recording_with_silence(self):
        """The two readers on the five recordings with inserted silence: the same spans."""
        rows = read_json(PLAN["bpsd"]["audit"]["C"]["path"])["inserted_silence"]
        heard = {row["recording"]: row["in_the_audio"] for row in rows}
        dataset = v4_data.Bpsd(run.v4_common.load())
        self.assertEqual(Path(PLAN["bpsd"]["archive"]["path"]), dataset.archive)
        tables = relabel.Tables(dataset.archive)
        self.addCleanup(tables.close)
        self.assertEqual(len(heard), 5)
        for rid, span in heard.items():
            first = dataset.silence_spans(rid, dict(zero_runs=[span]))
            np.testing.assert_allclose(
                tables.unlabelled(rid, heard), first + dataset.missing_measure(rid)
            )


@unittest.skipUnless(LOCAL, "needs the local BPSD files and F-RWC-v1's input ZIP")
class World(unittest.TestCase):
    """Two real works with a small copy of the audit's tables, so that every check can be broken."""

    @classmethod
    def setUpClass(cls):
        spec, cls.rows = PLAN["bpsd"], {}
        for part, pin in spec["audit"].items():
            if "table" in pin:
                rows = read_table(pin["table"])
                ours = [r for r in rows if piece_of(r.get("recording", "")) in WORKS]
                cls.rows[part] = ours or rows
        files = {k: v for k, v in spec["chroma"]["files"].items() if piece_of(k) in WORKS}
        cls.numbers = dict(
            recordings=7,
            works=2,
            absent=[SHORT + "_FJ62"],
            chroma=dict(spec["chroma"], files=files),
        )
        cls.numbers.update(first_reader(files))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.plan = copy.deepcopy(PLAN)
        self.spec = self.plan["bpsd"]
        self.spec.update(copy.deepcopy(self.numbers))
        self.spec["audit"] = self.audit()
        self.plan["data_stage"] = dict(
            work=str(self.root / "work"),
            reports=str(self.root / "reports"),
            input=str(self.root / "out/f-mix-v1-inputs.zip"),
            trial_root=str(self.root / "trial"),
        )
        # Hashing 2 GB in every test would only repeat what the trial and the real stage do.
        pins = self.spec["archive"]
        digests = mock.patch.object(run, "file_digests", lambda _: (pins["md5"], pins["sha256"]))
        digests.start()
        self.addCleanup(digests.stop)

    def audit(self, tables=(), **receipts):
        """Pins of copied receipts; `tables` and `receipts` replace parts of them."""
        folder = self.root / "audit"
        folder.mkdir(exist_ok=True)
        pins = {}
        for part, pin in PLAN["bpsd"]["audit"].items():
            path = folder / f"{part}.json"
            write_json(path, dict(read_json(pin["path"]), **receipts.get(part, {})))
            pins[part] = dict(path=str(path), sha256_lf=lf_sha256(path))
            if part in self.rows:
                table = folder / f"{part}.csv"
                write_rows(table, dict(self.rows, **dict(tables))[part])
                pins[part].update(table=str(table), table_sha256_lf=lf_sha256(table))
        return pins

    def changed(self, part, recording, **values):
        rows = [
            dict(r, **values) if r.get("recording") == recording else r for r in self.rows[part]
        ]
        self.assertNotEqual(rows, self.rows[part])
        return {part: rows}

    def stage(self, trial=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return run.Stage(self.plan, trial).run()

    def stopped(self, number, text):
        receipt = self.stage()
        self.assertEqual(receipt["status"], "STOP", receipt)
        self.assertIn(f"check {number} ({run.Stage.names[number]})", receipt["reason"])
        self.assertIn(text, receipt["reason"])
        self.assertIn("not a verdict on RWC or BPSD", receipt["note"])
        self.assertNotIn("input", receipt)
        self.assertFalse(Path(self.plan["data_stage"]["input"]).exists())
        return receipt


class Stage(World):
    def test_complete_stage_pins_and_training_input(self):
        receipt = self.stage()
        self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
        self.assertEqual([c["status"] for c in receipt["checks"]], ["pass"] * 7)
        output = Path(receipt["input"]["path"])
        with zipfile.ZipFile(output) as archive:
            raw = {n.removeprefix("f-mix-v1-inputs/"): archive.read(n) for n in archive.namelist()}
        with zipfile.ZipFile(OLD) as archive:
            old = {n.removeprefix(OLD.stem + "/"): archive.read(n) for n in archive.namelist()}
        kept = [name for name in old if name.startswith("cache/")]
        self.assertEqual(len(kept), 4)
        for name in kept:  # RWC's arrays and tables, byte for byte
            self.assertEqual(raw[name.replace("cache/", "cache/rwc/")], old[name])
        sounds = [name for name, data in raw.items() if run.base.sounds_like_audio(name, data)]
        self.assertEqual(len(sounds), 10)
        for name in (*sounds, "probes/reference.npz"):
            self.assertEqual(raw[name], old[name])
        self.assertEqual(len(raw), 10 + 1 + 8 + 2)
        text = raw["ATTRIBUTION.txt"].decode()
        for part in ("RWC Music Database: Popular Music", "Christof Weiß", "AAM: Artificial Audio"):
            self.assertIn(part, text)

        config = self.root / "plan.json"
        write_json(config, dict(self.plan, inputs=dict.fromkeys(self.plan["inputs"])))
        with mock.patch.object(inputs, "load_plan", read_json):
            path = self.root / "reports/data-stage.json"
            pins = inputs.pin(config, path, output, run.PINS)
            filled = read_json(config)
        self.assertEqual((pins["songs"], filled["inputs"]), (7, pins))
        found = run.source_inputs(filled, self.root / "work/cache")
        self.assertEqual(list(found), ["rwc", "bpsd"])
        sizes = {}
        for name, (view, folder) in found.items():
            sizes[name] = len(inputs.load(folder, view)[0][name])
        self.assertEqual(sizes, dict(rwc=2297, bpsd=self.spec["windows"]))
        with self.assertRaisesRegex(FileExistsError, "is complete"):
            self.stage()

        # The same bytes once more.
        first = output.read_bytes()
        for name in ("work", "reports", "out"):
            shutil.move(self.root / name, self.root / ("first-" + name))
        self.assertEqual(Path(self.stage()["input"]["path"]).read_bytes(), first)

    def test_trial_can_not_pass_as_the_real_stage(self):
        receipt = self.stage(trial=True)
        self.assertEqual((receipt["status"], receipt["rehearsal"]), ("complete", True))
        output = Path(receipt["input"]["path"])
        self.assertEqual(output.name, "f-mix-v1-inputs-REHEARSAL-NOT-FOR-TRAINING.zip")
        for name in ("work", "reports", "out"):
            self.assertFalse((self.root / name).exists())
        with self.assertRaisesRegex(ValueError, "never from the trial"):
            run.PINS(receipt, output, self.plan)
        with self.assertRaises((ValueError, KeyError)):
            run.PINS(dict(receipt, rehearsal=False), output, self.plan)
        cache = self.root / "trial/work/cache/bpsd"
        pins = dict.fromkeys(self.plan["inputs"], 1)
        pins["cache_metadata_sha256"] = sha256_file(cache / "metadata.json")
        view = run.source_inputs(dict(self.plan, inputs=pins))["bpsd"][0]
        with self.assertRaisesRegex(ValueError, "rehearsal input"):
            inputs.load(cache, view)

    # One made-up error per check

    def test_check_1_audit_and_chroma(self):
        for name in ("D.json", "C.csv"):
            path = self.root / "audit" / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"\n")
            with self.subTest(name=name):
                self.stopped(1, "another hash than pinned")
            path.write_bytes(raw)
        self.spec["audit"] = self.audit(G=dict(outcome="REJECT"))
        self.stopped(1, "did not admit RWC or BPSD")
        self.spec["audit"] = self.audit()
        files = self.spec["chroma"]["files"]
        rid = SHORT + "_AS35"
        right = files[rid]
        files[rid] = "0" * 64
        self.stopped(1, "another hash than pinned")
        files[rid] = right
        self.spec["audit"] = self.audit(self.changed("C", rid, chroma_sha256="0" * 64))
        self.stopped(1, f"{rid}: chroma pin differs from the audit's")

    def test_check_1_missing_chroma_file(self):
        self.spec["chroma"]["folder"] = str(self.root)
        self.stopped(1, "missing file")

    def test_check_1_archives(self):
        with mock.patch.object(run, "file_digests", lambda _: ("0" * 32, "0" * 64)):
            self.stopped(1, "BPSD's ZIP: another md5; BPSD's ZIP: another sha256")
        stopped = mock.Mock(side_effect=v3_common.Stopped("the ZIP directory differs"))
        with mock.patch.object(run.v4_data, "Bpsd", stopped):
            self.stopped(1, "the ZIP directory differs")
        self.spec["audit_config"]["sha256_lf"] = "0" * 64
        self.stopped(1, "another hash than pinned")

    def test_check_1_other_rwc_zip(self):
        old = load_plan(PLAN_RWC)
        old["data_stage"] = dict(old["data_stage"], input=str(self.root / "old.zip"))
        with zipfile.ZipFile(self.root / "old.zip", "w") as archive:
            archive.writestr("old/manifest.json", "{}")
        with mock.patch.object(run, "load_plan", return_value=old):
            self.stopped(1, "another hash than pinned")
            old["inputs"] = dict(old["inputs"], zip_sha256=sha256_file(self.root / "old.zip"))
            self.stopped(1, "manifest differs from its pin")

    def test_check_2_missing_extra_and_moved_recordings(self):
        rid = SILENT + "_AS35"
        for part, values in (
            ("C", dict(result="INCONCLUSIVE")),
            ("D", dict(result="SHIFTED")),
            ("D", dict(move="0.1")),
            ("E", dict(result="REJECT")),
            ("G", dict(result="left out")),
        ):
            with self.subTest(part=part, values=values):
                self.spec["audit"] = self.audit(self.changed(part, rid, **values))
                self.stopped(2, "6 usable recordings")
        self.spec["audit"] = self.audit()
        self.spec["absent"] = []
        self.stopped(2, f"absent recordings: {SHORT}_FJ62")

    def test_check_3_counts_and_hours(self):
        for key in ("windows", "labelled_frames"):
            self.spec[key] += 1
            self.stopped(3, f"{key}: {self.spec[key] - 1}, not {self.spec[key]}")
            self.spec[key] -= 1
        self.spec["ignored"]["frames"] += 1
        self.stopped(3, "frames of maj7, not")
        self.spec["ignored"]["frames"] -= 1
        self.spec["hours_each_work_once"]["dominant"] += 0.001
        self.stopped(3, "dominant: ")
        self.spec["hours_each_work_once"]["dominant"] -= 0.001
        rid = SILENT + "_AS35"
        row = next(r for r in self.rows["D"] if r["recording"] == rid)
        self.spec["audit"] = self.audit(self.changed("D", rid, **{"7": float(row["7"]) + 0.002}))
        self.stopped(3, rid + " 7")

    def test_check_3_rwc_changed(self):
        original = run.Stage.rwc_members

        def other(stage):
            original(stage)
            stage.old["cache/metadata.json"] += b" "

        with mock.patch.object(run.Stage, "rwc_members", other):
            self.stopped(3, "ValueError")

    def test_check_4_one_different_frame(self):
        original = relabel.Tables.frame_labels

        def other(*arguments):
            y = original(*arguments)
            y[7] += 1
            return y

        with mock.patch.object(relabel.Tables, "frame_labels", other):
            receipt = self.stopped(4, f"{SILENT}_AS35: 1 different frames")
        self.assertEqual(receipt["checks"][-1]["different_frames"], 7)

    def test_check_5_each_version_counts(self):
        self.spec["allowed_level"] = [-0.53, 1.0]
        self.stopped(5, "all, all_frames")
        medians = self.stage()["checks"][-1]["median_peak"]
        self.assertEqual(list(medians), ["all", "AS35", "FG58", "FJ62", "WK64"])
        values = {name: row["all_frames"] for name, row in medians.items()}
        worst = max(values, key=values.get)
        self.assertNotEqual(worst, "all")
        self.spec["allowed_level"] = [-0.53, (values["all"] + values[worst]) / 2]
        self.stopped(5, worst + ", all_frames")

    def test_check_6_overlap(self):
        title = "same_title_as_a_billboard_training_song"
        self.spec["audit"] = self.audit(A={title: [["x", "0003"]]})
        self.stopped(6, "0 shared titles")
        self.spec["audit"] = self.audit()
        right = v3_common.billboard_split(run.v4_common.load()["v3"])
        for text, rows in (
            ("882 titles were compared", right[1:]),
            ("1 shared titles", [dict(right[0], title=SHORT.replace("_", " ")), *right[1:]]),
            ("name Beethoven or a sonata", [dict(right[0], title="My Sonata"), *right[1:]]),
        ):
            with mock.patch.object(run.v3_common, "billboard_split", return_value=rows):
                self.stopped(6, text)

    def test_check_7_audio_or_other_rwc_bytes_in_the_zip(self):
        original = run.seal
        cases = (
            ("probes/RWC_P001.wav", WAVE, "audio that is not one of the ten AAM excerpts"),
            ("cache/bpsd/x.bin", b"fLaC....", "audio that is not one of the ten AAM excerpts"),
            ("cache/bpsd/Beethoven.csv", b"x", "unexpected member"),
            ("cache/rwc/songs.csv", b"x", "RWC's file differs from F-RWC-v1's: songs.csv"),
        )
        for name, raw, text in cases:

            def more(head, members, output, date):
                return original(head, dict(members, **{name: raw}), output, date)

            with self.subTest(name=name), mock.patch.object(run, "seal", more):
                receipt = self.stopped(7, text)
                self.assertEqual(receipt["checks"][-1]["status"], "STOP")


class ZipRules(unittest.TestCase):
    def problems(self, changes):
        members = {"cache/" + name: b"x" for name in run.CACHE_FILES}
        members |= {"manifest.json": b"{}", "ATTRIBUTION.txt": b"x", "probes/reference.npz": b"r"}
        members |= {"probes/aam/1.wav": WAVE}
        members = {k: v for k, v in dict(members, **changes).items() if v is not None}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name, raw in members.items():
                    archive.writestr("x/" + name, raw)
            allowed = {"probes/aam/1.wav": sha256_bytes(WAVE)}
            return run.zip_problems(path, "x", allowed, sha256_bytes(b"r"), run.CACHE_FILES)

    def test_both_caches_are_required(self):
        self.assertEqual(self.problems({}), [])
        for changes, text in (
            ({"cache/rwc.npz": b"x"}, "unexpected member"),
            ({"cache/bpsd/bpsd.npz": None}, "missing member: cache/bpsd/bpsd.npz"),
            ({"cache/rwc/songs.csv": None}, "missing member: cache/rwc/songs.csv"),
            ({"cache/bpsd/a.flac": b"x"}, "audio that is not"),
        ):
            with self.subTest(changes=changes):
                found = self.problems(changes)
                self.assertEqual(len(found), 1, found)
                self.assertIn(text, found[0])

    def test_each_work_counts_once(self):
        seconds = {"A_x": {"7": 3600.0}, "A_y": {"7": 7200.0}, "B_x": {"7": 1800.0}}
        self.assertEqual(run.each_work_once(seconds), {"7": 2.0})

    def test_only_one_type_loses_its_label(self):
        y = np.array([-100, 0, 1, 11, 25, 12])
        y, lost = run.ignore_type(y, "maj7")
        self.assertEqual((y.tolist(), lost), ([-100, 0, 1, -100, -100, 12], 2))


if __name__ == "__main__":
    unittest.main()
