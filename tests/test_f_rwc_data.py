"""F-RWC-v1's data stage: the second label reader, every STOP, the ZIP rules and the pins."""

import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import rwc
from acr.experiments.auxaudit.v3_audit import every_second, kept_seconds
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux.protocol import PLAN_AAM, PLAN_RWC, load_plan
from acr.experiments.f_rwc import relabel, run

REAL = Path(load_plan(PLAN_RWC)["rwc"]["chroma"]["folder"])
OLD = Path("runs/exports/f-aam-v1-inputs.zip")
WAVE = b"RIFF....WAVE"
SONGS = {
    "RWC_P001": [(0.0, 0.5, "N"), (0.5, 12.0, "C:maj"), (12.0, 40.0, "Bb:min7/b3")],
    "RWC_P002": [(0.0, 9.3, "F#:7"), (9.3, 21.0, "X"), (21.0, 33.0, "Db:maj7")],
    "RWC_P003": [(0.0, 30.0, "A:min")],
}
SECONDS = {"RWC_P001": 38.0, "RWC_P002": 33.0, "RWC_P003": 30.0}


def chroma(sid):
    rng = np.random.default_rng(int(sid[-3:]))
    x = 4 * rng.random((round(SECONDS[sid] * 44100 / 2048) + 1, 24)).astype(np.float32)
    if sid == "RWC_P001":
        x[100:104] = 0  # four native frames without any energy, inside a chord
    return x


def write_chords(path, segments):
    rows = "".join(f"{a};{b};{name}\n" for a, b, name in segments)
    path.write_text("t_start;t_end;chord\n" + rows, encoding="utf-8", newline="\n")


class SecondReader(unittest.TestCase):
    def test_labels(self):
        cases = {"N": 0, "X": -100, "C:maj": 1, "C:dim7": 14, "B:maj/3": 155, "Cb:maj": 155}
        cases |= {"D##:min": 1 + 14 * 4 + 1, "C:9": -100, "C:min(*b3,*5)": -100, "A:7/b7": 135}
        for label, number in cases.items():
            with self.subTest(label=label):
                self.assertEqual(relabel.number_of(label), number)
                self.assertEqual(relabel.number_of(label), rwc.target(label))
        for label in ("H:maj", "C", "", "C:"):
            with self.assertRaises(ValueError):
                relabel.number_of(label)

    def test_frame_rule(self):
        """A frame takes the label at its start; both ends of a label are on a frame here."""
        step = 4096 / 44100
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "song.csv"
            write_chords(path, [(0.0, 2 * step, "C:maj"), (2 * step, 9.0, "N")])
            x = np.ones((6, 24))
            x[[1, 3]] = 0
            found = relabel.frame_labels(path, 5 * step, x)
        # The empty chord frame is ignored, the empty N frame is not, the end is outside.
        self.assertEqual(found.tolist(), [1, -100, 0, 0, 0, -100])

    def test_shares_no_code_with_the_first_reader(self):
        text = Path(relabel.__file__).read_text(encoding="utf-8")
        self.assertNotIn("from acr", text)
        self.assertNotIn("import acr", text)

    @unittest.skipUnless(REAL.is_dir(), "needs the local RWC-Pop chroma")
    def test_real_songs(self):
        plan = load_plan(PLAN_RWC)["rwc"]
        root = Path(plan["annotations"]["root"])
        seconds = relabel.lengths(root / "metadata.csv")
        first = rwc.read_metadata(root / "metadata.csv")
        self.assertEqual(seconds, {sid: row["duration"] for sid, row in first.items()})
        for sid in ("RWC_P002", "RWC_P100"):
            path = root / "01_annotations_preprocessed/chords/RWC-P" / (sid + ".csv")
            with np.load(REAL / (sid + ".npz")) as data:
                native = data["x"]
            x, y, _ = every_second(native, rwc.segments(rwc.read_chords(path), seconds[sid]))
            self.assertTrue(np.array_equal(relabel.frame_labels(path, seconds[sid], x), y))


class World(unittest.TestCase):
    """Three made-up songs, one of them excluded by the audit, and a made-up old ZIP."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.chords = self.root / "notes/01_annotations_preprocessed/chords/RWC-P"
        for path in (self.chords, self.root / "songs", self.root / "audit"):
            path.mkdir(parents=True)
        lines = [f"{sid};P;{sid[-3:]};{SECONDS[sid]}\n" for sid in SONGS]
        text = "RWCID;CollID;PieceNo;duration\n" + "".join(lines)
        (self.root / "notes/metadata.csv").write_text(text, encoding="utf-8", newline="\n")
        for sid, segments in SONGS.items():
            write_chords(self.chords / (sid + ".csv"), segments)
            np.savez_compressed(self.root / "songs" / (sid + ".npz"), x=chroma(sid))
        self.old_zip()
        self.plan = self.make_plan()

    def old_zip(self):
        self.members = {"probes/aam/0001.wav": WAVE + b"1", "probes/aam/0002.wav": WAVE + b"2"}
        self.members["probes/reference.npz"] = b"reference"
        with zipfile.ZipFile(self.root / "old.zip", "w") as archive:
            for name, raw in self.members.items():
                archive.writestr("old/" + name, raw)
            archive.writestr("old/manifest.json", json.dumps(dict(reference_tools=dict(a=1))))

    def tables(self):
        rows = {part: [] for part in "ACDE"}
        for sid, segments in SONGS.items():
            _, y, _ = every_second(chroma(sid), rwc.segments(segments, SECONDS[sid]))
            seconds = {kind: round(value, 3) for kind, value in kept_seconds(y).items()}
            path = self.root / "songs" / (sid + ".npz")
            rows["A"].append(dict(song=sid))
            rows["C"].append(dict(song=sid, result="ok", chroma_sha256=sha256_file(path)))
            timing = "INCONCLUSIVE" if sid == "RWC_P003" else "OK"
            rows["D"].append(dict(song=sid, result=timing, move=0.0, **seconds))
            rows["E"].append(dict(song=sid, result="ok"))
        return rows

    def audit(self, tables, shared=(), titles=883, outcome="ADMIT"):
        pins = {}
        for part in "ACDEG":
            path = self.root / f"audit/{part}.json"
            receipt = dict(status="complete", outcome=outcome)
            if part == "A":
                receipt.update(compared_billboard_titles=titles, same_title_only=list(shared))
                receipt.update(dropped_same_title_and_artist=[])
            write_json(path, receipt)
            pins[part] = dict(path=str(path), sha256_lf=lf_sha256(path))
            if part in tables:
                table = path.with_suffix(".csv")
                write_rows(table, tables[part])
                pins[part].update(table=str(table), table_sha256_lf=lf_sha256(table))
        return pins

    def make_plan(self):
        plan = copy.deepcopy(load_plan(PLAN_RWC))
        used = ["RWC_P001", "RWC_P002"]
        songs = {}
        for sid in used:
            x, y, _ = every_second(chroma(sid), rwc.segments(SONGS[sid], SECONDS[sid]))
            songs[sid] = dict(x=x, y=y)
        chords = "01_annotations_preprocessed/chords/RWC-P"
        plan["rwc"].update(
            songs=2,
            absent=["RWC_P003"],
            windows=len(inputs.Windows(songs, 108, 0)),
            labelled_frames=sum(int((song["y"] >= 0).sum()) for song in songs.values()),
            allowed_level=[-0.53, 4.96],
            audit=self.audit(self.tables()),
            annotations=dict(
                root=str(self.root / "notes"),
                pins={
                    "metadata.csv": sha256_file(self.root / "notes/metadata.csv"),
                    chords: rwc.folder_digest(self.chords, "*"),
                },
            ),
            chroma=dict(
                folder=str(self.root / "songs"),
                files={sid: sha256_file(self.root / f"songs/{sid}.npz") for sid in used},
            ),
        )
        plan["rwc"]["excerpts"].update(
            archive=dict(
                path=str(self.root / "old.zip"), sha256=sha256_file(self.root / "old.zip")
            ),
            files={k[11:-4]: sha256_bytes(v) for k, v in self.members.items() if "wav" in k},
            reference_sha256=sha256_bytes(self.members["probes/reference.npz"]),
        )
        plan["data_stage"] = dict(
            work=str(self.root / "work"),
            reports=str(self.root / "reports"),
            input=str(self.root / "out/f-rwc-v1-inputs.zip"),
            trial_root=str(self.root / "trial"),
        )
        return plan

    def stage(self, trial=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return run.Stage(self.plan, trial).run()

    def stopped(self, number, text):
        receipt = self.stage()
        self.assertEqual(receipt["status"], "STOP", receipt)
        self.assertIn(f"check {number} ({run.CHECKS[number]})", receipt["reason"])
        self.assertIn(text, receipt["reason"])
        self.assertIn("not a verdict on RWC", receipt["note"])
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
            raw = {n.removeprefix("f-rwc-v1-inputs/"): archive.read(n) for n in archive.namelist()}
        names = {f"cache/{n}" for n in run.CACHE_FILES} | set(self.members)
        self.assertEqual(set(raw), names | {"ATTRIBUTION.txt", "manifest.json"})
        for part in ("RWC Music Database: Popular Music", "CC BY-NC 4.0", "AAM: Artificial Audio"):
            self.assertIn(part, raw["ATTRIBUTION.txt"].decode())
        manifest = json.loads(raw["manifest.json"])
        self.assertIn("NON-COMMERCIAL", manifest["rights"])
        self.assertEqual(manifest["reference_tools"], dict(a=1))

        config = self.root / "plan.json"
        write_json(config, dict(self.plan, inputs=dict.fromkeys(self.plan["inputs"])))
        with mock.patch.object(inputs, "load_plan", read_json):
            path = self.root / "reports/data-stage.json"
            pins = inputs.pin(config, path, output, run.pins_from)
            filled = read_json(config)
        self.assertEqual((pins["songs"], filled["inputs"]), (2, pins))
        windows, metadata = inputs.load(self.root / "work/cache", filled)
        self.assertEqual(metadata, pins["cache_metadata_sha256"])
        x, y = windows["rwc"][0]
        self.assertEqual(int(y[50]), -100)  # the frame without energy, inside C:maj
        self.assertEqual((int(y[0]), int(y[10])), (0, 1))
        self.assertEqual(x.shape, (24, 108))
        with self.assertRaisesRegex(FileExistsError, "is complete"):
            self.stage()

    def test_same_bytes_again(self):
        first = Path(self.stage()["input"]["path"]).read_bytes()
        for name in ("work", "reports", "out"):
            shutil.move(self.root / name, self.root / ("first-" + name))
        self.assertEqual(Path(self.stage()["input"]["path"]).read_bytes(), first)

    def test_trial_can_not_pass_as_the_real_stage(self):
        receipt = self.stage(trial=True)
        self.assertEqual((receipt["status"], receipt["rehearsal"]), ("complete", True))
        output = Path(receipt["input"]["path"])
        self.assertEqual(output.name, "f-rwc-v1-inputs-REHEARSAL-NOT-FOR-TRAINING.zip")
        for name in ("work", "reports", "out"):
            self.assertFalse((self.root / name).exists())
        with self.assertRaisesRegex(ValueError, "never from the trial"):
            run.pins_from(receipt, output, self.plan)
        with self.assertRaises((ValueError, KeyError)):
            run.pins_from(dict(receipt, rehearsal=False), output, self.plan)
        cache = self.root / "trial/work/cache"
        pins = dict.fromkeys(self.plan["inputs"], 1)
        pins["cache_metadata_sha256"] = sha256_file(cache / "metadata.json")
        with self.assertRaisesRegex(ValueError, "rehearsal input"):
            inputs.load(cache, dict(self.plan, inputs=pins))

    # One made-up error per check

    def test_check_1_wrong_hashes(self):
        cases = (
            ("audit/D.json", "another hash than pinned"),
            ("audit/C.csv", "another hash than pinned"),
            ("notes/metadata.csv", "annotations differ from their pin: metadata.csv"),
            ("songs/RWC_P002.npz", "another hash than pinned"),
        )
        for name, text in cases:
            path = self.root / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"\n")
            with self.subTest(name=name):
                self.stopped(1, text)
            path.write_bytes(raw)
        write_chords(self.chords / "RWC_P003.csv", [(0.0, 1.0, "N")])
        self.stopped(1, "annotations differ from their pin: 01_annotations")

    def test_check_1_missing_files_and_verdict(self):
        (self.root / "songs/RWC_P001.npz").rename(self.root / "away.npz")
        self.stopped(1, "missing file")
        (self.root / "away.npz").rename(self.root / "songs/RWC_P001.npz")
        self.plan["rwc"]["audit"] = self.audit(self.tables(), outcome="REJECT")
        self.stopped(1, "did not admit")

    def test_check_2_missing_extra_and_moved_songs(self):
        spec = self.plan["rwc"]
        for part, key, value in (
            ("C", "result", "INCONCLUSIVE"),
            ("D", "result", "SHIFTED"),
            ("D", "move", 0.117445),
            ("E", "result", "REJECT"),
        ):
            with self.subTest(part=part, value=value):
                tables = self.tables()
                tables[part][0][key] = value
                spec["audit"] = self.audit(tables)
                self.stopped(2, "1 usable songs, not the 2 pinned; absent songs: RWC_P001")
        tables = self.tables()
        tables["D"][2]["result"] = "OK"
        spec["audit"] = self.audit(tables)
        self.stopped(2, "3 usable songs")

    def test_check_3_counts_and_hours(self):
        spec = self.plan["rwc"]
        for key in ("windows", "labelled_frames"):
            spec[key] += 1
            self.stopped(3, f"{key}: {spec[key] - 1}, not {spec[key]}")
            spec[key] -= 1
        tables = self.tables()
        tables["D"][1]["maj7"] += 0.002
        spec["audit"] = self.audit(tables)
        self.stopped(3, "RWC_P002 maj7")

    def test_check_4_one_different_frame(self):
        original = relabel.frame_labels

        def other(path, seconds, x):
            y = original(path, seconds, x)
            y[7] += 1
            return y

        with mock.patch.object(relabel, "frame_labels", other):
            receipt = self.stopped(4, "RWC_P001: 1 different frames")
        self.assertEqual(receipt["checks"][-1]["different_frames"], 2)

    def test_check_5_level(self):
        self.plan["rwc"]["allowed_level"] = [-0.53, 1.0]
        self.stopped(5, "all_frames")

    def test_check_6_overlap(self):
        for changes, text in (
            (dict(shared=[["RWC_P001", "0003"]]), "1 shared titles"),
            (dict(titles=882), "882 titles were compared"),
        ):
            self.plan["rwc"]["audit"] = self.audit(self.tables(), **changes)
            self.stopped(6, text)

    def test_check_7_old_zip_and_excerpts(self):
        spec = self.plan["rwc"]["excerpts"]
        right = copy.deepcopy(spec)
        spec["files"]["0001"] = "0" * 64
        self.stopped(7, "in the old ZIP: probes/aam/0001.wav")
        spec.update(right)
        spec["archive"] = dict(spec["archive"], sha256="0" * 64)
        self.stopped(7, "another hash than pinned")

    def test_check_7_rwc_audio_in_the_zip(self):
        original = run.Stage.probes
        for name, raw in (("probes/RWC_P001.wav", WAVE), ("cache/notes.bin", b"fLaC....")):

            def more(stage):
                members, tools = original(stage)
                return dict(members, **{name: raw}), tools

            with self.subTest(name=name), mock.patch.object(run.Stage, "probes", more):
                receipt = self.stopped(7, "audio that is not one of the ten AAM excerpts")
                self.assertEqual(receipt["checks"][-1]["status"], "STOP")


class ZipRules(unittest.TestCase):
    def problems(self, changes):
        allowed = {"probes/aam/1.wav": sha256_bytes(WAVE)}
        members = {"cache/" + name: b"x" for name in run.CACHE_FILES}
        members |= {"manifest.json": b"{}", "ATTRIBUTION.txt": b"x", "probes/reference.npz": b"r"}
        members |= {"probes/aam/1.wav": WAVE}
        members = {k: v for k, v in dict(members, **changes).items() if v is not None}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name, raw in members.items():
                    archive.writestr("x/" + name, raw)
            return run.zip_problems(path, "x", allowed, sha256_bytes(b"r"))

    def test_rules(self):
        self.assertEqual(self.problems({}), [])
        for changes, text in (
            ({"probes/aam/1.wav": WAVE + b"other song"}, "audio that is not"),
            ({"cache/rwc.npz": b"ID3 hidden"}, "audio that is not"),
            ({"RWC_P001.mp3": b"x"}, "audio that is not"),
            ({"cache/more.txt": b"x"}, "unexpected member"),
            ({"ATTRIBUTION.txt": None}, "missing member: ATTRIBUTION.txt"),
            ({"probes/aam/1.wav": None}, "missing member: probes/aam/1.wav"),
            ({"probes/reference.npz": b"other"}, "reference chroma differs"),
        ):
            with self.subTest(changes=changes):
                found = self.problems(changes)
                self.assertEqual(len(found), 1, found)
                self.assertIn(text, found[0])


class OldStudy(unittest.TestCase):
    @unittest.skipUnless(OLD.is_file(), "needs the local AAM input ZIP")
    def test_the_shared_code_still_writes_f_aam_v1s_cache(self):
        """Read F-AAM-v1's packed cache, write it again: the pinned metadata hash must come out."""
        plan = load_plan(PLAN_AAM)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with zipfile.ZipFile(OLD) as archive:
                for name in ("aam.npz", "windows.json", "songs.csv", "metadata.json"):
                    path = folder / "old" / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(archive.read("f-aam-v1-inputs/cache/" + name))
            windows, metadata = inputs.load(folder / "old", plan)
            self.assertEqual(metadata, plan["inputs"]["cache_metadata_sha256"])
            self.assertEqual(len(windows["aam"]), 13542)
            songs, _ = inputs.read_cache(folder / "old")
            meta = read_json(folder / "old/metadata.json")
            origin = {k: meta[k] for k in ("rehearsal", "archive", "labels_sha256")}
            table = (folder / "old/songs.csv").read_bytes()
            with mock.patch.object(inputs, "write_rows", lambda path, _: path.write_bytes(table)):
                inputs.write_cache(folder / "new", plan, songs, None, origin)
            self.assertEqual(sha256_file(folder / "new/metadata.json"), metadata)


if __name__ == "__main__":
    unittest.main()
