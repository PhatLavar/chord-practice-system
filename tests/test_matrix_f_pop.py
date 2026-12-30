"""F-POP-v1 smoke matrix on synthetic data: all three arms, scorer with replay, marks, restart.

Fast in the same way as `test_matrix_f_rwc.py`, whose cases for the shared code are not repeated.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_matrix_f_aam import light

from acr.common.io import read_json, write_json
from acr.experiments.f_aux import export, run
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.protocol import ARMS_POP, PLAN_POP, load_plan
from acr.experiments.f_pop import rare, score

WORKERS = 2
PLAN = load_plan(PLAN_POP)
SEEDS = PLAN["seeds"]
MARK = PLAN["rights"]["file"]
NAMES = ["P-S", "P-R", "S-R"]


def train(seed, arm, root, **options):
    return run.run(PLAN_POP, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_POP}


class Matrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.work = Path(cls.folder.name) / "work"
        cls.root, cls.records = cls.work / "smoke", {}
        # The runner sums the seconds of every run under its root, so parallel seeds need their own.
        tasks = [(seed, cls.work / f"parts/{seed}") for seed in SEEDS]
        with (
            single_threaded(),
            ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool,
        ):
            for part in pool.map(train_seed, tasks):
                cls.records.update(part)
        cls.root.mkdir()
        for seed, part in tasks:
            (part / str(seed)).rename(cls.root / str(seed))
        cls.result = score.evaluate_matrix(cls.root, smoke=True, workers=1)

    def test_arms_differ_only_in_their_first_phase(self):
        for seed in SEEDS:
            runs = {arm: self.records[seed, arm] for arm in ARMS_POP}
            self.assertEqual(len({r["initial_state_sha256"] for r in runs.values()}), 1)
            for key in ("songs", "extra"):
                self.assertEqual(len({str(r["streams"][key]) for r in runs.values()}), 1)
            self.assertIsNone(runs["R"]["streams"]["first"])
            self.assertEqual(set(runs["S"]["streams"]["first"]), {"songs", "rwc", "replay"})
            self.assertEqual(set(runs["P"]["streams"]["first"]), {"pop909"})
            ends = set()
            for arm in ARMS_POP:
                self.assertEqual("pretrained_state_sha256" in runs[arm], arm != "R")
                summary = read_json(self.root / f"{seed}/{arm}/summary.json")
                ends.add(summary["last_state_sha256"])
                main = {c: row["windows"] for c, row in summary["exposure"]["extra"].items()}
                self.assertEqual(main, dict(rwc=16, guitarset=4, swd=4, billboard=8))
                first = summary["exposure"].get("first") or {}
                found = {n: sum(r["windows"] for r in part.values()) for n, part in first.items()}
                expected = dict(S=dict(songs=16, rwc=4, replay=4), P=dict(pop909=24))
                self.assertEqual(found, expected.get(arm, {}))
            self.assertEqual(len(ends), 3)

    def test_scorer(self):
        result = self.result
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        self.assertEqual(result["next_model"]["protocol"], "f-mix-v1")
        self.assertIn("POP909-CL", result["rights"])
        self.assertNotIn("POP909-CL", result["next_model"]["rights"])
        report, decision = result["report_only"], result["decision"]
        self.assertEqual(set(decision["checks"]), {f"Q{i}" for i in range(1, 7)})
        self.assertEqual(len(decision["limits"]), 10)
        self.assertEqual(list(decision["sevenths_at_equal_count"]), NAMES)
        for name in NAMES:
            for row in report["equal_count"]["last"][name]["per_seed"].values():
                # Two toy songs hold 312 frames each, so one frame is about 0.16 points.
                self.assertLess(abs(row["seventh_time"] - row["target_seventh_time"]), 0.2)
        types = report["rare_types"]
        self.assertEqual(set(types["wording"]), set(rare.TYPES))
        for name in rare.TYPES:
            self.assertEqual(set(types["numbers"][name]), set(ARMS_POP))
        self.assertEqual(set(report["first_phase_training_loss"]), self.named("S", "P"))
        self.assertEqual(report["earlier_study"]["verdict"], "SONGS + RWC")
        parallel = score.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(result, parallel)

    def named(self, *arms):
        return {f"{seed}/{arm}" for seed in SEEDS for arm in arms}

    def test_non_commercial_marks(self):
        for seed in SEEDS:
            for arm in ARMS_POP:
                text = (self.root / f"{seed}/{arm}/{MARK}").read_text("utf-8")
                self.assertIn("CC BY-NC 4.0", text)
                self.assertEqual("POP909-CL" in text, arm == "P")
                self.assertIn(MARK, self.records[seed, arm]["artifact_sha256"])

    def test_invalid_matrices(self):
        real = score.evaluate_matrix(self.root)
        self.assertEqual(real["verdict"], "INVALID")
        text = "\n".join(real["reasons"])
        for reason in ("another config or mode", "other settings", "checks/parity.json is missing"):
            self.assertIn(reason, text)
        self.assertIn("POP909 input differs from its", text)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "smoke"
            shutil.copytree(self.root, root)
            path = root / f"{SEEDS[1]}/P/run.json"
            record = read_json(path)
            record["streams"]["extra"]["rwc"] = "0" * 64
            write_json(path, record)
            found = score.evaluate_matrix(root, smoke=True, workers=1)
            self.assertEqual(found["verdict"], "INVALID")
            self.assertIn("rwc draws differ", "\n".join(found["reasons"]))
            shutil.rmtree(path.parent)
            found = score.evaluate_matrix(root, smoke=True, workers=1)
            self.assertEqual(found["verdict"], "INVALID")
            self.assertNotIn("decision", found)

    def test_export_marks_the_archive_and_restart_is_by_seed(self):
        seed = SEEDS[0]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            shutil.copytree(self.root / str(seed), folder / f"one/full/{seed}")
            stopped = folder / f"one/full/{seed}/P"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            archive = folder / "in/f-pop-v1-results.zip"
            export.export(folder / "one", archive, PLAN_POP)
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
                text = stream.read(f"f-pop-v1-results/{MARK}").decode()
            self.assertEqual(text.strip(), PLAN["rights"]["text"])
            self.assertFalse([n for n in names if n.endswith((".wav", "rwc.npz", "pop909.npz"))])
            restored = export.restore(archive.parent, folder / "two", PLAN_POP)
            self.assertEqual(set(restored), {f"{seed}/R", f"{seed}/S"})
            root = folder / "two/full"
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "P", root, restart_cause="session ended")
            for arm in ARMS_POP:
                train(seed, arm, root, restart_cause="session ended")
            again = read_json(root / f"{seed}/P/summary.json")
            self.assertEqual(again, read_json(self.root / f"{seed}/P/summary.json"))


if __name__ == "__main__":
    unittest.main()
