"""F-RWC-v1 smoke matrix on synthetic data: all three arms, scorer with replay, marks, restart.

Fast in the same way as `test_matrix_f_aam.py`, whose cases for the shared code are not repeated.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_matrix_f_aam import light

from acr.common.io import read_json, write_json
from acr.experiments.f_aux import export, run
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.protocol import ARMS_RWC, PLAN_RWC, load_plan
from acr.experiments.f_rwc import equal_count, score

WORKERS = 2
PLAN = load_plan(PLAN_RWC)
SEEDS = PLAN["seeds"]
MARK = PLAN["rights"]["file"]


def train(seed, arm, root, **options):
    return run.run(PLAN_RWC, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_RWC}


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

    def test_arms_differ_only_in_their_extra_windows(self):
        for seed in SEEDS:
            runs = [self.records[seed, arm] for arm in ARMS_RWC]
            self.assertEqual(len({r["initial_state_sha256"] for r in runs}), 1)
            self.assertEqual(len({r["streams"]["songs"] for r in runs}), 1)
            seen = {a: read_json(self.root / f"{seed}/{a}/summary.json") for a in ARMS_RWC}
            exposure = {
                a: {c: v["windows"] for c, v in (s["exposure"]["extra"] or {}).items()}
                for a, s in seen.items()
            }
            replay = dict(guitarset=4, swd=4, billboard=8)
            self.assertEqual(exposure, dict(C0={}, C1=replay, R=dict(rwc=16)))

    def test_scorer(self):
        result = self.result
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        self.assertEqual(result["next_model"]["protocol"], "f-len-v1")
        self.assertIn("non-commercial", result["rights"])
        report, decision = result["report_only"], result["decision"]
        self.assertEqual(set(decision["checks"]), {"E1", "E2", "E3", "E4", "E5"})
        self.assertEqual(len(decision["limits"]), 10)
        equal = report["equal_count"]
        for name in ("R-C1", "R-C0", "C1-C0"):
            found = equal["last"][name]
            self.assertEqual(found["sevenths"], decision["sevenths_at_equal_count"][name])
            for row in found["per_seed"].values():
                # Two toy songs hold 312 frames each, so one frame is about 0.16 points.
                self.assertLess(abs(row["seventh_time"] - row["target_seventh_time"]), 0.2)
        self.assertEqual(
            equal["selected"]["R-C1"]["sevenths"], decision["sevenths_at_equal_count_selected"]
        )
        curve = report["same_seventh_time_curve"]
        self.assertEqual({a: list(v) for a, v in curve.items()}, dict.fromkeys(ARMS_RWC, POINTS))
        self.assertEqual(len(report["same_root_confusions"]["last"]), 18)
        self.assertEqual(len(report["training_loss_on_the_extra_windows"]), 12)
        for replayed in report["replay"].values():
            for arm in ARMS_RWC:
                self.assertLessEqual(replayed[arm]["different_frames"], 2)
        parallel = score.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(result, parallel)

    def test_non_commercial_mark(self):
        for seed in SEEDS:
            for arm in ARMS_RWC:
                path = self.root / f"{seed}/{arm}/{MARK}"
                self.assertEqual(path.is_file(), arm == "R")
                self.assertEqual(MARK in self.records[seed, arm]["artifact_sha256"], arm == "R")
        text = (self.root / f"{SEEDS[0]}/R/{MARK}").read_text(encoding="utf-8")
        self.assertIn("CC BY-NC 4.0", text)
        with mock.patch.object(run, "rights_text", return_value=None):
            folders = {(1, "R"): self.root / f"{SEEDS[0]}/C0", (1, "C0"): path.parent}
            self.assertEqual(len(score.rights_problems(PLAN, folders)), 2)

    def test_invalid_matrices(self):
        real = score.evaluate_matrix(self.root)
        self.assertEqual(real["verdict"], "INVALID")
        text = "\n".join(real["reasons"])
        for reason in ("another config or mode", "other settings", "RWC input differs from its"):
            self.assertIn(reason, text)
        self.assertIn("checks/parity.json is missing", text)
        for error in ("constant 0 changes 99 of 100 saved frames",):
            with mock.patch.object(score, "equal_counts", side_effect=equal_count.Invalid(error)):
                found = score.evaluate_matrix(self.root, smoke=True, workers=1)
            self.assertEqual((found["verdict"], found["reasons"]), ("INVALID", [error]))
            self.assertNotIn("decision", found)
        with mock.patch.object(score, "AGREEMENT", -1.0):
            found = score.evaluate_matrix(self.root, smoke=True, workers=1)
        self.assertEqual(found["verdict"], "INVALID")
        self.assertIn("two scorers disagree", found["reasons"][0])

    def test_export_marks_the_archive_and_restart_is_by_seed(self):
        seed = SEEDS[0]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            shutil.copytree(self.root / str(seed), folder / f"one/full/{seed}")
            stopped = folder / f"one/full/{seed}/R"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            archive = folder / "in/f-rwc-v1-results.zip"
            export.export(folder / "one", archive, PLAN_RWC)
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
                text = stream.read(f"f-rwc-v1-results/{MARK}").decode()
            self.assertEqual(text.strip(), PLAN["rights"]["text"])
            self.assertFalse([n for n in names if n.endswith((".wav", "rwc.npz"))])
            restored = export.restore(archive.parent, folder / "two", PLAN_RWC)
            self.assertEqual(set(restored), {f"{seed}/C0", f"{seed}/C1"})
            root = folder / "two/full"
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "R", root, restart_cause="session ended")
            for arm in ARMS_RWC:
                train(seed, arm, root, restart_cause="session ended")
            again = read_json(root / f"{seed}/R/summary.json")
            self.assertEqual(again, read_json(self.root / f"{seed}/R/summary.json"))


POINTS = [str(point) for point in PLAN["decision"]["equal_count"]["curve_points"]]


if __name__ == "__main__":
    unittest.main()
