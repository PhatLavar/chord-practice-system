"""F-MIX-v1 smoke matrix on synthetic data: all three arms, scorer with replay, marks, restart.

Fast in the same way as `test_matrix_f_rwc.py`, whose cases for the shared code are not repeated.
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
from acr.experiments.f_aux.protocol import ARMS_MIX, PLAN_MIX, load_plan
from acr.experiments.f_mix import score
from acr.experiments.f_rwc import equal_count
from acr.experiments.f_rwc import score as rwc_score

WORKERS = 2
SOURCES = dict(R={"rwc", "replay"}, RB={"rwc", "bpsd"})
PLAN = load_plan(PLAN_MIX)
SEEDS = PLAN["seeds"]
MARK = PLAN["rights"]["file"]


def train(seed, arm, root, **options):
    return run.run(PLAN_MIX, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_MIX}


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
        replay = dict(guitarset=4, swd=4, billboard=8)
        expected = dict(C0={}, R=dict(rwc=16, **replay), RB=dict(rwc=16, bpsd=16))
        for seed in SEEDS:
            runs = [self.records[seed, arm] for arm in ARMS_MIX]
            self.assertEqual(len({r["initial_state_sha256"] for r in runs}), 1)
            self.assertEqual(len({r["streams"]["songs"] for r in runs}), 1)
            extra = {arm: self.records[seed, arm]["streams"]["extra"] for arm in ARMS_MIX}
            self.assertIsNone(extra["C0"])
            self.assertEqual({a: set(extra[a]) for a in ("R", "RB")}, SOURCES)
            self.assertEqual(extra["R"]["rwc"], extra["RB"]["rwc"])
            for arm in ARMS_MIX:
                seen = read_json(self.root / f"{seed}/{arm}/summary.json")["exposure"]["extra"]
                found = {c: v["windows"] for c, v in (seen or {}).items()}
                self.assertEqual(found, expected[arm])

    def test_scorer(self):
        result = self.result
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        self.assertEqual(result["next_model"]["protocol"], "f-len-v1")
        for part in ("NON-COMMERCIAL", "Christof Weiß"):
            self.assertIn(part, result["rights"])
        report, decision = result["report_only"], result["decision"]
        for arm in ("R", "RB"):
            step = decision["step_1"][arm]
            self.assertEqual(set(step["checks"]), {"B1", "B2", "B3", "B4"})
            self.assertEqual(len(step["limits"]), 10)
        self.assertEqual(set(decision["step_2"]["checks"]), {f"P{i}" for i in range(1, 7)})
        self.assertEqual(len(decision["step_2"]["limits"]), 10)
        equal, names = report["equal_count"], ["R-C0", "RB-C0", "RB-R"]
        for name in names:
            found = equal["last"][name]
            self.assertEqual(found["sevenths"], decision["sevenths_at_equal_count"][name])
            for row in found["per_seed"].values():
                # Two toy songs hold 312 frames each, so one frame is about 0.16 points.
                self.assertLess(abs(row["seventh_time"] - row["target_seventh_time"]), 0.2)
        self.assertEqual(
            equal["selected"]["RB-R"]["sevenths"], decision["sevenths_at_equal_count_selected"]
        )
        self.assertEqual(list(report["dominant_at_its_own_equal_count"]), names)
        self.assertEqual(len(report["recall_per_type"]["last"]), 15)
        said = report["time_called_diminished_percent"]["last"]
        self.assertEqual(list(said), ["dim", "dim7", "hdim7"])
        for row in said.values():
            self.assertEqual(set(row), {*ARMS_MIX, *names})
        self.assertEqual(report["earlier_study"]["verdict"], "RWC HELPS")
        curve = report["same_seventh_time_curve"]
        self.assertEqual({a: list(v) for a, v in curve.items()}, dict.fromkeys(ARMS_MIX, POINTS))
        self.assertEqual(len(report["same_root_confusions"]["last"]), 18)
        self.assertEqual(len(report["training_loss_on_the_extra_windows"]), 12)
        for replayed in report["replay"].values():
            for arm in ARMS_MIX:
                self.assertLessEqual(replayed[arm]["different_frames"], 2)
        parallel = score.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(result, parallel)

    def test_non_commercial_marks(self):
        for seed in SEEDS:
            for arm in ARMS_MIX:
                path = self.root / f"{seed}/{arm}/{MARK}"
                self.assertEqual(path.is_file(), arm != "C0")
                self.assertEqual(MARK in self.records[seed, arm]["artifact_sha256"], arm != "C0")
        texts = {a: (self.root / f"{seed}/{a}/{MARK}").read_text("utf-8") for a in ("R", "RB")}
        for arm, text in texts.items():
            self.assertIn("CC BY-NC 4.0", text)
            self.assertEqual("CC BY 3.0" in text, arm == "RB")
        # A run that carries the other arm's note is refused.
        folders = {(1, "RB"): self.root / f"{seed}/R", (1, "R"): self.root / f"{seed}/R"}
        self.assertEqual(len(rwc_score.rights_problems(PLAN, folders)), 1)

    def test_invalid_matrices(self):
        real = score.evaluate_matrix(self.root)
        self.assertEqual(real["verdict"], "INVALID")
        text = "\n".join(real["reasons"])
        for reason in ("another config or mode", "other settings", "BPSD input differs from its"):
            self.assertIn(reason, text)
        self.assertIn("RWC input differs from its", text)
        self.assertIn("checks/parity.json is missing", text)
        error = equal_count.Invalid("constant 0 changes 99 of 100 saved frames")
        with mock.patch.object(score, "equal_counts", side_effect=error):
            found = score.evaluate_matrix(self.root, smoke=True, workers=1)
        self.assertEqual((found["verdict"], found["reasons"]), ("INVALID", [str(error)]))
        self.assertNotIn("decision", found)

    def test_missing_run_and_unpaired_draws(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "smoke"
            shutil.copytree(self.root, root)
            path = root / f"{SEEDS[1]}/RB/run.json"
            record = read_json(path)
            record["streams"]["extra"]["rwc"] = "0" * 64
            write_json(path, record)
            found = score.evaluate_matrix(root, smoke=True, workers=1)
            self.assertEqual(found["verdict"], "INVALID")
            self.assertIn("rwc draws differ between R and RB", "\n".join(found["reasons"]))
            shutil.rmtree(path.parent)
            found = score.evaluate_matrix(root, smoke=True, workers=1)
            self.assertEqual(found["verdict"], "INVALID")
            self.assertNotIn("decision", found)

    def test_export_marks_the_archive_and_restart_is_by_seed(self):
        seed = SEEDS[0]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            shutil.copytree(self.root / str(seed), folder / f"one/full/{seed}")
            stopped = folder / f"one/full/{seed}/RB"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            archive = folder / "in/f-mix-v1-results.zip"
            export.export(folder / "one", archive, PLAN_MIX)
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
                text = stream.read(f"f-mix-v1-results/{MARK}").decode()
            self.assertEqual(text.strip(), PLAN["rights"]["text"])
            self.assertFalse([n for n in names if n.endswith((".wav", "rwc.npz", "bpsd.npz"))])
            restored = export.restore(archive.parent, folder / "two", PLAN_MIX)
            self.assertEqual(set(restored), {f"{seed}/C0", f"{seed}/R"})
            root = folder / "two/full"
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "RB", root, restart_cause="session ended")
            for arm in ARMS_MIX:
                train(seed, arm, root, restart_cause="session ended")
            again = read_json(root / f"{seed}/RB/summary.json")
            self.assertEqual(again, read_json(self.root / f"{seed}/RB/summary.json"))


POINTS = [str(point) for point in PLAN["decision"]["equal_count"]["curve_points"]]


if __name__ == "__main__":
    unittest.main()
