"""F-LEN-v1 smoke matrix on synthetic data. Separate file: the notebook's own smoke repeats it.

To stay fast, F has one layer here instead of eight and the six seeds are trained in two processes
with one thread each. Every other step is the runner's own.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import copy
from multiprocessing import get_context
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from acr.common.io import read_json, write_json
from acr.experiments.f_aux import export, length, run, score
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.protocol import ARMS_LEN, PLAN_LEN, load_plan

WORKERS = 2
SEEDS = load_plan(PLAN_LEN)["seeds"]


@contextmanager
def light():
    """One layer, one thread. `btc.initialize` would ask for four threads."""
    original, threads = run.model_config, torch.get_num_threads()

    def one_layer(plan, seed):
        cfg = original(plan, seed)
        cfg["model"].update(num_layers=1)
        return cfg

    torch.set_num_threads(1)
    try:
        with (
            mock.patch.object(run, "model_config", one_layer),
            mock.patch.object(torch, "set_num_threads"),
        ):
            yield
    finally:
        torch.set_num_threads(threads)


def train(seed, arm, root, **options):
    return run.run(PLAN_LEN, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_LEN}


class Matrix(unittest.TestCase):
    """One real smoke matrix: three lengths, shared draws, scorer, export, restart."""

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
        cls.records = {(s, a): cls.records[s, a] for s in SEEDS for a in ARMS_LEN}

    def history(self, seed, arm):
        return {r["update"]: r for r in read_json(self.root / f"{seed}/{arm}/history.json")}

    def test_scorer_and_parallel_scoring(self):
        serial = length.evaluate_matrix(self.root, smoke=True, workers=1)
        self.assertEqual(serial["verdict"], "SMOKE_ONLY")
        report = serial["report_only"]
        for part in ("runs", "curves", "selected_updates"):
            self.assertEqual(len(report[part]), 18)
        self.assertEqual({len(rows) for rows in report["curves"].values()}, {4})
        self.assertEqual(report["early_noise"]["update"], 4)
        self.assertEqual(set(report["overfitting"]), set(ARMS_LEN))
        self.assertEqual(set(report["songs_losing_N"]), {"L4-C0", "L8-C0"})
        for name, numbers in serial["verdict_numbers"].items():
            for arm, row in numbers.items():
                last = report["runs"][f"{name}/{arm}"]["last"]["billboard"]
                self.assertEqual(row["last_tetrads"], last["metrics"]["tetrads"])
                self.assertEqual(row["N_last"], last["recall"]["N"])
        parallel = length.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(serial, parallel)

    def test_arms_are_one_run_of_different_length(self):
        for seed in SEEDS:
            weights = {self.records[seed, arm]["initial_state_sha256"] for arm in ARMS_LEN}
            self.assertEqual(len(weights), 1)
            c0, l4, l8 = (self.history(seed, arm) for arm in ARMS_LEN)
            self.assertEqual(
                [list(h) for h in (c0, l4, l8)], [[1, 2, 3, 4], [2, 4, 6, 8], [4, 8, 12, 16]]
            )
            self.assertEqual(len({h[4]["songs_sha256"] for h in (c0, l4, l8)}), 1)
            self.assertEqual(l4[8]["songs_sha256"], l8[8]["songs_sha256"])
            self.assertEqual(l8[16]["songs_sha256"], self.records[seed, "L8"]["streams"]["songs"])
            # While the learning rate is still the same, so are the weights, bit for bit on CPU.
            self.assertEqual(c0[2]["state_sha256"], l4[2]["state_sha256"])
            self.assertEqual(l4[4]["state_sha256"], l8[4]["state_sha256"])
            self.assertNotEqual(c0[4]["state_sha256"], l4[4]["state_sha256"])
            for history in (c0, l4, l8):
                rates = [row["learning_rate"] for row in history.values()]
                self.assertEqual(rates, [1e-4, 1e-4, 5e-5, 2.5e-5])
            exposure = read_json(self.root / f"{seed}/L8/summary.json")["exposure"]
            self.assertIsNone(exposure["extra"])
            self.assertEqual(sum(v["windows"] for v in exposure["songs"].values()), 64)

    def test_pairing_problems_are_found(self):
        self.assertEqual(score.pairing_problems(self.records, prefix=True), [])
        broken = copy.deepcopy(self.records)
        broken[SEEDS[0], "C0"]["initial_state_sha256"] = "x"
        broken[SEEDS[0], "C0"]["identity"]["torch"] = "x"
        self.assertEqual(len(score.pairing_problems(broken, prefix=True)), 1 + 17)
        plan = load_plan(PLAN_LEN)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "full"
            shutil.copytree(self.root, root)
            folders = {key: root / str(key[0]) / key[1] for key in self.records}
            self.assertEqual(length.length_problems(folders, plan, True), [])
            # Smoke lengths can never pass for the real ones.
            self.assertEqual(len(length.length_problems(folders, plan, False)), 36 + 18)

            def problems(seed, arm, change):
                path = root / f"{seed}/{arm}/history.json"
                original = read_json(path)
                write_json(path, change(copy.deepcopy(original)))
                found = length.length_problems(folders, plan, True)
                write_json(path, original)
                return found

            def other_draws(rows):
                rows[-1]["songs_sha256"] = "x"
                return rows

            found = problems(SEEDS[0], "C0", other_draws)
            self.assertEqual([p[-1] for p in found], ["4", "4"])  # against L4 and against L8
            found = problems(SEEDS[0], "L4", other_draws)
            self.assertEqual(found, [f"{SEEDS[0]}: draws of L4 and L8 differ at update 8"])
            found = problems(SEEDS[0], "L8", lambda rows: rows[:2] + rows[3:])
            self.assertEqual(found, [f"{SEEDS[0]}/L8: other checks than planned"])

    def test_changed_or_missing_runs_are_invalid(self):
        path = self.root / f"{SEEDS[2]}/L4/history.json"
        original, record = path.read_bytes(), path.with_name("run.json")
        finished = read_json(record)
        try:
            path.write_bytes(original + b" ")
            changed = length.evaluate_matrix(self.root, smoke=True)
            path.write_bytes(original)
            write_json(record, dict(finished, status="failed"))
            missing = length.evaluate_matrix(self.root, smoke=True)
        finally:
            path.write_bytes(original)
            write_json(record, finished)
        for result in (changed, missing):
            self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 1))
            self.assertNotIn("decision", result)
        self.assertEqual(length.evaluate_matrix(self.root)["verdict"], "INVALID")

    def test_stopped_session_is_exported_restored_and_restarted(self):
        """L8 of the second seed stopped: the first seed is kept, the second restarts whole."""
        seed, later = SEEDS[1], [f"{s}/{arm}" for s in SEEDS[2:] for arm in ARMS_LEN]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            for name in map(str, SEEDS[:2]):
                shutil.copytree(self.root / name, folder / "one/full" / name)
            stopped = folder / f"one/full/{seed}/L8"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            first = folder / "in/a/f-len-v1-results.zip"
            _, missing = export.export(folder / "one", first, PLAN_LEN)
            self.assertEqual(missing, [f"{seed}/L8", *later])
            restored = export.restore(first.parent, folder / "two", PLAN_LEN)
            self.assertEqual(len(restored), 5)

            root = folder / "two/full"
            kept = train(SEEDS[0], "L8", root)
            self.assertEqual(kept, self.records[SEEDS[0], "L8"])
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "L8", root, restart_cause="session ended")
            with self.assertRaisesRegex(ValueError, "restart-cause"):
                train(seed, "C0", root)
            for arm in ARMS_LEN:
                train(seed, arm, root, restart_cause="session ended")
            self.assertEqual(
                read_json(root / f"{seed}/L8/summary.json"),
                read_json(self.root / f"{seed}/L8/summary.json"),
            )
            for name in map(str, SEEDS[2:]):
                shutil.copytree(self.root / name, root / name)
            plan = load_plan(PLAN_LEN)
            problems, folders = score.validity_problems(root, plan, PLAN_LEN, True)
            self.assertEqual(problems + length.length_problems(folders, plan, True), [])
            for name in map(str, SEEDS[2:]):
                shutil.rmtree(root / name)

            # The seed set aside travels with the next export, with its cause.
            second = folder / "in/b/f-len-v1-results.zip"
            _, missing = export.export(folder / "two", second, PLAN_LEN)
            self.assertEqual(missing, later)
            restored = export.restore(second.parent, folder / "three", PLAN_LEN)
            self.assertEqual(len(restored), 6)
            aside = folder / f"three/full/{seed}.stopped-1"
            self.assertEqual(read_json(aside / "stop-cause.json")["cause"], "session ended")
            self.assertEqual(
                run.spent_seconds(folder / "three/full"), run.spent_seconds(folder / "two/full")
            )
            with self.assertRaisesRegex(ValueError, "at most one"):
                export.restore(folder / "in", folder / "four", PLAN_LEN)


if __name__ == "__main__":
    unittest.main()
