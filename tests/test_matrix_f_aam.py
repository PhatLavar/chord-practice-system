"""F-AAM-v1 smoke matrix on synthetic data: all three arms, scorer, input checks, restart.

Fast in the same way as `test_matrix_f_len.py`: one layer, one thread, two processes, one root per
seed.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from acr.common.io import read_json, write_json
from acr.experiments.f_aam import score
from acr.experiments.f_aux import export, run
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.confirm import confirm_scores
from acr.experiments.f_aux.protocol import ARMS_AAM, PLAN_AAM, load_plan

WORKERS = 2
SEEDS = load_plan(PLAN_AAM)["seeds"]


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
    return run.run(PLAN_AAM, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_AAM}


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

    def folders(self):
        return {(s, a): self.root / f"{s}/{a}" for s in SEEDS for a in ARMS_AAM}

    def test_arms_differ_only_in_their_extra_windows(self):
        for seed in SEEDS:
            runs = [self.records[seed, arm] for arm in ARMS_AAM]
            self.assertEqual(len({r["initial_state_sha256"] for r in runs}), 1)
            self.assertEqual(len({r["streams"]["songs"] for r in runs}), 1)
            seen = {a: read_json(self.root / f"{seed}/{a}/summary.json") for a in ARMS_AAM}
            self.assertEqual(len({s["last_state_sha256"] for s in seen.values()}), 3)
            exposure = {
                a: {c: v["windows"] for c, v in (s["exposure"]["extra"] or {}).items()}
                for a, s in seen.items()
            }
            replay = dict(guitarset=4, swd=4, billboard=8)
            self.assertEqual(exposure, dict(C0={}, C1=replay, A=dict(aam=16)))
        for arm in ("C1", "A"):
            history = read_json(self.root / f"{SEEDS[0]}/{arm}/history.json")
            self.assertTrue(all(row["extra_loss"] > 0 for row in history))

    def test_scorer_reads_the_last_checkpoint(self):
        result = self.result
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        self.assertEqual(result["next_model"]["protocol"], "f-len-v1")
        for (seed, arm), folder in list(self.folders().items())[:3]:
            scores = confirm_scores(folder)["scores"]
            row = result["verdict_numbers"][str(seed)][arm]
            for key, kind in (("tetrads", "last"), ("selected_tetrads", "selected")):
                self.assertEqual(row[key], scores[kind]["billboard"]["metrics"]["tetrads"])
        report = result["report_only"]
        for part in ("runs", "curves", "selected_updates"):
            self.assertEqual(len(report[part]), 18)
        decision = result["decision"]
        for name in ("A-C1", "A-C0", "C1-C0"):
            self.assertEqual(report["contrasts"][name]["last"], decision["contrasts"][name])
        main = report["contrasts"]["A-C1"]
        self.assertEqual(main["song_interval_95"]["last"], decision["song_interval_95"])
        self.assertEqual(main["selected"], decision["selected_checkpoint_A_minus_C1"])
        parallel = score.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(result, parallel)

    def test_selected_checkpoint_only_changes_e4_and_the_report(self):
        results = score.score_folders(self.folders(), confirm_scores, WORKERS)
        for (_, arm), result in results.items():
            result["no_chord"]["selected"]["billboard"]["false_N"] = 77.0
            for part in result["scores"]["selected"].values():
                part["metrics"] = dict.fromkeys(part["metrics"], 0.0 if arm == "A" else 90.0)
                part["recall"] = dict.fromkeys(part["recall"], 0.0)
                part["songs"] = {name: [0.0, 1.0] for name in part["songs"]}
        with mock.patch.object(score, "score_folders", return_value=results):
            changed = score.evaluate_matrix(self.root, smoke=True, workers=1)["decision"]
        original = self.result["decision"]
        self.assertEqual(changed["selected_checkpoint_A_minus_C1"]["mean"], -90.0)
        self.assertFalse(changed["checks"].pop("E4"))
        self.assertEqual(changed["checks"], {k: original["checks"][k] for k in ("E1", "E2", "E3")})
        for key in ("contrasts", "limits", "notes", "song_interval_95"):
            self.assertEqual(changed[key], original[key], key)
        drift = "predicted_sevenths_A_minus_C0"
        self.assertEqual(changed[drift], original[drift])

    def test_invalid_matrices(self):
        # Smoke runs, their input and missing checks can never pass for the real matrix.
        real = score.evaluate_matrix(self.root)
        self.assertEqual(real["verdict"], "INVALID")
        text = "\n".join(real["reasons"])
        for reason in ("another config or mode", "other settings", "differs from its pin"):
            self.assertIn(reason, text)
        self.assertIn("checks/parity.json is missing", text)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "smoke"
            shutil.copytree(self.root, root)
            path = root / f"{SEEDS[1]}/A/history.json"
            path.write_bytes(path.read_bytes() + b" ")
            changed = score.evaluate_matrix(root, smoke=True)
            shutil.rmtree(root / f"{SEEDS[2]}/C1")
            missing = score.evaluate_matrix(root, smoke=True)
        self.assertEqual(missing["reasons"], [f"missing or unfinished run: {SEEDS[2]}/C1"])
        for result in (changed, missing):
            self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 1))
            self.assertNotIn("decision", result)

    def test_input_and_parity_checks(self):
        plan = load_plan(PLAN_AAM)
        plan["inputs"] = dict(plan["inputs"], cache_metadata_sha256="pin")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            runs = {}
            for arm, used in (("C0", "pin"), ("A", "other")):
                runs[SEEDS[0], arm] = folder / f"full/{arm}"
                runs[SEEDS[0], arm].mkdir(parents=True)
                record = dict(identity=dict(inputs=dict(aam_metadata_sha256=used)))
                write_json(runs[SEEDS[0], arm] / "run.json", record)
            (folder / "checks").mkdir()
            write_json(folder / "checks/parity.json", dict(status="fail"))
            write_json(folder / "checks/input-check.json", dict(status="pass"))
            found = score.input_problems(folder / "full", runs, plan)
            # An empty pin accepts nothing, not even a run without a recorded AAM input.
            plan["inputs"]["cache_metadata_sha256"] = None
            write_json(runs[SEEDS[0], "C0"] / "run.json", dict(identity=dict(inputs={})))
            unpinned = score.input_problems(folder / "full", runs, plan)
        self.assertEqual(unpinned, [f"{SEEDS[0]}/C0: AAM input differs from its pin", *found])
        self.assertEqual(
            found,
            [
                f"{SEEDS[0]}/A: AAM input differs from its pin",
                "checks/parity.json is missing or did not pass",
            ],
        )

    def test_stopped_session_is_exported_restored_and_restarted(self):
        """Arm A of the first seed stopped: the second seed is kept, the first restarts whole."""
        seed, kept = SEEDS[:2]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            for name in (seed, kept):
                shutil.copytree(self.root / str(name), folder / f"one/full/{name}")
            stopped = folder / f"one/full/{seed}/A"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            archive = folder / "in/f-aam-v1-results.zip"
            _, missing = export.export(folder / "one", archive, PLAN_AAM)
            later = [f"{s}/{arm}" for s in SEEDS[2:] for arm in ARMS_AAM]
            self.assertEqual(missing, [f"{seed}/A", *later])
            restored = export.restore(archive.parent, folder / "two", PLAN_AAM)
            expected = {f"{seed}/C0", f"{seed}/C1", *(f"{kept}/{arm}" for arm in ARMS_AAM)}
            self.assertEqual(set(restored), expected)
            root = folder / "two/full"
            self.assertEqual(train(kept, "A", root), self.records[kept, "A"])
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "A", root, restart_cause="session ended")
            with self.assertRaisesRegex(ValueError, "--restart-cause"):
                train(seed, "C0", root)
            for arm in ARMS_AAM:
                train(seed, arm, root, restart_cause="session ended")
                again = read_json(root / f"{seed}/{arm}/summary.json")
                self.assertEqual(again, read_json(self.root / f"{seed}/{arm}/summary.json"))
            self.assertTrue((root / f"{seed}.stopped-1/A/run.json").is_file())

    def test_caps(self):
        plan = load_plan(PLAN_AAM)
        self.assertEqual(
            (plan["caps"]["run_seconds"], plan["caps"]["total_seconds"]), (2700, 32400)
        )
        for caps, text in (
            (dict(run_seconds=1e-6, total_seconds=32400), "run cap reached"),
            (dict(run_seconds=2700, total_seconds=1e-6), "total cap reached"),
        ):
            with tempfile.TemporaryDirectory() as folder, light():
                with mock.patch.object(run, "load_plan", lambda _: dict(plan, caps=caps)):
                    with self.assertRaisesRegex(TimeoutError, text):
                        train(SEEDS[0], "A", folder)


if __name__ == "__main__":
    unittest.main()
