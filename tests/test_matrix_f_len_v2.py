"""F-LEN-v2 smoke matrix on synthetic data: training with the stop record, scorer, restart.

Fast in the same way as `test_matrix_f_len.py`: one layer, one thread, two processes, one root per
seed. Selection scores are scripted for four seeds, so that every path of the stop rule really runs.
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

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.experiments.f_aux import export, length, length_v2, run, score
from acr.experiments.f_aux.cache import single_threaded
from acr.experiments.f_aux.protocol import ARMS_LEN_V2, PLAN_LEN_V2, load_plan

WORKERS = 2
SEEDS = load_plan(PLAN_LEN_V2)["seeds"]
# Selection at the four checks; the learning rate falls after the second, the patience is 1.
SCRIPTS = {
    SEEDS[0]: (0.1, 0.3, 0.2, 0.4),  # stops at check 3, returns 2; the full run selects 4
    SEEDS[1]: (0.3, 0.1, 0.2, 0.1),  # stops at check 3 with the selected checkpoint
    SEEDS[2]: (0.1, 0.2, 0.3, 0.4),  # never stops
    SEEDS[3]: (0.1, 0.2, 0.3, 0.2),  # stops at the last check
}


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
    script = SCRIPTS.get(seed)
    if script is None:
        return run.run(PLAN_LEN_V2, None, arm, seed, root, smoke=True, **options)
    # The runner scores once more at the end: the reloaded best checkpoint.
    with mock.patch.object(run, "selection_score", side_effect=[*script, max(script)]):
        return run.run(PLAN_LEN_V2, None, arm, seed, root, smoke=True, **options)


def train_seed(task):
    seed, root = task
    with light():
        return {(seed, arm): train(seed, arm, root) for arm in ARMS_LEN_V2}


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
        cls.serial = length_v2.evaluate_matrix(cls.root, smoke=True, workers=1)

    def history(self, seed, arm):
        return {r["update"]: r for r in read_json(self.root / f"{seed}/{arm}/history.json")}

    def test_arms_are_one_run_of_different_length(self):
        for seed in SEEDS:
            weights = {self.records[seed, arm]["initial_state_sha256"] for arm in ARMS_LEN_V2}
            self.assertEqual(len(weights), 1)
            l8, l16 = (self.history(seed, arm) for arm in ARMS_LEN_V2)
            self.assertEqual([list(l8), list(l16)], [[1, 2, 3, 4], [2, 4, 6, 8]])
            self.assertEqual(l8[4]["songs_sha256"], l16[4]["songs_sha256"])
            self.assertEqual(l8[2]["state_sha256"], l16[2]["state_sha256"])
            self.assertNotEqual(l8[4]["state_sha256"], l16[4]["state_sha256"])

    def test_stop_record_and_its_files(self):
        """Per scripted seed: fired, stop and returned check, and whether timelines are saved."""
        expected = {
            SEEDS[0]: (True, 3, 2, True),
            SEEDS[1]: (True, 3, 1, False),
            SEEDS[2]: (False, 4, 4, False),
            SEEDS[3]: (True, 4, 3, False),
        }
        for seed, (fired, stop, returned, timelines) in expected.items():
            for arm, every in (("L8", 1), ("L16", 2)):
                with self.subTest(seed=seed, arm=arm):
                    folder, history = self.root / f"{seed}/{arm}", self.history(seed, arm)
                    record = read_json(folder / "summary.json")["early_stopping"]
                    state = history[returned * every]["state_sha256"]
                    self.assertEqual(
                        record,
                        dict(
                            fired=fired,
                            stop_update=stop * every,
                            returned_update=returned * every,
                            returned_state_sha256=state,
                        ),
                    )
                    self.assertEqual((folder / "stopped.pt").is_file(), fired)
                    self.assertEqual((folder / "stopped").is_dir(), timelines)
                    self.assertEqual(len(history), 4)  # training went on to the end
                    if fired:
                        saved = torch.load(folder / "stopped.pt", weights_only=True)
                        self.assertEqual(saved["update"], returned * every)
        files = self.root / f"{SEEDS[0]}/L16"
        names = [
            sorted(p.relative_to(files / kind) for p in (files / kind).rglob("*") if p.is_file())
            for kind in ("selected", "stopped")
        ]
        self.assertEqual(*names)

    def test_the_record_does_not_touch_training(self):
        """The same run without the rule: equal weights, draws and scores at every check."""
        settings_for = run.settings_for

        def without(*arguments):
            settings = settings_for(*arguments)
            return {k: v for k, v in settings.items() if k != "stop_patience"}

        for seed in (SEEDS[0], SEEDS[5]):  # scripted with a different stop, and real selection
            with (
                tempfile.TemporaryDirectory() as folder,
                light(),
                mock.patch.object(run, "settings_for", without),
            ):
                off = Path(folder) / f"{seed}/L8"
                train(seed, "L8", Path(folder))
                on = self.root / f"{seed}/L8"
                self.assertEqual(read_json(off / "history.json"), read_json(on / "history.json"))
                summary = read_json(on / "summary.json")
                del summary["early_stopping"]
                self.assertEqual(read_json(off / "summary.json"), summary)
                self.assertFalse((off / "stopped.pt").exists())

    def test_scorer(self):
        result = self.serial
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        report, stopping = result["report_only"], result["early_stopping"]
        for part in ("runs", "curves", "selected_updates"):
            self.assertEqual(len(report[part]), 12)
        self.assertEqual({len(rows) for rows in report["curves"].values()}, {4})
        self.assertEqual([n["update"] for n in report["early_noise"]], [2])
        self.assertEqual(
            report["early_noise"][0]["seeds"][str(SEEDS[4])]["identical_weights"], True
        )
        self.assertEqual(set(report["contrasts"]), {"L16-L8"})
        self.assertEqual(set(report["songs_losing_N"]), {"L16-L8"})
        self.assertEqual(set(report["overfitting"]), set(ARMS_LEN_V2))
        self.assertEqual(stopping["outcome"], "SMOKE_ONLY")
        for arm in ARMS_LEN_V2:
            loss = stopping["arms"][arm]["loss"]["per_seed"]
            self.assertEqual(loss[1:4], [0.0, 0.0, 0.0])  # exactly 0 for the same checkpoint
            name = f"{SEEDS[0]}/{arm}"
            stopped = stopping["stopped_numbers"][name]
            row = result["verdict_numbers"][str(SEEDS[0])][arm]
            self.assertEqual(loss[0], row["tetrads"] - stopped["tetrads"])
            self.assertEqual(
                stopping["arms"][arm]["hidden_cost"]["per_seed"][0],
                row["last_tetrads"] - stopped["tetrads"],
            )
            self.assertFalse(stopping["runs"][name]["same_as_selected"])
            used = stopping["arms"][arm]["updates_used"]
            self.assertEqual(used[:4], [3, 3, 4, 4] if arm == "L8" else [6, 6, 8, 8])
        parallel = length_v2.evaluate_matrix(self.root, smoke=True, workers=WORKERS)
        self.assertEqual(result, parallel)

    def test_representative_model(self):
        plan = load_plan(PLAN_LEN_V2)
        folders = {(s, a): self.root / f"{s}/{a}" for s in SEEDS for a in ARMS_LEN_V2}
        chosen = length_v2.representative(plan, folders, "L16")
        self.assertEqual((chosen["arm"], chosen["seed"]), ("L16", 20290110))
        state = self.history(SEEDS[0], "L16")[8]["state_sha256"]  # selected at the last check
        self.assertEqual(chosen["selected_state_sha256"], state)
        chosen = length_v2.representative(plan, folders, "L8")
        del chosen["note"]
        self.assertEqual(chosen, plan["decision"]["if_not_adopted"])

    def test_a_wrong_stop_record_voids_only_the_early_stopping_part(self):
        def stop_later(summary):
            summary["early_stopping"]["stop_update"] += 1

        def other_weights(summary):
            summary["early_stopping"]["returned_state_sha256"] = "x"

        def no_record(summary):
            del summary["early_stopping"]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "smoke"
            shutil.copytree(self.root, root)
            run_folder = root / f"{SEEDS[0]}/L16"
            summary, record = read_json(run_folder / "summary.json"), run_folder / "run.json"
            finished = read_json(record)

            def rescored():
                files = {
                    p.relative_to(run_folder).as_posix(): sha256_file(p)
                    for p in run_folder.rglob("*")
                    if p.is_file() and p != record
                }
                write_json(record, dict(finished, artifact_sha256=files))
                return length_v2.evaluate_matrix(root, smoke=True, workers=1)

            changed = dict(summary, early_stopping=dict(summary["early_stopping"]))
            stop_later(changed)
            write_json(run_folder / "summary.json", changed)
            result = rescored()
            self.assertEqual(
                result["early_stopping"],
                dict(
                    outcome="VOID",
                    reasons=[f"{SEEDS[0]}/L16: stop record differs from its history"],
                ),
            )
            for key in set(self.serial) - {"early_stopping"}:
                self.assertEqual(result[key], self.serial[key], key)

            # The other cases need no second scoring.
            for change in (other_weights, no_record):
                changed = dict(summary, early_stopping=dict(summary["early_stopping"]))
                change(changed)
                write_json(run_folder / "summary.json", changed)
                _, problems = length_v2.replay(run_folder, 1)
                self.assertEqual(problems, ["stop record differs from its history"])
            write_json(run_folder / "summary.json", summary)
            self.assertEqual(length_v2.replay(run_folder, 1)[1], [])
            shutil.rmtree(run_folder / "stopped")
            problem = "stopped timelines are missing or unexpected"
            self.assertEqual(length_v2.replay(run_folder, 1)[1], [problem])

    def test_missing_run_or_other_draws_are_invalid(self):
        plan = load_plan(PLAN_LEN_V2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "smoke"
            shutil.copytree(self.root, root)
            folders = {(s, a): root / f"{s}/{a}" for s in SEEDS for a in ARMS_LEN_V2}
            self.assertEqual(length.length_problems(folders, plan, True), [])
            # Smoke lengths can never pass for the real ones.
            self.assertEqual(len(length.length_problems(folders, plan, False)), 24 + 6)
            path = folders[SEEDS[0], "L16"] / "history.json"
            rows = read_json(path)
            write_json(path, [dict(r, songs_sha256="x") if r["update"] == 4 else r for r in rows])
            found = f"{SEEDS[0]}: draws of L8 and L16 differ at update 4"
            self.assertEqual(length.length_problems(folders, plan, True), [found])
            changed = length_v2.evaluate_matrix(root, smoke=True)
            write_json(path, rows)
            shutil.rmtree(folders[SEEDS[2], "L16"])
            missing = length_v2.evaluate_matrix(root, smoke=True)
        self.assertEqual(missing["reasons"], [f"missing or unfinished run: {SEEDS[2]}/L16"])
        for result in (changed, missing):
            self.assertEqual(result["verdict"], "INVALID")
            self.assertFalse({"decision", "early_stopping"} & set(result))

    def test_stopped_session_is_exported_restored_and_restarted(self):
        """L16 of the first seed stopped: the second seed is kept, the first restarts whole."""
        seed, kept = SEEDS[0], SEEDS[1]
        with tempfile.TemporaryDirectory() as folder, light():
            folder = Path(folder)
            for name in (seed, kept):
                shutil.copytree(self.root / str(name), folder / f"one/full/{name}")
            stopped = folder / f"one/full/{seed}/L16"
            shutil.rmtree(stopped)
            stopped.mkdir()
            write_json(stopped / "run.json", dict(status="failed", elapsed_seconds=7.0))
            archive = folder / "in/f-len-v2-results.zip"
            _, missing = export.export(folder / "one", archive, PLAN_LEN_V2)
            later = [f"{s}/{arm}" for s in SEEDS[2:] for arm in ARMS_LEN_V2]
            self.assertEqual(missing, [f"{seed}/L16", *later])
            restored = export.restore(archive.parent, folder / "two", PLAN_LEN_V2)
            self.assertEqual(set(restored), {f"{seed}/L8", f"{kept}/L8", f"{kept}/L16"})
            root = folder / "two/full"
            self.assertEqual(train(kept, "L16", root), self.records[kept, "L16"])
            with self.assertRaisesRegex(ValueError, "whole seed again"):
                train(seed, "L16", root, restart_cause="session ended")
            for arm in ARMS_LEN_V2:
                train(seed, arm, root, restart_cause="session ended")
                again = read_json(root / f"{seed}/{arm}/summary.json")
                self.assertEqual(again, read_json(self.root / f"{seed}/{arm}/summary.json"))
            self.assertTrue((root / f"{seed}.stopped-1/L16/run.json").is_file())
            for name in SEEDS[2:]:
                shutil.copytree(self.root / str(name), root / str(name))
            plan = load_plan(PLAN_LEN_V2)
            problems, folders = score.validity_problems(root, plan, PLAN_LEN_V2, True)
            self.assertEqual(problems + length.length_problems(folders, plan, True), [])


if __name__ == "__main__":
    unittest.main()
