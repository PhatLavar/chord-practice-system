"""F-AUX-v1 smoke matrix on synthetic data. Separate file: the notebook's own smoke repeats it."""

import copy
from pathlib import Path
import shutil
import tempfile
import unittest

from acr.common.io import read_json
from acr.experiments.f_aux import export, run, score
from acr.experiments.f_aux.protocol import ARMS, PLAN, load_plan


class Matrix(unittest.TestCase):
    """One real smoke matrix on synthetic data: four arms, pairing, scorer, export, restore."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.work = Path(cls.folder.name) / "work"
        cls.records = {}
        plan = load_plan()
        for seed in plan["seeds"]:
            for arm in ARMS:
                cls.records[seed, arm] = run.run(
                    PLAN, None, arm, seed, cls.work / "smoke", smoke=True
                )

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_pairs_and_scorer(self):
        self.assertEqual(score.pairing_problems(self.records), [])
        result = score.evaluate_matrix(self.work / "smoke", smoke=True)
        self.assertEqual(result["verdict"], "SMOKE_ONLY")
        self.assertEqual(len(result["report_only"]), 12)
        broken = copy.deepcopy(self.records)
        first = next(iter(broken))
        broken[first]["streams"]["songs"] = "x"
        broken[first]["identity"]["torch"] = "x"
        self.assertEqual(len(score.pairing_problems(broken)), 1 + 11)

    def test_pretraining_changes_weights_and_finished_runs_are_kept(self):
        seed = load_plan()["seeds"][0]
        record = self.records[seed, "P"]
        self.assertNotEqual(record["pretrained_state_sha256"], record["initial_state_sha256"])
        summary = read_json(self.work / f"smoke/{seed}/P/summary.json")
        self.assertEqual(summary["exposure"]["extra"]["jazznet"]["windows"], 12)
        again = run.run(PLAN, None, "P", seed, self.work / "smoke", smoke=True)
        self.assertEqual(again, record)

    def test_changed_artifact_is_invalid(self):
        seed = load_plan()["seeds"][2]
        path = self.work / f"smoke/{seed}/C1/history.json"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b" ")
            result = score.evaluate_matrix(self.work / "smoke", smoke=True)
        finally:
            path.write_bytes(original)
        self.assertEqual(result["verdict"], "INVALID")
        self.assertNotIn("primary", result)

    def test_export_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            shutil.copytree(self.work / "smoke", folder / "work/full")
            path, missing = export.export(folder / "work", folder / "in/f-aux-v1-results.zip")
            self.assertEqual(missing, [])
            with self.assertRaises(ValueError):
                export.export(folder / "work", path)
            restored = export.restore(folder / "in", folder / "new")
            self.assertEqual(len(restored), 12)
            seed = load_plan()["seeds"][0]
            name = f"{seed}/M/best.pt"
            self.assertEqual(
                (folder / "new/full" / name).read_bytes(),
                (self.work / "smoke" / name).read_bytes(),
            )
            self.assertEqual(export.restore(folder / "empty", folder / "new2"), [])


if __name__ == "__main__":
    unittest.main()
