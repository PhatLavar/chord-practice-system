"""F-AUX-v2 smoke matrix on synthetic data. Separate file: the notebook's own smoke repeats it."""

import copy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from acr.common.io import read_json, write_json
from acr.experiments.f_aux import confirm, export, run, score
from acr.experiments.f_aux.protocol import ARMS_V2, PLAN_V2, load_plan


class Matrix(unittest.TestCase):
    """One real smoke matrix on synthetic data: three arms, pairing, scorer, export, restore."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.work = Path(cls.folder.name) / "work"
        cls.plan, cls.records = load_plan(PLAN_V2), {}
        for seed in cls.plan["seeds"]:
            for arm in ARMS_V2:
                cls.records[seed, arm] = run.run(
                    PLAN_V2, None, arm, seed, cls.work / "smoke", smoke=True
                )

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def summary(self, seed, arm, root=None):
        return read_json((root or self.work / "smoke") / f"{seed}/{arm}/summary.json")

    def test_scorer_and_parallel_scoring(self):
        self.assertEqual(score.pairing_problems(self.records), [])
        serial = confirm.evaluate_matrix(self.work / "smoke", smoke=True, workers=1)
        self.assertEqual(serial["verdict"], "SMOKE_ONLY")
        self.assertEqual(len(serial["report_only"]["runs"]), 18)
        for name, row in serial["report_only"]["runs"].items():
            for kind in ("selected", "last"):
                values = row["no_chord"][kind]["billboard"]
                self.assertAlmostEqual(values["recall"], row[kind]["billboard"]["recall"]["N"])
        parallel = confirm.evaluate_matrix(self.work / "smoke", smoke=True, workers=2)
        self.assertEqual(serial, parallel)

    def test_pairing_problems_are_found(self):
        broken = copy.deepcopy(self.records)
        first = next(iter(broken))
        broken[first]["streams"]["songs"] = "x"
        broken[first]["initial_state_sha256"] = "x"
        broken[first]["identity"]["torch"] = "x"
        self.assertEqual(len(score.pairing_problems(broken)), 2 + 17)

    def test_p_and_s_differ_only_in_pretraining_windows(self):
        seed = self.plan["seeds"][0]
        p, s = self.records[seed, "P"], self.records[seed, "S"]
        self.assertEqual(p["initial_state_sha256"], s["initial_state_sha256"])
        self.assertEqual(p["streams"]["songs"], s["streams"]["songs"])
        self.assertNotEqual(p["pretrained_state_sha256"], s["pretrained_state_sha256"])
        windows = {a: self.summary(seed, a)["exposure"]["extra"] for a in ("P", "S")}
        counts = {a: {c: v["windows"] for c, v in w.items()} for a, w in windows.items()}
        expected = dict(P=dict(jazznet=12, guitar=4), S=dict(guitarset=4, swd=4, billboard=8))
        self.assertEqual(counts, expected)
        # Arm S fed with P's windows must give P's weights, bit for bit.
        original = run.extra_sampler
        with tempfile.TemporaryDirectory() as folder:
            with (
                mock.patch.object(run, "REPLAY", ()),
                mock.patch.object(
                    run, "extra_sampler", lambda plan, arm, *rest: original(plan, "P", *rest)
                ),
            ):
                swapped = run.run(PLAN_V2, None, "S", seed, folder, smoke=True)
            result = self.summary(seed, "S", Path(folder))
            history = [
                read_json(r / f"{seed}/{a}/history.json")
                for r, a in ((Path(folder), "S"), (self.work / "smoke", "P"))
            ]
        self.assertEqual(swapped["pretrained_state_sha256"], p["pretrained_state_sha256"])
        self.assertEqual(result, self.summary(seed, "P"))
        self.assertEqual(*history)

    def test_changed_or_missing_runs_are_invalid(self):
        seed = self.plan["seeds"][2]
        path = self.work / f"smoke/{seed}/S/history.json"
        original = path.read_bytes()
        record = path.with_name("run.json")
        finished = read_json(record)
        try:
            path.write_bytes(original + b" ")
            changed = confirm.evaluate_matrix(self.work / "smoke", smoke=True)
            path.write_bytes(original)
            write_json(record, dict(finished, status="failed"))
            missing = confirm.evaluate_matrix(self.work / "smoke", smoke=True)
        finally:
            path.write_bytes(original)
            write_json(record, finished)
        for result in (changed, missing):
            self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 1))
            self.assertNotIn("decision", result)
        # Smoke runs can never pass for the real matrix.
        self.assertEqual(confirm.evaluate_matrix(self.work / "smoke")["verdict"], "INVALID")

    def test_export_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            shutil.copytree(self.work / "smoke", folder / "work/full")
            shutil.rmtree(folder / f"work/full/{self.plan['seeds'][5]}/C0")
            path, missing = export.export(
                folder / "work", folder / "in/f-aux-v2-results.zip", PLAN_V2
            )
            self.assertEqual(missing, [f"{self.plan['seeds'][5]}/C0"])
            restored = export.restore(folder / "in", folder / "new", PLAN_V2)
            self.assertEqual(len(restored), 17)
            name = f"{self.plan['seeds'][0]}/S/best.pt"
            self.assertEqual(
                (folder / "new/full" / name).read_bytes(),
                (self.work / "smoke" / name).read_bytes(),
            )
            self.assertEqual(export.restore(folder / "in", folder / "other"), [])


if __name__ == "__main__":
    unittest.main()
