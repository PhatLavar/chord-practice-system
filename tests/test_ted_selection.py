"""Checkpoint criteria share one trajectory and preserve earliest ties and RNG state."""

from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import torch

from acr.data.multicorpus import CORPORA, EventFeatures
from acr.experiments.baselines import mixture, ted_selection
from test_ted_training import TinyTokenModel


class EventCheckpointSelection(unittest.TestCase):
    def test_export_checks_inventory_and_contains_no_feature_arrays(self):
        plan_path = Path("configs/baselines/ted-selection.json")
        audit = ted_selection.load_plan(plan_path)
        base = deepcopy(mixture.load_plan(Path(audit["base_plan"])))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / "experiment"
            for mode in ("smoke", "full"):
                for stage in ("profile", "train"):
                    folder = experiment / mode / stage
                    folder.mkdir(parents=True)
                    (folder / "run.json").write_text("{}")
            for corpus, spec in base["sources"].items():
                cache = root / corpus
                cache.mkdir()
                spec["ted_cache"] = str(cache)
                spec["btc_cache"] = str(cache)
                for name in ("metadata.json", "index.json", "references.json"):
                    (cache / name).write_text("{}")
            archive = root / "results.zip"
            with patch.object(
                ted_selection, "verify_mode", return_value=dict(checked=True)
            ), patch.object(mixture, "load_plan", return_value=base):
                ted_selection.export(experiment, plan_path, archive)
                with zipfile.ZipFile(archive) as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("experiment/export_manifest.json", z.namelist())
                    self.assertFalse(any(name.endswith(".npy") for name in z.namelist()))
                (experiment / "unrelated.pt").write_bytes(b"not an experimental artifact")
                with self.assertRaisesRegex(ValueError, "Unexpected experiment"):
                    ted_selection.export(experiment, plan_path, archive)

    def test_primary_mean_weights_corpora_equally_and_rejects_missing_scores(self):
        result = {c: dict(metrics=dict(tetrads=dict(score=v))) for c, v in zip(CORPORA, (0.2, 0.6))}
        self.assertAlmostEqual(ted_selection.recognition_value(result)[0], 0.4)
        del result["swd"]
        with self.assertRaisesRegex(ValueError, "Both"):
            ted_selection.recognition_value(result)
        result["swd"] = dict(metrics=dict(tetrads=dict(score=float("nan"))))
        with self.assertRaisesRegex(ValueError, "finite"):
            ted_selection.recognition_value(result)

    def test_protocol_rejects_an_unfrozen_base_plan(self):
        path = Path("configs/baselines/ted-selection.json")
        plan = ted_selection.load_plan(path)
        with patch.object(
            ted_selection, "read", return_value=dict(plan, base_plan_sha256_lf="changed")
        ):
            with self.assertRaisesRegex(ValueError, "protocol"):
                ted_selection.load_plan(path)

    def test_real_updates_match_control_despite_extra_recognition_and_ties(self):
        audit_path = Path("configs/baselines/ted-selection.json")
        audit = ted_selection.load_plan(audit_path)
        base_path = Path(audit["base_plan"])
        rows = {
            c: [
                dict(feature=(c, 0), tokens=[286, 0, 257, 270, 287], recording=c, partition="train")
            ]
            for c in CORPORA
        }
        data = dict(
            train=rows,
            validation={c: [dict(r, partition="validation") for r in rows[c]] for c in CORPORA},
            features=EventFeatures({c: np.zeros((1, 3, 2), dtype=np.float32) for c in CORPORA}),
            references={c: {} for c in CORPORA},
            metadata={},
            normalization=None,
        )

        def initialize(cfg, device):
            random.seed(cfg["seed"])
            np.random.seed(cfg["seed"])
            torch.manual_seed(cfg["seed"])
            model = TinyTokenModel()
            return model, torch.optim.Adam(model.parameters(), lr=1e-5)

        def monitor(model, *args):
            with torch.no_grad():
                value = float(model.head(model.embedding(torch.tensor([286]))).square().mean())
            return value, {c: value for c in CORPORA}

        def recognize(model, data, family, device, output, max_tokens):
            output.mkdir()
            with mixture.observation(model, device):
                model.eval()
                random.random()
                np.random.rand()
                torch.rand(7)
            result = {
                c: dict(metrics=dict(tetrads=dict(score=v))) for c, v in zip(CORPORA, (0.2, 0.6))
            }
            mixture.btc.write_json(output / "metrics.json", result)
            return result

        with tempfile.TemporaryDirectory() as directory, patch.object(
            mixture, "load_inputs", return_value=data
        ), patch.object(
            mixture, "experiment_identity", side_effect=lambda p, f, a, d, s, e: dict(effective=e)
        ), patch.object(
            mixture.ted, "initialize", side_effect=initialize
        ), patch.object(
            mixture, "monitor", side_effect=monitor
        ), patch.object(
            mixture, "recognize", side_effect=recognize
        ), patch(
            "builtins.print"
        ):
            root = Path(directory)
            control, candidate = root / "control", root / "candidate"
            for stage in ("profile", "train"):
                mixture.run(
                    base_path,
                    "ted",
                    "mixture",
                    control / stage,
                    "cpu",
                    True,
                    stage,
                    control / "profile" if stage == "train" else None,
                )
                ted_selection.run(
                    audit_path,
                    candidate / stage,
                    "cpu",
                    True,
                    stage,
                    candidate / "profile" if stage == "train" else None,
                )
            control_history = mixture.read(control / "train/history.json")
            candidate_history = mixture.read(candidate / "train/history.json")
            for plain, observed in zip(control_history, candidate_history):
                stripped = deepcopy(observed)
                stripped.pop("recognition")
                self.assertEqual(plain, stripped)
            self.assertEqual(
                mixture.torch_state_hash(control / "train/last.pt"),
                mixture.torch_state_hash(candidate / "train/last.pt"),
            )
            verified = ted_selection.verify_mode(candidate, audit_path, "cpu", True)
            self.assertEqual(verified["candidate_update"], 1)
            self.assertEqual(verified["per_corpus_delta_points"], dict(guitarset=0, swd=0))
            self.assertAlmostEqual(verified["candidate_tetrads"], 0.4)
            saved = mixture.read(candidate / "train/run.json")
            self.assertEqual(saved["status"], "complete")
            (candidate / "train/unsealed.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "inventory"):
                ted_selection.verify_mode(candidate, audit_path, "cpu", True)


if __name__ == "__main__":
    unittest.main()
