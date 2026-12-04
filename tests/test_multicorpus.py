"""Source isolation, matched budgets and deterministic mixture continuation."""

from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from acr.data.multicorpus import EventFeatures, frame_inputs
from acr.experiments.baselines import mixture
from test_ted_training import TinyTokenModel


class CorpusMixture(unittest.TestCase):
    def test_export_seals_outputs_and_rejects_native_feature_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / "experiment"
            plan = deepcopy(mixture.load_plan(Path("configs/baselines/mixture.json")))
            reference = {c: {} for c in ("guitarset", "swd")}
            for corpus, spec in plan["sources"].items():
                for family in ("btc", "ted"):
                    cache = root / (corpus + family)
                    cache.mkdir()
                    for name in ("metadata.json", "references.json", "index.json"):
                        (cache / name).write_text("{}")
                    np.save(cache / "features.npy", np.zeros((2, 2)))
                    spec[family + "_cache"] = str(cache)
            for mode in ("smoke", "full"):
                for family in ("btc", "ted"):
                    for arm in mixture.ARMS:
                        for stage in ("profile", "train"):
                            folder = experiment / mode / family / arm / stage
                            folder.mkdir(parents=True)
                            mixture.btc.write_json(
                                folder / "inputs.json", dict(validation_references=reference)
                            )
            archive = root / "results.zip"
            with patch.object(mixture, "load_plan", return_value=plan), patch.object(
                mixture, "compare", return_value=dict(families=dict(btc={}, ted={}))
            ):
                mixture.export(experiment, Path("configs/baselines/mixture.json"), archive)
                with zipfile.ZipFile(archive) as z:
                    import json, hashlib

                    self.assertIsNone(z.testzip())
                    self.assertFalse(any(p.endswith(".npy") for p in z.namelist()))
                    manifest = json.loads(z.read("experiment/export_manifest.json"))
                    self.assertTrue(
                        all(
                            hashlib.sha256(z.read("experiment/" + p)).hexdigest() == sha
                            for p, sha in manifest.items()
                        )
                    )
                np.save(experiment / "full/btc/mixture/train/features.npy", np.zeros((2, 2)))
                with self.assertRaisesRegex(ValueError, "export type"):
                    mixture.export(experiment, Path("configs/baselines/mixture.json"), archive)

    def test_event_recognition_keeps_invalid_targets_but_removes_token_context(self):
        rows = [
            dict(tokens=None, feature=("swd", 0)),
            dict(tokens=[286, 1, 287], feature=("swd", 1)),
        ]
        data = dict(
            validation={c: deepcopy(rows) for c in ("guitarset", "swd")},
            features=None,
            references={c: {} for c in ("guitarset", "swd")},
        )

        def evaluate(model, features, index, refs, device, output, max_tokens):
            self.assertEqual(len(index), 2)
            self.assertTrue(all("tokens" not in r for r in index))
            output.mkdir()
            return dict(validation_crops=len(index))

        with tempfile.TemporaryDirectory() as directory, patch.object(
            mixture, "event_evaluate", side_effect=evaluate
        ):
            mixture.recognize(nn.Linear(2, 1), data, "ted", "cpu", Path(directory) / "out", 512)
        self.assertIn("tokens", data["validation"]["swd"][0])

    def test_source_normalizer_never_uses_validation_or_disallowed_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            roles = dict(train="train", val="validation")
            refs = {rid: dict(duration=1, events=[]) for rid in roles}
            plan = dict(sources={})
            for corpus, center in (("guitarset", 1), ("swd", 10)):
                cache = root / corpus
                cache.mkdir()
                plan["sources"][corpus] = dict(btc_cache=str(cache), btc_config=corpus)
                for rid in roles:
                    x = (
                        np.array([[center - 1, center + 1]], dtype=np.float32)
                        if rid == "train"
                        else np.array([[10000, -10000]], dtype=np.float32)
                    )
                    np.savez(cache / (rid + ".npz"), x=x, y=np.array([1]), times=np.array([0.0]))
            loaded = ({}, refs, dict(recordings=roles))
            with patch("acr.data.multicorpus.read", return_value=dict(data_config="unused")), patch(
                "acr.data.multicorpus.guitar_frames", return_value=loaded
            ), patch("acr.data.multicorpus.swd_cache", return_value=loaded), patch(
                "acr.data.multicorpus.recording_roles", return_value=roles
            ):
                single = frame_inputs(plan, ["guitarset"], False)
                mixed = frame_inputs(plan, ["guitarset", "swd"], False)
            self.assertEqual(single["normalization"]["mean"], 1)
            self.assertEqual(single["normalization"]["std"], 1)
            self.assertEqual(single["normalization"]["train_ids"], ["guitarset/train"])
            self.assertEqual(mixed["normalization"]["mean"], 5.5)
            np.testing.assert_array_equal(single["validation"]["swd"]["val"]["x"], [[9999, -10001]])

            for corpus in ("guitarset", "swd"):
                np.savez(
                    root / corpus / "train.npz",
                    x=np.tile([[0.0, 2.0]], (130, 1)).astype(np.float32),
                    y=np.r_[np.full(108, -100), np.ones(22, dtype=np.int64)],
                    times=np.arange(130) / 10,
                )
            with patch("acr.data.multicorpus.read", return_value=dict(data_config="unused")), patch(
                "acr.data.multicorpus.guitar_frames", return_value=loaded
            ), patch("acr.data.multicorpus.swd_cache", return_value=loaded), patch(
                "acr.data.multicorpus.recording_roles", return_value=roles
            ):
                smoke = frame_inputs(plan, ["guitarset"], True)
            from acr.data.windows import Windows

            self.assertEqual(len(Windows(smoke["train"]["guitarset"], 108, 0)), 1)

    def test_sampler_is_source_balanced_and_has_identical_budget_prefix(self):
        first = mixture.SourceSampler(dict(guitarset=7, swd=3), ["guitarset", "swd"], 19)
        longer = mixture.SourceSampler(dict(guitarset=7, swd=3), ["guitarset", "swd"], 19)
        for _ in range(5):
            a, b = first.draw(16), longer.draw(16)
            self.assertEqual(a, b)
            self.assertEqual(sum(c == "swd" for c, _ in a), 8)
            self.assertTrue(all(i < (7 if c == "guitarset" else 3) for c, i in a))
        with self.assertRaisesRegex(ValueError, "divide equally"):
            first.draw(3)
        self.assertEqual(
            [mixture.learning_rate(1, i, 2000) for i in (1, 1000, 1001, 1500, 1501, 4000)],
            [1, 1, 0.5, 0.5, 0.25, 0.25],
        )

    def test_observation_preserves_rng_mode_and_rejects_state_mutation(self):
        model = nn.Linear(2, 1)
        model.train()
        random.seed(4)
        np.random.seed(4)
        torch.manual_seed(4)
        expected = random.random(), np.random.rand(), torch.rand(1)
        random.seed(4)
        np.random.seed(4)
        torch.manual_seed(4)
        with mixture.observation(model, "cpu"):
            model.eval()
            random.random(), np.random.rand(), torch.rand(8)
        self.assertTrue(model.training)
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        self.assertTrue(torch.equal(torch.rand(1), expected[2]))
        with self.assertRaisesRegex(ValueError, "changed model state"):
            with mixture.observation(model, "cpu"), torch.no_grad():
                model.weight.add_(1)

    def test_real_optimizer_loops_all_arms_match_prefix_and_preserve_artifacts(self):
        plan_path = Path("configs/baselines/mixture.json")
        plan = mixture.load_plan(plan_path)
        song = dict(
            x=np.arange(216, dtype=np.float32).reshape(108, 2) / 100,
            y=np.ones(108, dtype=np.int64),
            times=np.arange(108) / 10,
        )
        arrays = {c: np.zeros((2, 3, 2), dtype=np.float32) for c in ("guitarset", "swd")}
        frame = dict(
            train={c: {c: deepcopy(song)} for c in arrays},
            validation={c: {c: deepcopy(song)} for c in arrays},
            references={c: {} for c in arrays},
            metadata={},
            normalization=dict(mean=0, std=1),
        )
        rows = {
            c: [
                dict(feature=(c, 0), tokens=[286, 0, 257, 270, 287], recording=c, partition="train")
            ]
            for c in arrays
        }
        events = dict(
            frame,
            train=rows,
            validation={c: [dict(r, partition="validation") for r in rows[c]] for c in arrays},
            features=EventFeatures(arrays),
            normalization=None,
        )

        def initialize(cfg, device):
            torch.manual_seed(cfg["seed"])
            model = nn.Conv1d(2, 170, 1) if cfg["model"].get("num_chords") else TinyTokenModel()
            return model, torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

        def monitor(model, *args):
            value = float(next(model.parameters()).detach().mean())
            return value, dict(guitarset=value, swd=value)

        def recognize(model, data, family, device, output, max_tokens):
            output.mkdir()
            result = {
                c: dict(
                    metrics={k: dict(score=0.2) for k in ("root", "majmin", "triads", "tetrads")}
                )
                for c in arrays
            }
            mixture.btc.write_json(output / "metrics.json", result)
            return result

        with tempfile.TemporaryDirectory() as directory, patch.object(
            mixture, "load_inputs", side_effect=lambda p, f, a, s: frame if f == "btc" else events
        ), patch.object(
            mixture,
            "experiment_identity",
            side_effect=lambda p, f, a, d, s, e: dict(family=f, arm=a, effective=e),
        ), patch.object(
            mixture.btc, "initialize", side_effect=initialize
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
            for family in ("btc", "ted"):
                for arm in mixture.ARMS:
                    folder = root / family / arm
                    mixture.run(plan_path, family, arm, folder / "profile", "cpu", True, "profile")
                    mixture.run(
                        plan_path,
                        family,
                        arm,
                        folder / "train",
                        "cpu",
                        True,
                        "train",
                        folder / "profile",
                    )
                    metrics = mixture.read(folder / "train/metrics.json")
                    budget = 4 if arm == "mixture_double" else 2
                    self.assertEqual(metrics["total_updates"], budget)
                    self.assertEqual(
                        sum(v["examples"] for v in metrics["exposure"].values()), budget * 4
                    )
                    if arm in ("guitarset", "swd"):
                        other = "swd" if arm == "guitarset" else "guitarset"
                        self.assertEqual(metrics["exposure"][other]["examples"], 0)
            result = mixture.compare(root, plan_path, "cpu", True)
            self.assertTrue(all(v["mixed_first_budget_exact"] for v in result["families"].values()))
            folder = root / "btc/guitarset/train"
            (folder / "unexpected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "inventory"):
                mixture.compare(root, plan_path, "cpu", True)
