"""Train-only source normalization, source sampling and side-effect-free observation."""

from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from acr.data.multicorpus import frame_inputs
from acr.training import loop


class CorpusMixture(unittest.TestCase):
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
            with (
                patch("acr.data.multicorpus.read", return_value=dict(data_config="unused")),
                patch("acr.data.multicorpus.guitar_frames", return_value=loaded),
                patch("acr.data.multicorpus.swd_cache", return_value=loaded),
                patch("acr.data.multicorpus.recording_roles", return_value=roles),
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
            with (
                patch("acr.data.multicorpus.read", return_value=dict(data_config="unused")),
                patch("acr.data.multicorpus.guitar_frames", return_value=loaded),
                patch("acr.data.multicorpus.swd_cache", return_value=loaded),
                patch("acr.data.multicorpus.recording_roles", return_value=roles),
            ):
                smoke = frame_inputs(plan, ["guitarset"], True)
            from acr.data.windows import Windows

            self.assertEqual(len(Windows(smoke["train"]["guitarset"], 108, 0)), 1)

    def test_sampler_is_source_balanced_and_has_identical_budget_prefix(self):
        first = loop.SourceSampler(dict(guitarset=7, swd=3), ["guitarset", "swd"], 19)
        longer = loop.SourceSampler(dict(guitarset=7, swd=3), ["guitarset", "swd"], 19)
        for _ in range(5):
            a, b = first.draw(16), longer.draw(16)
            self.assertEqual(a, b)
            self.assertEqual(sum(c == "swd" for c, _ in a), 8)
            self.assertTrue(all(i < (7 if c == "guitarset" else 3) for c, i in a))
        with self.assertRaisesRegex(ValueError, "divide equally"):
            first.draw(3)
        self.assertEqual(
            [loop.learning_rate(1, i, 2000) for i in (1, 1000, 1001, 1500, 1501, 4000)],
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
        with loop.observation(model, "cpu"):
            model.eval()
            random.random(), np.random.rand(), torch.rand(8)
        self.assertTrue(model.training)
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        self.assertTrue(torch.equal(torch.rand(1), expected[2]))
        with self.assertRaisesRegex(ValueError, "changed model state"):
            with loop.observation(model, "cpu"), torch.no_grad():
                model.weight.add_(1)
