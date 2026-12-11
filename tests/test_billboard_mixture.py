"""Whole-record chroma caches: frozen normalization, crop geometry and missing-tail scoring."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from acr.data import chroma, nnls
from acr.evaluation import btc as frame_evaluation
from acr.training import loop


class BillboardMixtureTests(unittest.TestCase):
    def test_long_recording_full_crops_have_exact_duration_not_float_overshoot(self):
        times = np.arange(12000) * nnls.STEP / nnls.RATE
        duration = 512.0
        reference = dict(
            duration=duration, events=[dict(time=0.0, duration=duration, value="C:maj")]
        )
        rows = chroma.geometry(times, reference)
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["duration"] == 25.6 and row["tokens"] is not None for row in rows))

    def test_weighted_sampling_preserves_legacy_draws_and_new_batch_quotas(self):
        sizes = dict(guitarset=9, swd=7, billboard=20)
        sampler = loop.SourceSampler(sizes, ["guitarset", "swd"], 19)
        expected = dict(guitarset=np.random.default_rng(19), swd=np.random.default_rng(20))
        a = expected["guitarset"].integers(9, size=8)
        b = expected["swd"].integers(7, size=8)
        self.assertEqual(
            sampler.draw(16),
            [(c, int(v)) for pair in zip(a, b) for c, v in zip(("guitarset", "swd"), pair)],
        )
        sampler = loop.SourceSampler(sizes, list(sizes), 19, dict(guitarset=1, swd=1, billboard=2))
        self.assertEqual(
            Counter(c for c, _ in sampler.draw(32)), dict(guitarset=8, swd=8, billboard=16)
        )
        with self.assertRaises(ValueError):
            sampler.draw(3)
        with self.assertRaises(ValueError):
            loop.SourceSampler(sizes, list(sizes), 19, {})

    def test_event_geometry_retains_invalid_targets_and_unobserved_tail(self):
        times = np.arange(10) * nnls.STEP / nnls.RATE
        reference = dict(
            duration=1.0,
            events=[
                dict(time=0.0, duration=0.03, value="C:maj"),
                dict(time=0.03, duration=0.97, value="D:min"),
            ],
        )
        row = chroma.geometry(times, reference)[0]
        self.assertIsNone(row["tokens"])
        self.assertFalse(row["target_eligible"])
        self.assertFalse(row["feature_coverage"])
        self.assertEqual(row["duration"], 1.0)
        self.assertLess(row["observed_duration"], 1.0)
        features = chroma.EventFeatures(
            {"billboard": {"s": (times, np.ones((10, 24), dtype=np.float32))}},
            {"billboard": [dict(row, recording="s")]},
            {"billboard": {"s": reference}},
        )
        x = features[("billboard", 0)]
        self.assertEqual(x.shape, (257, 24))
        self.assertTrue((x[10:] == 0).all())

    def test_frame_tail_is_X_error_and_compact_export_keeps_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            logits = torch.full((170, 2), -10.0)
            logits[1] = 10
            song = dict(
                x=np.ones((2, 24), dtype=np.float32),
                times=np.array([0.0, 0.1]),
                y=np.ones(2, dtype=np.int64),
                coverage_end=0.2,
            )
            reference = dict(duration=1.0, events=[dict(time=0.0, duration=1.0, value="C:maj")])
            with patch.object(frame_evaluation, "predict_frames", return_value=logits):
                measured = frame_evaluation.evaluate(
                    torch.nn.Identity(), {"s": song}, {"s": reference}, output, save_logits=False
                )
            self.assertAlmostEqual(measured["metrics"]["tetrads"]["score"], 0.2)
            with np.load(output / "s.npz") as arrays:
                self.assertNotIn("btc_logits", arrays.files)
                self.assertIn("btc_prediction", arrays.files)
            self.assertTrue((output / "s.lab").read_text().splitlines()[-1].endswith(" X"))

    def test_feature_preparation_resumes_only_sealed_records_and_checks_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = dict(cache_root=directory, tools_root=directory)
            Path(directory, "tools.json").write_text("{}")
            expected = dict(roles={"a": "train", "b": "validation"}, sources={})
            reference = dict(duration=1.0, events=[dict(time=0.0, duration=1.0, value="C:maj")])
            records = [(rid, reference, (np.ones(44100), 44100), rid) for rid in ("a", "b")]
            times = np.arange(22) * nnls.STEP / nnls.RATE
            value = times, np.ones((22, 24), dtype=np.float32)
            with (
                patch.object(chroma, "identity", return_value=expected),
                patch.object(chroma, "records", return_value=iter(records)),
                patch.object(chroma, "extract", side_effect=[value, RuntimeError("interrupted")]),
            ):
                with self.assertRaises(RuntimeError):
                    chroma.prepare(plan, "guitarset", True)
            with (
                patch.object(chroma, "identity", return_value=expected),
                patch.object(chroma, "records", return_value=iter(records)),
                patch.object(chroma, "extract", return_value=value) as extraction,
            ):
                metadata = chroma.prepare(plan, "guitarset", True)
                self.assertEqual(extraction.call_count, 1)
                self.assertEqual(metadata["status"], "complete")
            cache = chroma.cache_path(plan, "guitarset", True)
            (cache / "a.npz").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                chroma.validate(cache, expected)

    def test_scalar_is_fitted_on_control_train_only_and_shared_between_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = dict(cache_root=directory, tools_root=directory)
            Path(directory, "tools.json").write_text("{}")
            times = np.arange(240) * nnls.STEP / nnls.RATE
            duration = float(times[-1]) + nnls.STEP / nnls.RATE
            for corpus, level in zip(chroma.CORPORA, (0.0, 2.0, 10000.0)):
                cache = chroma.cache_path(plan, corpus, False)
                cache.mkdir(parents=True)
                refs, rows = {}, []
                for i, rid in enumerate(("train", "val")):
                    reference = dict(
                        duration=duration, events=[dict(time=0.0, duration=duration, value="C:maj")]
                    )
                    refs[rid] = reference
                    np.savez(
                        cache / (rid + ".npz"),
                        times=times,
                        x=np.full((240, 24), level + i / 2, dtype=np.float32),
                        y=np.ones(240, dtype=np.int64),
                    )
                    rows.append(
                        dict(
                            chroma.geometry(times, reference)[0],
                            recording=rid,
                            partition="train" if i == 0 else "validation",
                        )
                    )
                for name, value in (("references", refs), ("index", rows), ("audio", {})):
                    (cache / (name + ".json")).write_text(json.dumps(value))
            fake = dict(identity=dict(roles=dict(train="train", val="validation")))
            with (
                patch.object(chroma, "identity", return_value={}),
                patch.object(chroma, "validate", return_value=fake),
            ):
                a = chroma.inputs(plan, "btc", "control", False)
                b = chroma.inputs(plan, "btc", "billboard", False)
            self.assertEqual(a["normalization"], b["normalization"])
            self.assertEqual(a["normalization"]["mean"], 1.0)
            self.assertEqual(a["normalization"]["std"], 1.0)
            self.assertTrue(
                all(not rid.startswith("billboard/") for rid in a["normalization"]["train_ids"])
            )


if __name__ == "__main__":
    unittest.main()
