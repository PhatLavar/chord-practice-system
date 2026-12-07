"""Three-source allocation, frozen normalization and complete missing-tail scoring."""

from collections import Counter
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import zipfile
import hashlib

import numpy as np
import torch

from acr.data import chroma, nnls
from acr.data.event_tokens import encode_events
from acr.evaluation import btc as frame_evaluation, ted as event_evaluation
from acr.experiments.baselines import billboard, mixture


class BillboardMixtureTests(unittest.TestCase):
    def test_b13_routes_exactly_four_isolated_training_conditions(self):
        document = json.loads(
            Path("notebooks/baselines/b13_billboard_chroma_fe.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(c["source"])
            for c in document["cells"]
            if "def run_matrix" in "".join(c["source"])
        )
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        launch = Mock()
        scope = dict(
            plan=billboard.load_plan(billboard.PLAN),
            experiment=Path("unused"),
            plan_path=billboard.PLAN,
            sys=__import__("sys"),
            subprocess=Mock(run=launch),
            print=Mock(),
            compare=Mock(),
            write_json=Mock(),
            read=Mock(return_value=dict(elapsed_seconds=0, peak_cuda_bytes=0)),
        )
        exec(compile(tree, "b13-routing", "exec"), scope)
        for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
            launch.reset_mock()
            scope["run_matrix"](mode, device, smoke)
            commands = [call.args[0] for call in launch.call_args_list]
            self.assertEqual(len(commands), 8)
            trained = [c for c in commands if c[c.index("--stage") + 1] == "train"]
            self.assertEqual(
                {(c[c.index("--arm") + 1], c[c.index("--family") + 1]) for c in trained},
                {
                    ("control", "btc"),
                    ("control", "ted"),
                    ("billboard", "btc"),
                    ("billboard", "ted"),
                },
            )
            for command in commands:
                self.assertEqual("--smoke" in command, smoke)
                self.assertEqual("--profile" in command, command in trained)

    def test_export_separates_four_selected_weights_and_seals_review_files(self):
        project = Path.cwd().resolve()
        with tempfile.TemporaryDirectory(prefix="b5-export-test-", dir=project) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(project))
            plan = deepcopy(billboard.load_plan(billboard.PLAN))
            plan["cache_root"] = (root / "cache").relative_to(Path.cwd()).as_posix()
            experiment = root / "experiment"
            for smoke in (False, True):
                for corpus in chroma.CORPORA:
                    cache = chroma.cache_path(plan, corpus, smoke)
                    cache.mkdir(parents=True)
                    for name in ("metadata", "references", "index", "audio"):
                        (cache / (name + ".json")).write_text("{}")
            for arm in plan["arms"]:
                for family in ("btc", "ted"):
                    folder = experiment / "full" / arm / family / "train"
                    folder.mkdir(parents=True)
                    (folder / "best.pt").write_bytes(b"fixture selected weight inventory")
                    (folder / "metrics.json").write_text("{}")
            with (
                patch.object(billboard, "load_plan", return_value=plan),
                patch.object(billboard, "compare", return_value={}),
            ):
                result, weights = billboard.export(experiment, billboard.PLAN, root / "results.zip")
                with zipfile.ZipFile(weights) as archive:
                    self.assertEqual(len(archive.namelist()), 4)
                    self.assertTrue(
                        all("/full/" in n and n.endswith("/best.pt") for n in archive.namelist())
                    )
                with zipfile.ZipFile(result) as archive:
                    self.assertFalse(any(n.endswith(".pt") for n in archive.namelist()))
                    manifest = json.loads(archive.read("experiment/export_manifest.json"))
                    for name, sha in manifest.items():
                        self.assertEqual(
                            hashlib.sha256(archive.read("experiment/" + name)).hexdigest(), sha
                        )
                (experiment / "unexpected.npy").write_bytes(b"not allowed")
                with self.assertRaises(ValueError):
                    billboard.export(experiment, billboard.PLAN, root / "results.zip")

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
        sampler = mixture.SourceSampler(sizes, ["guitarset", "swd"], 19)
        expected = dict(guitarset=np.random.default_rng(19), swd=np.random.default_rng(20))
        a = expected["guitarset"].integers(9, size=8)
        b = expected["swd"].integers(7, size=8)
        self.assertEqual(
            sampler.draw(16),
            [(c, int(v)) for pair in zip(a, b) for c, v in zip(("guitarset", "swd"), pair)],
        )
        sampler = mixture.SourceSampler(
            sizes, list(sizes), 19, dict(guitarset=1, swd=1, billboard=2)
        )
        self.assertEqual(
            Counter(c for c, _ in sampler.draw(32)), dict(guitarset=8, swd=8, billboard=16)
        )
        with self.assertRaises(ValueError):
            sampler.draw(3)
        with self.assertRaises(ValueError):
            mixture.SourceSampler(sizes, list(sizes), 19, {})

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

    def test_event_tail_uses_observed_duration_without_dropping_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokens = encode_events([(0.0, 1)], 0.2, vocabulary_size=289)
            row = dict(
                recording="s",
                partition="validation",
                feature=0,
                crop=0,
                start=0.0,
                duration=1.0,
                observed_duration=0.2,
            )
            refs = {"s": dict(duration=1.0, events=[dict(time=0.0, duration=1.0, value="C:maj")])}
            with patch.object(
                event_evaluation,
                "greedy_tokens",
                return_value=dict(tokens=tokens, forced_stop=False),
            ) as decoding:
                measured = event_evaluation.evaluate(
                    None,
                    {0: np.ones((257, 24), dtype=np.float32)},
                    [row],
                    refs,
                    "cpu",
                    root / "partial",
                )
            self.assertEqual(decoding.call_args.args[2], 0.2)
            self.assertAlmostEqual(measured["metrics"]["tetrads"]["score"], 0.2)
            row["observed_duration"] = 0.0
            with patch.object(
                event_evaluation, "greedy_tokens", side_effect=AssertionError("No observed feature")
            ):
                measured = event_evaluation.evaluate(None, {}, [row], refs, "cpu", root / "absent")
            self.assertEqual(measured["metrics"]["tetrads"]["score"], 0.0)
            self.assertEqual(measured["validation_crops"], 1)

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
