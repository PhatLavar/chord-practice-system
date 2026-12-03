import copy
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from acr.data.event_tokens import encode_events
from acr.evaluation.ted import evaluate, merge_timeline
from acr.training.ted import complete, token_loss, run
from acr.training.btc import finish
from acr.data.guitarset.ted_cache import load_cache
from acr.data.guitarset.cqt import digest


class TinyTokenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(289, 4, padding_idx=288)
        self.head = nn.Linear(4, 289)

    def forward(self, spec_seq, dec_seq):
        return dict(logits=self.head(self.embedding(dec_seq)))


class TEDTraining(unittest.TestCase):
    def test_cache_rejects_changed_mode_missing_or_extra_and_modified_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            np.save(cache / "features.npy", np.zeros((1, 257, 144), dtype=np.float32))
            original = json.dumps([dict(feature=0)])
            (cache / "index.json").write_text(original)
            (cache / "references.json").write_text("{}")
            meta = dict(
                status="complete",
                identity=dict(smoke=False),
                artifact_sha256={p.name: digest(p) for p in cache.iterdir()},
            )
            (cache / "metadata.json").write_text(json.dumps(meta))
            with patch(
                "acr.data.guitarset.ted_cache.cache_identity",
                side_effect=lambda cfg, smoke: dict(smoke=smoke),
            ):
                x, _, _, _ = load_cache(cache, {}, False)
                x._mmap.close()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    load_cache(cache, {}, True)
                (cache / "index.json").write_text(original + " ")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    load_cache(cache, {}, False)
                (cache / "index.json").write_text(original)
                (cache / "extra").write_text("unexpected")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    load_cache(cache, {}, False)
                (cache / "extra").unlink()
                (cache / "index.json").unlink()
                with self.assertRaisesRegex(ValueError, "inventory"):
                    load_cache(cache, {}, False)

    def test_full_mode_selects_earliest_tie_stops_and_reuses_only_complete_stages(self):
        cfg = json.loads(Path("configs/baselines/ted-b1-guitarset.json").read_text())
        cfg["training"].update(max_epochs=4, patience=1)
        rows = [
            dict(partition=part, tokens=[286, 0, 257, 270, 287], feature=i)
            for i, part in enumerate(("train", "validation"))
        ]

        def initialize(*args):
            torch.manual_seed(3)
            model = TinyTokenModel()
            return model, torch.optim.Adam(model.parameters(), lr=1e-5)

        def loss(*args, **kwargs):
            return dict(loss=1.0, tokens=4, updates=1)

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch(
                "acr.training.ted.identity",
                return_value=dict(
                    seed=1,
                    effective=dict(global_batch=32, microbatch=4, max_epochs=4, max_tokens=512),
                ),
            ), patch("acr.training.ted.load_cache", return_value=(None, rows, {}, {})), patch(
                "acr.training.ted.initialize", side_effect=initialize
            ), patch(
                "acr.training.ted.token_loss", side_effect=loss
            ), patch(
                "acr.training.ted.evaluate", return_value=dict(metrics={})
            ) as evaluator:
                run(cfg, folder, folder / "profile", "cpu", False, "profile")
                run(cfg, folder, folder / "train", "cpu", False, "train", folder / "profile")
                metrics = json.loads((folder / "train/metrics.json").read_text())
                self.assertEqual((metrics["best_epoch"], metrics["epochs"]), (1, 2))
                self.assertEqual((metrics["selected_updates"], metrics["total_updates"]), (1, 2))
                self.assertEqual(evaluator.call_args.kwargs["max_tokens"], 512)
                run(cfg, folder, folder / "train", "cpu", False, "train", folder / "profile")
                self.assertEqual(evaluator.call_count, 1)
                profile_path = folder / "profile/run.json"
                original_profile = profile_path.read_bytes()
                changed = json.loads(original_profile)
                changed["elapsed_seconds"] += 1
                profile_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "linkage"):
                    run(cfg, folder, folder / "train", "cpu", False, "train", folder / "profile")
                profile_path.write_bytes(original_profile)
                record = json.loads((folder / "train/run.json").read_text())
                record["status"] = "running"
                (folder / "train/run.json").write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    run(cfg, folder, folder / "train", "cpu", False, "train", folder / "profile")

    def test_notebook_export_rejects_incomplete_and_seals_all_four_stages(self):
        import zipfile
        import hashlib

        notebook = json.loads(Path("notebooks/baselines/b04_ted_guitarset.ipynb").read_text())

        class LocalArchive(ast.NodeTransformer):
            def visit_Constant(self, node):
                if node.value == "/kaggle/working":
                    node.value = str(working)
                return node

        with tempfile.TemporaryDirectory() as directory:
            working = Path(directory)
            experiment = working / "run"
            cache = working / "cache"
            experiment.mkdir()
            cache.mkdir()
            for name in ("metadata.json", "index.json", "references.json"):
                (cache / name).write_text("{}")
            source = compile(
                ast.fix_missing_locations(
                    LocalArchive().visit(ast.parse("".join(notebook["cells"][-1]["source"])))
                ),
                "export",
                "exec",
            )
            scope = dict(
                Path=Path,
                json=json,
                experiment=experiment,
                cache=cache,
                smoke_cache=cache,
                cfg={},
                RUN_TAG="run",
                identity=lambda *a: {},
            )
            with patch("acr.data.guitarset.ted_cache.load_cache"):
                # The cell uses helpers already loaded in the notebook kernel.
                scope["load_cache"] = lambda *a: None
                scope["complete"] = lambda *a: (_ for _ in ()).throw(ValueError("incomplete"))
                with patch("zipfile.ZipFile") as archive:
                    with self.assertRaises(ValueError):
                        exec(source, scope)
                    archive.assert_not_called()
                calls = []
                scope["complete"] = lambda *a: calls.append(a)
                for profile_name, train_name in (
                    ("smoke-profile", "smoke"),
                    ("profile", "screening"),
                ):
                    (experiment / profile_name).mkdir()
                    (experiment / profile_name / "run.json").write_text("{}")
                    (experiment / train_name).mkdir()
                    checksum = hashlib.sha256(b"{}").hexdigest()
                    (experiment / train_name / "metrics.json").write_text(
                        json.dumps(dict(profile_manifest_sha256=checksum))
                    )
                exec(source, scope)
                self.assertEqual([a[-1] for a in calls], ["profile", "train", "profile", "train"])
            with zipfile.ZipFile(working / "run-results.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertTrue(all(not n.endswith((".wav", ".npy")) for n in archive.namelist()))
            manifest = json.loads((experiment / "export_manifest.json").read_text())
            for name, checksum in manifest.items():
                self.assertEqual(
                    hashlib.sha256((experiment / name).read_bytes()).hexdigest(), checksum
                )
            (experiment / "audio.wav").write_bytes(b"do not export")
            with self.assertRaisesRegex(ValueError, "Unexpected experiment"):
                exec(source, scope)

    def test_accumulation_matches_true_variable_token_global_batches_and_partial_tail(self):
        torch.manual_seed(4)
        a = TinyTokenModel()
        b = copy.deepcopy(a)
        rows = [
            dict(
                feature=i,
                tokens=encode_events(
                    [(0.0, 1)] if i % 2 else [(0.0, -100), (1.0, 15)], 2.0, vocabulary_size=289
                ),
            )
            for i in range(7)
        ]
        features = np.zeros((7, 2, 144), dtype=np.float32)
        first = token_loss(a, features, rows, "cpu", 1, torch.optim.SGD(a.parameters(), lr=0.05), 5)
        second = token_loss(
            b, features, rows, "cpu", 5, torch.optim.SGD(b.parameters(), lr=0.05), 5
        )
        self.assertEqual(first["updates"], 2)
        self.assertEqual(first["tokens"], sum(len(r["tokens"]) - 1 for r in rows))
        self.assertAlmostEqual(first["loss"], second["loss"], places=5)
        for left, right in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-6)

    def test_full_timeline_inference_ignores_targets_and_predicted_X_is_an_error(self):
        features = np.zeros((2, 257, 144), dtype=np.float32)
        rows = [
            dict(
                recording="song",
                partition="validation",
                feature=i,
                start=float(i),
                duration=1.0,
                crop=i,
                tokens="never supplied",
            )
            for i in range(2)
        ]
        refs = dict(song=dict(duration=2.0, events=[dict(time=0.0, duration=2.0, value="C:maj")]))
        generated = dict(
            tokens=encode_events([(0.0, -100)], 1.0, vocabulary_size=289), forced_stop=False
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch("acr.evaluation.ted.greedy_tokens", return_value=generated) as decoder:
                result = evaluate(None, features, rows, refs, "cpu", Path(directory) / "out")
            self.assertEqual(decoder.call_count, 2)
            self.assertEqual(result["metrics"]["tetrads"]["score"], 0.0)
            self.assertEqual(result["metrics"]["tetrads"]["eligible_seconds"], 2.0)
            self.assertEqual(result["validation_crops"], 2)
            self.assertEqual(len((Path(directory) / "out/song.lab").read_text().splitlines()), 1)
            self.assertEqual(result["quality_tetrads"]["maj"]["reference_seconds"], 2.0)

    def test_completed_stage_refuses_changed_and_extra_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "result.json").write_text("{}")
            finish(output, dict(identity=dict(seed=1), kind="profile"))
            complete(output, dict(seed=1), "profile")
            (output / "extra").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                complete(output, dict(seed=1), "profile")
            (output / "extra").unlink()
            (output / "result.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                complete(output, dict(seed=1), "profile")

    def test_stitching_rejects_holes(self):
        with self.assertRaises(ValueError):
            merge_timeline([[0, 1], [1.1, 2]], ["C:maj", "C:maj"])

    def test_long_sample_aligned_timeline_snaps_only_roundoff_to_reference_domain(self):
        frames = 2720768
        duration = frames / 22050
        rows = [
            dict(
                recording="long",
                partition="validation",
                feature=i,
                crop=i,
                start=begin / 22050,
                duration=min(564480, frames - begin) / 22050,
                tokens=None,
            )
            for i, begin in enumerate(range(0, frames, 564480))
        ]
        self.assertNotEqual(rows[-1]["start"] + rows[-1]["duration"], duration)
        features = np.zeros((len(rows), 257, 144), dtype=np.float32)
        refs = dict(
            long=dict(duration=duration, events=[dict(time=0.0, duration=duration, value="C:maj")])
        )
        generated = dict(
            tokens=encode_events([(0.0, 1)], 25.6, vocabulary_size=289), forced_stop=False
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "acr.evaluation.ted.greedy_tokens", return_value=generated
        ):
            result = evaluate(None, features, rows, refs, "cpu", Path(directory) / "valid")
            self.assertEqual(result["validation_crops"], len(rows))
            self.assertEqual(result["metrics"]["tetrads"]["score"], 1.0)
            self.assertEqual(result["metrics"]["tetrads"]["eligible_seconds"], duration)
            rows[-1]["duration"] += 0.001
            with self.assertRaisesRegex(ValueError, "complete audio"):
                evaluate(None, features, rows, refs, "cpu", Path(directory) / "invalid")
        intervals, _ = merge_timeline([[0.0, 25.6], [25.60000000000001, 30.0]], ["C:maj", "G:maj"])
        self.assertEqual(intervals[0, 1], intervals[1, 0])


if __name__ == "__main__":
    unittest.main()
