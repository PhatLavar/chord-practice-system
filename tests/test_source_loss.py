"""Check the B19 objective against a whole-batch reference, including padding."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.experiments.baselines import mixture, source_loss, target_policy
from acr.training.ted import batch, token_loss


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(289, 5)
        self.head = nn.Linear(5, 289)

    def forward(self, spec_seq, dec_seq):
        return dict(logits=self.head(self.embedding(dec_seq)))


class SourceLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def setUp(self):
        torch.manual_seed(4)
        self.model = Model()
        self.features = [np.zeros((257, 24), dtype=np.float32) for _ in range(4)]
        sequences = [
            [286, 0, 257, 270, 287],
            [286, 0, 269, 285, 10, 259, 271, 287],
            [286, 0, 269, 284, 287],
            [286, 0, 261, 270, 10, 264, 276, 20, 258, 271, 287],
        ]
        self.rows = [
            dict(feature=i, tokens=t, source="guitarset" if i < 2 else "swd")
            for i, t in enumerate(sequences)
        ]

    def reference(self, model, weighted):
        x, tokens = batch(self.features, self.rows, "cpu")
        logits = model(x, tokens[:, :-1])["logits"]
        losses = F.cross_entropy(
            logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="none", ignore_index=288
        ).reshape(4, -1)
        counts = (tokens[:, 1:] != 288).sum(1)
        ordinary = losses.sum() / counts.sum()
        objective = (
            (0.5 * losses[:2].sum() / counts[:2].sum() + 0.5 * losses[2:].sum() / counts[2:].sum())
            if weighted
            else ordinary
        )
        return ordinary, objective

    def test_weighted_gradients_match_whole_batch_across_microbatches(self):
        manual = copy.deepcopy(self.model)
        ordinary, objective = self.reference(manual, True)
        objective.backward()
        for microbatch in (1, 2, 3, 4):
            model = copy.deepcopy(self.model)
            optimizer = torch.optim.SGD(model.parameters(), lr=0)
            result = token_loss(
                model,
                self.features,
                self.rows,
                "cpu",
                microbatch,
                optimizer,
                4,
                source_weights=dict(guitarset=0.5, swd=0.5),
            )
            self.assertEqual(result["updates"], 1)
            self.assertEqual(result["tokens"], 25)
            self.assertAlmostEqual(result["loss"], float(ordinary.detach()), places=5)
            self.assertAlmostEqual(result["objective"], float(objective.detach()), places=5)
            for a, b in zip(model.parameters(), manual.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)

    def test_default_pooled_loss_and_gradients_remain_unchanged(self):
        manual = copy.deepcopy(self.model)
        ordinary, _ = self.reference(manual, False)
        ordinary.backward()
        model = copy.deepcopy(self.model)
        result = token_loss(
            model, self.features, self.rows, "cpu", 2, torch.optim.SGD(model.parameters(), lr=0), 4
        )
        self.assertNotIn("objective", result)
        self.assertAlmostEqual(result["loss"], float(ordinary.detach()), places=5)
        for a, b in zip(model.parameters(), manual.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)

    def test_missing_source_and_invalid_weights_fail_before_step(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0)
        for weights in (
            {},
            {"guitarset": 1.0},
            {"guitarset": float("nan"), "swd": 0.5},
            {"guitarset": -1.0, "swd": 2.0},
        ):
            with self.assertRaises(ValueError):
                token_loss(
                    self.model,
                    self.features,
                    self.rows,
                    "cpu",
                    2,
                    optimizer,
                    4,
                    source_weights=weights,
                )
        with self.assertRaisesRegex(ValueError, "every weighted source"):
            token_loss(
                self.model,
                self.features,
                self.rows[:2],
                "cpu",
                2,
                optimizer,
                2,
                source_weights=dict(guitarset=0.5, swd=0.5),
            )

    def test_runner_tags_copies_and_keeps_ordinary_loss_separate(self):
        rows = [dict(feature=0, tokens=[286, 0, 257, 270, 287])]
        data = dict(train=dict(guitarset=rows, swd=rows), features=self.features)
        with patch(
            "acr.training.ted.token_loss",
            return_value=dict(loss=3.0, tokens=8, updates=1, objective=2.0),
        ) as loss:
            result = mixture.train_step(
                None,
                None,
                data,
                None,
                "ted",
                [("guitarset", 0), ("swd", 0)],
                "cpu",
                1,
                dict(guitarset=0.5, swd=0.5),
            )
        self.assertNotIn("source", rows[0])
        self.assertEqual([r["source"] for r in loss.call_args.args[2]], ["guitarset", "swd"])
        self.assertEqual(result, dict(loss_sum=24.0, units=8, objective=2.0))

    def test_export_requires_probe_and_fixed_plan(self):
        plan = source_loss.load_plan(source_loss.PLAN)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "probe before export"):
                source_loss.export(root, source_loss.PLAN, root / "results.zip")
            plan["updates"] = 3600
            path = root / "plan.json"
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                source_loss.load_plan(path)

    def test_quality_precision_counts_no_chord_false_positives_and_excludes_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "song.lab").write_text("0 1 C:maj\n1 2 C:maj\n2 3 C:maj\n3 4 X\n")
            ref = dict(
                duration=4,
                events=[
                    dict(time=i, duration=1, value=v)
                    for i, v in enumerate(("C:maj", "N", "X", "C:min"))
                ],
            )
            measured = source_loss.quality_precision(folder, dict(song=ref))
            maj = measured["per_quality"]["maj"]
            self.assertEqual(maj["predicted_seconds"], 3)
            self.assertEqual(maj["scored_seconds"], 2)
            self.assertEqual(maj["unscorable_predicted_seconds"], 1)
            self.assertEqual(maj["precision"], 0.5)
            self.assertAlmostEqual(maj["coverage"], 2 / 3)
            self.assertEqual(measured["predicted_X_seconds"], 1)

    def test_notebook_launches_both_fresh_conditions_with_recipe_preparation(self):
        nb = json.loads(Path("notebooks/baselines/b19_e_source_loss.ipynb").read_text())
        source = "".join(nb["cells"][8]["source"]).split("smoke_summary =")[0]
        from unittest.mock import Mock

        launch = Mock()
        scope = dict(
            experiment=Path("runs/fixture"),
            plan_path=source_loss.PLAN,
            CONDITIONS=source_loss.CONDITIONS,
            subprocess=SimpleNamespace(run=launch),
            sys=SimpleNamespace(executable="python"),
            read=lambda p: dict(elapsed_seconds=0, peak_cuda_bytes=None),
            compare=lambda *args: {},
            write_json=lambda *args: None,
        )
        exec(source, scope)
        scope["run_matrix"]("smoke", "cpu", smoke=True)
        self.assertEqual(launch.call_count, 4)
        for call in launch.call_args_list:
            args = call.args[0]
            self.assertIn("acr.experiments.baselines.source_loss", args)
            self.assertIn("--condition", args)
            self.assertIn("--smoke", args)
            self.assertNotIn("--policy", args)
        prepare = "".join(nb["cells"][6]["source"])
        self.assertIn("str(recipe_path)", prepare)
        self.assertNotIn("str(plan_path)", prepare)

    def test_custom_export_omits_terminal_and_binds_probe_and_selected_weights(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            directory = Path(temporary)
            root, cache = directory / "experiment", directory / "cache"
            cache.mkdir()
            for name in ("metadata.json", "index.json", "references.json", "audio.json"):
                (cache / name).write_text("{}")
            probe = dict(
                selection_sha256_lf=source_loss.load_plan(source_loss.PLAN)[
                    "component_selection_sha256_lf"
                ],
                models={},
            )
            for condition in source_loss.CONDITIONS:
                train = root / "full" / condition / "train"
                train.mkdir(parents=True)
                (train / "best.pt").write_bytes(b"selected")
                (train / "last.pt").write_bytes(b"terminal")
                probe["models"][condition] = dict(
                    checkpoint_sha256=hashlib.sha256(b"selected").hexdigest()
                )
            (root / "matched-components.json").write_text(json.dumps(probe))
            with patch.object(
                source_loss, "compare", return_value=dict(fixture=True)
            ), patch.object(
                target_policy.data, "cache_path", return_value=cache.relative_to(Path.cwd())
            ):
                archives = source_loss.export(root, source_loss.PLAN, directory / "results.zip")
            with zipfile.ZipFile(archives[0]) as z:
                self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))
                self.assertIn("experiment/matched-components.json", z.namelist())
                manifest = json.loads(z.read("experiment/export_manifest.json"))
                for name, sha in manifest.items():
                    self.assertEqual(hashlib.sha256(z.read("experiment/" + name)).hexdigest(), sha)
            with zipfile.ZipFile(archives[1]) as z:
                self.assertEqual(
                    set(z.namelist()),
                    {f"experiment/full/{c}/train/best.pt" for c in source_loss.CONDITIONS},
                )


if __name__ == "__main__":
    unittest.main()
