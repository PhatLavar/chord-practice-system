import copy
import ast
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from acr.training.ted import load_settings, milestone, token_loss, state_hash, run
from test_ted_training import TinyTokenModel


class TEDBudget(unittest.TestCase):
    def test_actual_notebook_reports_missing_or_matched_epoch100_control(self):
        notebook = json.loads(Path("notebooks/baselines/b05_ted_budget300.ipynb").read_text())
        control = json.loads(Path("reports/baselines/b1-ted-guitarset/control100.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "run"
            cache = Path(directory) / "cache"
            (experiment / "screening").mkdir(parents=True)
            cache.mkdir()
            (experiment / "screening/metrics.json").write_text(json.dumps(control["metrics"]))
            scope = dict(
                Path=Path,
                json=json,
                experiment=experiment,
                cache=cache,
                run_stage=lambda *a, **k: None,
            )
            with patch("builtins.print"):
                exec("".join(notebook["cells"][8]["source"]), scope)
            report = json.loads((experiment / "budget-comparison.json").read_text())
            self.assertEqual(report["status"], "epoch100_not_reached")
            (experiment / "screening/milestones/epoch100").mkdir(parents=True)
            (experiment / "screening/milestones/epoch100/metrics.json").write_text(
                json.dumps(
                    dict(
                        validation=control["metrics"],
                        state_sha256=control["metrics"]["selected_state_sha256"],
                    )
                )
            )
            (experiment / "screening/run.json").write_text(json.dumps(control))
            (experiment / "screening/history.json").write_text(json.dumps(control["history"]))
            (cache / "metadata.json").write_text(
                json.dumps(
                    dict(artifact_sha256=dict(**{"features.npy": control["feature_sha256"]}))
                )
            )
            with patch("builtins.print"):
                exec("".join(notebook["cells"][8]["source"]), scope)
            report = json.loads((experiment / "budget-comparison.json").read_text())
            self.assertEqual(report["status"], "epoch100_reached")
            self.assertTrue(report["runtime_matches"] and report["feature_bytes_match"])
            self.assertTrue(report["initial_weights_match"] and report["epoch100_state_match"])
            self.assertEqual(report["maximum_first100_validation_ce_difference"], 0.0)

    def test_budget_export_requires_comparison_and_includes_it_in_real_zip(self):
        import hashlib, zipfile

        notebook = json.loads(Path("notebooks/baselines/b05_ted_budget300.ipynb").read_text())
        with tempfile.TemporaryDirectory() as directory:
            working = Path(directory)
            experiment = working / "run"
            cache = working / "cache"
            experiment.mkdir()
            cache.mkdir()

            class Local(ast.NodeTransformer):
                def visit_Constant(self, node):
                    if node.value == "/kaggle/working":
                        node.value = str(working)
                    return node

            source = compile(
                ast.fix_missing_locations(
                    Local().visit(ast.parse("".join(notebook["cells"][-1]["source"])))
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
                load_cache=lambda *a: None,
                complete=lambda *a: None,
            )
            with patch("zipfile.ZipFile") as archive:
                with self.assertRaisesRegex(ValueError, "budget comparison"):
                    exec(source, scope)
                archive.assert_not_called()
            (experiment / "budget-comparison.json").write_text("{}")
            for name in ("metadata.json", "index.json", "references.json"):
                (cache / name).write_text("{}")
            for profile, train in (("smoke-profile", "smoke"), ("profile", "screening")):
                (experiment / profile).mkdir()
                (experiment / train).mkdir()
                (experiment / profile / "run.json").write_text("{}")
                (experiment / train / "metrics.json").write_text(
                    json.dumps(dict(profile_manifest_sha256=hashlib.sha256(b"{}").hexdigest()))
                )
            with patch("builtins.print"):
                exec(source, scope)
            with zipfile.ZipFile(working / "run-results.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("run/budget-comparison.json", archive.namelist())

    def test_milestones_do_not_select_checkpoint_and_unreached_epochs_are_explicit(self):
        cfg = json.loads(Path("configs/baselines/ted-b11-budget300.json").read_text())
        cfg["training"]["patience"] = 1
        rows = [
            dict(partition=p, tokens=[286, 0, 257, 270, 287], feature=i)
            for i, p in enumerate(("train", "validation"))
        ]
        losses = iter([2.0, 1.0, 1.0, 1.0])

        def loss(*args, **kwargs):
            training = len(args) > 5 and args[5] is not None
            return dict(loss=1.0 if training else next(losses), tokens=4, updates=int(training))

        def initialize(*args):
            torch.manual_seed(2)
            model = TinyTokenModel()
            return model, torch.optim.Adam(model.parameters(), lr=1e-5)

        effective = dict(
            global_batch=32, microbatch=4, max_epochs=3, max_tokens=512, milestone_epochs=[1, 4]
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch("acr.training.ted.identity", return_value=dict(effective=effective)), patch(
                "acr.training.ted.load_cache", return_value=(None, rows, {}, {})
            ), patch("acr.training.ted.initialize", side_effect=initialize), patch(
                "acr.training.ted.token_loss", side_effect=loss
            ), patch(
                "acr.training.ted.evaluate", return_value=dict(metrics=dict(tetrads=0.1))
            ), patch(
                "acr.training.ted.milestone",
                return_value=dict(
                    epoch=1, elapsed_seconds=2.0, validation=dict(metrics=dict(tetrads=0.99))
                ),
            ) as monitor:
                run(cfg, folder, folder / "profile", "cpu", False, "profile")
                run(cfg, folder, folder / "train", "cpu", False, "train", folder / "profile")
                metrics = json.loads((folder / "train/metrics.json").read_text())
                self.assertEqual(metrics["best_epoch"], 2)
                self.assertEqual(metrics["epochs"], 3)
                self.assertEqual(metrics["milestone_epochs_reached"], [1])
                self.assertEqual(metrics["milestone_epochs_unreached"], [4])
                self.assertEqual(monitor.call_count, 1)
                self.assertEqual(metrics["milestone_monitor_seconds"], 2.0)

    def test_budget_config_rejects_undeclared_recipe_changes(self):
        config = Path("configs/baselines/ted-b11-budget300.json")
        cfg = load_settings(config)
        self.assertEqual(cfg["diagnostics"]["epochs"], [100, 200, 300])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for change in ("seed", "lr", "milestones"):
                altered = copy.deepcopy(cfg)
                if change == "seed":
                    altered["seed"] += 1
                elif change == "lr":
                    altered["training"]["learning_rate"] *= 2
                else:
                    altered["diagnostics"]["epochs"] = [50, 100]
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, "only epoch cap"):
                    load_settings(path)
        original_read = Path.read_text

        def changed_baseline(path, *args, **kwargs):
            text = original_read(path, *args, **kwargs)
            if path.as_posix() == "configs/baselines/ted-b1-guitarset.json":
                altered = json.loads(text)
                altered["seed"] += 1
                return json.dumps(altered)
            return text

        with patch.object(Path, "read_text", changed_baseline):
            with self.assertRaisesRegex(ValueError, "verified 100-epoch control"):
                load_settings(config)

    def test_monitor_preserves_mode_rng_and_subsequent_stochastic_training_updates(self):
        class Stochastic(TinyTokenModel):
            def forward(self, spec_seq, dec_seq):
                logits = super().forward(spec_seq, dec_seq)["logits"]
                return dict(logits=torch.nn.functional.dropout(logits, 0.2, self.training))

        random.seed(3)
        np.random.seed(3)
        torch.manual_seed(3)
        model = Stochastic()
        control = copy.deepcopy(model)
        features = np.zeros((2, 257, 144), dtype=np.float32)
        rows = [dict(feature=i, tokens=[286, 0, 257, 270, 287]) for i in range(2)]
        effective = dict(microbatch=2, max_tokens=8)

        def consume_rng(*args, **kwargs):
            random.random()
            np.random.rand()
            torch.rand(9)
            return dict(metrics={})

        before = state_hash(model)
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        with tempfile.TemporaryDirectory() as directory:
            with patch("acr.training.ted.evaluate", side_effect=consume_rng):
                observed = milestone(
                    model,
                    features,
                    rows,
                    rows,
                    {},
                    "cpu",
                    Path(directory) / "epoch1",
                    1,
                    1,
                    effective,
                )
            self.assertTrue(model.training)
            self.assertEqual(state_hash(model), before)
            self.assertEqual(random.getstate(), rng[0])
            np.testing.assert_equal(np.random.get_state()[1], rng[1][1])
            torch.testing.assert_close(torch.get_rng_state(), rng[2])
            self.assertEqual(observed["epoch"], 1)
            saved = torch.load(Path(directory) / "epoch1/model.pt", weights_only=True)
            self.assertEqual(saved["updates"], 1)
        token_loss(model, features, rows, "cpu", 1, torch.optim.SGD(model.parameters(), lr=0.01), 2)
        torch.set_rng_state(rng[2])
        token_loss(
            control, features, rows, "cpu", 1, torch.optim.SGD(control.parameters(), lr=0.01), 2
        )
        self.assertEqual(state_hash(model), state_hash(control))

    def test_monitor_restores_rng_and_mode_on_failure(self):
        model = TinyTokenModel()
        model.eval()
        rng = torch.get_rng_state()

        def fail(*args, **kwargs):
            torch.rand(5)
            raise ValueError("diagnostic failed")

        with tempfile.TemporaryDirectory() as directory:
            with patch("acr.training.ted.token_loss", side_effect=fail):
                with self.assertRaisesRegex(ValueError, "diagnostic failed"):
                    milestone(
                        model,
                        None,
                        [],
                        [],
                        {},
                        "cpu",
                        Path(directory) / "epoch1",
                        1,
                        1,
                        dict(microbatch=2, max_tokens=8),
                    )
        self.assertFalse(model.training)
        torch.testing.assert_close(torch.get_rng_state(), rng)


if __name__ == "__main__":
    unittest.main()
