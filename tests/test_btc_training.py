import copy
import ast
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.evaluation.btc import evaluate
from acr.models.btc import btc_symbols, project_to_btc
from acr.training.btc import (
    ValidationPolicy,
    finish,
    load_settings,
    optimizer_step,
    validate_complete,
    write_json,
    train,
)


class BTCTraining(unittest.TestCase):
    def test_batch16_config_changes_only_batch_and_monitoring_metadata(self):
        baseline = load_settings(Path("configs/baselines/btc-b1-guitarset.json"))
        candidate = load_settings(Path("configs/baselines/btc-b11-guitarset-batch16.json"))
        expected = copy.deepcopy(baseline)
        expected["training"]["global_batch"] = 16
        expected["track_training_metrics"] = True
        expected["protocol"] = "btc-guitarset-player-batch16-v1"
        self.assertEqual(candidate, expected)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            write_json(path, dict(candidate, track_training_metrics="yes"))
            with self.assertRaisesRegex(ValueError, "boolean track_training_metrics"):
                load_settings(path)

    def test_train_monitoring_preserves_learning_trajectory_and_rng(self):
        features = np.linspace(-1, 1, 216 * 144, dtype=np.float32).reshape(216, 144)
        song = dict(x=features, times=np.arange(216) * 0.1, y=np.ones(216, dtype=np.int64))
        training = {name: song for name in ("train-a", "train-b")}
        validation = {"validation": song}
        references = {
            name: dict(duration=21.6, events=[dict(time=0.0, duration=21.6, value="C:maj")])
            for name in (*training, *validation)
        }
        cfg = load_settings(Path("configs/baselines/btc-b11-guitarset-batch16.json"))
        outcomes = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for monitor in (False, True):
                config = root / f"config-{monitor}.json"
                output = root / str(monitor)
                write_json(config, dict(cfg, track_training_metrics=monitor))
                with (
                    patch(
                        "acr.training.btc.inputs",
                        return_value=(training, validation, references, {}),
                    ),
                    patch("acr.training.btc.identity", return_value={}),
                    patch("builtins.print"),
                    patch(
                        "acr.training.btc.BTCFrame",
                        side_effect=lambda _: nn.Sequential(
                            nn.Conv1d(144, 170, 1), nn.Dropout(0.3)
                        ),
                    ),
                ):
                    train(root / "cache", config, output, "cpu", smoke=True)

                outcomes.append(
                    dict(
                        checkpoint=torch.load(output / "best.pt", weights_only=True),
                        history=json.loads((output / "history.json").read_text()),
                        metrics=json.loads((output / "metrics.json").read_text()),
                        torch_rng=torch.get_rng_state().clone(),
                        numpy_rng=np.random.get_state(),
                        python_rng=random.getstate(),
                    )
                )
                self.assertEqual((output / "training_metrics.json").exists(), monitor)
                if monitor:
                    fitted = json.loads((output / "training_metrics.json").read_text())
                    self.assertEqual(fitted["evaluation_partition"], "training_subset_smoke")
                    self.assertEqual(fitted["best_epoch"], outcomes[-1]["checkpoint"]["epoch"])
                    self.assertEqual(
                        fitted["optimizer_updates"], outcomes[-1]["checkpoint"]["optimizer_updates"]
                    )
                    self.assertIn(
                        "training_metrics.json",
                        json.loads((output / "run.json").read_text())["artifact_sha256"],
                    )

        control, monitored = outcomes
        for first, second in zip(control["history"], monitored["history"]):
            self.assertNotIn("training", first)
            self.assertIn("training", second)
            self.assertGreaterEqual(second["training_evaluation_seconds"], 0)
            self.assertEqual(
                first,
                {
                    key: value
                    for key, value in second.items()
                    if key not in ("training", "training_evaluation_seconds")
                },
            )
        self.assertEqual(control["checkpoint"]["epoch"], monitored["checkpoint"]["epoch"])
        for name, value in control["checkpoint"]["state_dict"].items():
            torch.testing.assert_close(
                value, monitored["checkpoint"]["state_dict"][name], rtol=0, atol=0
            )
        torch.testing.assert_close(control["torch_rng"], monitored["torch_rng"], rtol=0, atol=0)
        np.testing.assert_equal(control["numpy_rng"], monitored["numpy_rng"])
        self.assertEqual(control["python_rng"], monitored["python_rng"])

    def test_accumulated_update_matches_global_valid_frame_loss(self):
        torch.manual_seed(7)
        model = nn.Conv1d(2, 170, 1).double()
        reference = copy.deepcopy(model)
        x = torch.randn(5, 2, 3, dtype=torch.float64)
        labels = torch.tensor(
            [[1, 2, 3], [0, -100, -100], [5, 6, -100], [-100, -100, -100], [168, 0, -100]]
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        expected = F.cross_entropy(reference(x), project_to_btc(labels), ignore_index=-100)
        expected.backward()
        expected_optimizer.step()

        result = optimizer_step(model, optimizer, x, labels, microbatch=2)
        self.assertEqual(result["scored_frames"], 8)
        self.assertEqual(result["windows"], 5)
        self.assertEqual(result["microbatches"], 3)
        self.assertAlmostEqual(result["loss"], float(expected.detach()), places=12)
        for actual, wanted in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, wanted, rtol=1e-12, atol=1e-12)

    def test_all_ignored_global_batch_does_not_update(self):
        model = nn.Conv1d(2, 170, 1)
        original = copy.deepcopy(model.state_dict())
        with self.assertRaisesRegex(ValueError, "no supervised"):
            optimizer_step(
                model,
                torch.optim.Adam(model.parameters()),
                torch.ones(2, 2, 3),
                torch.full((2, 3), -100),
                1,
            )
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name])

    def test_checkpoint_ties_stagnation_and_lr_decline(self):
        optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.0001)
        policy = ValidationPolicy(patience=2, decay=0.95, min_lr=0.000096)
        self.assertEqual(policy.update(0.5, 1, optimizer), dict(improved=True, stop=False))
        self.assertEqual(policy.update(0.5, 2, optimizer), dict(improved=False, stop=False))
        self.assertEqual(policy.best_epoch, 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0001)
        self.assertEqual(policy.update(0.4, 3, optimizer), dict(improved=False, stop=True))
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.000096)
        self.assertTrue(policy.update(0.6, 4, optimizer)["improved"])
        self.assertEqual(policy.stale, 0)
        for value in (None, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                policy.update(value, 5, optimizer)

    def test_timeline_duration_pooling_and_unknown_export(self):
        self.assertEqual(btc_symbols(torch.tensor([1, 0, 168, 169])), ["C:maj", "C:min", "X", "N"])
        songs = {
            name: dict(
                x=np.zeros((1, 144), dtype=np.float32), times=np.array([0.0]), y=np.array([1])
            )
            for name in ("long", "short")
        }
        references = {
            name: dict(duration=duration, events=[dict(time=0.0, duration=duration, value="C:maj")])
            for name, duration in (("long", 9.0), ("short", 1.0))
        }
        logits = []
        for prediction in (1, 168):
            item = torch.full((170, 1), -20.0)
            item[prediction] = 20
            logits.append(item)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("acr.evaluation.btc.predict_frames", side_effect=logits):
                result = evaluate(nn.Linear(1, 1), songs, references, output)
            for value in result["metrics"].values():
                self.assertEqual(value["eligible_seconds"], 10)
                self.assertEqual(value["score"], 0.9)
            self.assertEqual(result["supported_oracle_event_accuracy"], 0.5)
            self.assertEqual(result["unknown_supported_event_predictions"], 1)
            self.assertEqual((output / "short.lab").read_text().strip(), "0 1 X")
            with np.load(output / "short.npz") as saved:
                self.assertEqual(saved["btc_prediction"].tolist(), [168])
                self.assertEqual(saved["reference"].tolist(), [1])
                self.assertEqual(saved["prediction"].tolist(), [-100])

    def test_supported_interval_without_frame_is_counted(self):
        song = dict(
            x=np.zeros((2, 144), dtype=np.float32),
            times=np.array([0.0, 0.1]),
            y=np.array([1, -100]),
        )
        reference = dict(
            duration=0.2,
            events=[
                dict(time=0.0, duration=0.02, value="C:maj"),
                dict(time=0.02, duration=0.01, value="D:maj"),
            ],
        )
        logits = torch.zeros(170, 2)
        logits[1] = 10
        with patch("acr.evaluation.btc.predict_frames", return_value=logits):
            result = evaluate(nn.Linear(1, 1), {"song": song}, {"song": reference})
        self.assertEqual(result["supported_reference_events"], 2)
        self.assertEqual(result["scored_supported_events"], 1)
        self.assertEqual(result["supported_events_without_frames"], 1)

    def test_complete_profile_guard_rejects_changes_and_damage(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            identity = dict(config={"microbatch": 16}, source="revision", device="cuda")
            write_json(output / "profile.json", {"status": "passed"})
            finish(output, dict(identity=identity, kind="profile"))
            self.assertEqual(validate_complete(output, identity, "profile")["status"], "complete")
            with self.assertRaises(ValueError):
                validate_complete(output, dict(identity, device="cpu"), "profile")
            with self.assertRaises(ValueError):
                validate_complete(output, identity, "training")
            write_json(output / "profile.json", {"status": "changed"})
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                validate_complete(output, identity, "profile")

    def test_full_screening_requires_profile_before_initialization(self):
        with patch("acr.training.btc.inputs", return_value=({}, {}, {}, {})):
            with patch("acr.training.btc.identity", return_value={}):
                with patch("acr.training.btc.initialize") as initialize:
                    with self.assertRaisesRegex(ValueError, "requires a matching"):
                        train(
                            Path("unused"),
                            Path("configs/baselines/btc-b1-guitarset.json"),
                            Path("unused-output"),
                            "cpu",
                        )
                    initialize.assert_not_called()

    def test_profile_weights_cannot_replace_fresh_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile"
            profile.mkdir()
            write_json(
                profile / "profile.json",
                dict(status="passed", initial_state_sha256="before-update"),
            )
            with (
                patch("acr.training.btc.inputs", return_value=({}, {}, {}, {})),
                patch("acr.training.btc.identity", return_value={}),
                patch("acr.training.btc.validate_complete"),
                patch("acr.training.btc.initialize", return_value=(nn.Linear(1, 1), None)),
                patch("acr.training.btc.state_hash", return_value="profile-trained-weights"),
            ):
                with self.assertRaisesRegex(ValueError, "Fresh initialization differs"):
                    train(
                        root / "cache",
                        Path("configs/baselines/btc-b1-guitarset.json"),
                        root / "run",
                        "cpu",
                        profile_path=profile,
                    )

    def test_notebook_passes_profile_and_separates_smoke_from_screening(self):
        for name in ("b01_btc_guitarset.ipynb", "b02_btc_guitarset_batch16.ipynb"):
            with self.subTest(notebook=name):
                self.check_notebook(Path("notebooks/baselines") / name)

    def test_batch16_notebook_comparison_keeps_selected_and_total_budgets_distinct(self):
        notebook = json.loads(
            Path("notebooks/baselines/b02_btc_guitarset_batch16.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "control_archive_sha256" in "".join(cell["source"])
        )
        control = json.loads(
            Path("reports/baselines/b1-btc-guitarset/verification.json").read_text()
        )
        result = copy.deepcopy(control["metrics"])
        result["optimizer_updates"] = 94
        for values in result["metrics"].values():
            values["score"] += 0.01
        fitted = dict(
            optimizer_updates=47,
            elapsed_seconds=0.2,
            metrics={name: dict(score=0.5) for name in result["metrics"]},
        )
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            (experiment / "screening").mkdir()
            write_json(
                experiment / "screening/run.json",
                dict(
                    identity=dict(control["environment"], git_revision="fixture-candidate"),
                    initial_state_sha256=control["profile"]["initial_state_sha256"],
                ),
            )
            scope = dict(
                Path=Path,
                json=json,
                experiment=experiment,
                result=result,
                fitted=fitted,
                history=[dict(training_windows=740, training_evaluation_seconds=1.0)],
            )
            with patch("builtins.print"):
                exec(compile(source, "b11-comparison-fixture", "exec"), scope)
            report = json.loads((experiment / "comparison.json").read_text())
        self.assertEqual(report["candidate_selected_updates"], 47)
        self.assertEqual(report["candidate_total_updates"], 94)
        self.assertEqual(report["candidate_total_window_presentations"], 740)
        self.assertAlmostEqual(report["candidate_train_monitor_seconds"], 1.2)
        self.assertTrue(report["initial_weights_match_control"])
        self.assertTrue(all(report["environment_matches_control"].values()))
        for values in report["metrics"].values():
            self.assertAlmostEqual(values["delta_percentage_points"], 1.0)
            self.assertEqual(values["batch16_selected_train"], 0.5)

    def check_notebook(self, path):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        stages = [
            node.args[0].value
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            for node in ast.walk(ast.parse("".join(cell["source"])))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_btc"
        ]
        self.assertEqual(stages, ["smoke", "profile", "screening"])
        source = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "def run_btc" in "".join(cell["source"])
        )
        definition = next(
            node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
        )
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scope = dict(
                experiment=root,
                cfg={},
                config_path=root / "config.json",
                sys=SimpleNamespace(executable="python"),
                subprocess=SimpleNamespace(run=lambda command, check: calls.append(command)),
                identity=lambda *args: {},
                validate_complete=lambda *args: None,
            )
            exec(
                compile(ast.Module(body=[definition], type_ignores=[]), "notebook-helper", "exec"),
                scope,
            )
            launch = scope["run_btc"]
            launch("smoke", root / "small-cache", "cpu", smoke=True)
            launch("profile", root / "full-cache", "cuda", profile_only=True)
            launch("screening", root / "full-cache", "cuda", profile=root / "profile")

            self.assertIn("--smoke", calls[0])
            self.assertIn("--profile-only", calls[1])
            self.assertNotIn("--smoke", calls[2])
            self.assertEqual(calls[2][calls[2].index("--profile") + 1], str(root / "profile"))
            self.assertTrue(
                all(command[:3] == ["python", "-m", "acr.training.btc"] for command in calls)
            )


if __name__ == "__main__":
    unittest.main()
