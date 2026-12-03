import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from acr.experiments.baselines import btc_repeat
from acr.training.btc import finish, validate_complete, write_json


class BTCRepeat(unittest.TestCase):
    def test_paired_statistics_and_incomplete_or_invalid_rows(self):
        rows = []
        for seed, baseline, candidate in ((20, 0.4, 0.45), (21, 0.6, 0.7)):
            for method, value in (("batch128", baseline), ("batch16", candidate)):
                rows.append(
                    dict(method=method, seed=seed, **{name: value for name in btc_repeat.METRICS})
                )
        result = btc_repeat.aggregate(rows)
        self.assertEqual(result["seeds"], [20, 21])
        self.assertAlmostEqual(result["methods"]["batch128"]["tetrads"]["mean"], 0.5)
        self.assertAlmostEqual(
            result["methods"]["batch16"]["tetrads"]["sample_std"], math.sqrt(0.03125)
        )
        self.assertAlmostEqual(result["paired_delta"]["tetrads"]["mean"], 0.075)
        self.assertAlmostEqual(result["paired_delta"]["tetrads"]["sample_std"], math.sqrt(0.00125))
        self.assertEqual(result["paired_delta"]["tetrads"]["positive_seeds"], 2)
        for invalid in (
            [],
            rows[:-1],
            [*rows, rows[0]],
            [dict(rows[0], root=float("nan")), *rows[1:]],
            [dict(rows[0], root=True), *rows[1:]],
        ):
            with self.subTest(rows=invalid):
                with self.assertRaises(ValueError):
                    btc_repeat.aggregate(invalid)

    def test_plan_rejects_reused_seeds_and_undeclared_recipe_changes(self):
        plan = json.loads(Path("configs/baselines/btc-b12-seeds.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            for seeds in ([], [20261119], [True], [20, 20], [-1], [2**32]):
                write_json(path, dict(plan, seeds=seeds))
                with self.assertRaises(ValueError):
                    btc_repeat.load_plan(path)
            cfg = json.loads(Path(plan["batch16_config"]).read_text())
            cfg["training"]["learning_rate"] *= 2
            config = Path(directory) / "changed.json"
            write_json(config, cfg)
            write_json(path, dict(plan, batch16_config=str(config)))
            with self.assertRaisesRegex(ValueError, "differ only"):
                btc_repeat.load_plan(path)

    def test_four_jobs_historical_split_reuse_and_partial_stage_rejection(self):
        plan_path = Path("configs/baselines/btc-b12-seeds.json")
        calls = []

        def fixture_identity(cfg, cache, device, smoke):
            return dict(config=cfg, cache=str(cache), device=device, smoke=smoke, source="fixture")

        def launch(command, check):
            self.assertTrue(check)
            self.assertEqual(command[1:3], ["-m", "acr.training.btc"])
            calls.append(command)
            config = json.loads(Path(command[command.index("--config") + 1]).read_text())
            cache = Path(command[command.index("--cache") + 1])
            device = command[command.index("--device") + 1]
            smoke = "--smoke" in command
            output = Path(command[command.index("--output") + 1])
            expected = fixture_identity(config, cache, device, smoke)
            output.mkdir(parents=True)
            record = dict(identity=expected, initial_state_sha256=f"seed-{config['seed']}")
            if "--profile-only" in command:
                write_json(output / "profile.json", dict(status="passed"))
                record["kind"] = "profile"
            else:
                profile = Path(command[command.index("--profile") + 1])
                validate_complete(profile, expected, "profile")
                value = 0.4 + 0.1 * (config["seed"] - 20261120)
                if config["training"]["global_batch"] == 16:
                    value += 0.05
                metrics = dict(
                    seed=config["seed"],
                    smoke=smoke,
                    evaluation_partition="validation_subset_smoke" if smoke else "validation",
                    metrics={name: dict(score=value) for name in btc_repeat.METRICS[:-1]},
                    supported_oracle_event_accuracy=value,
                    best_epoch=2,
                    optimizer_updates=4,
                )
                write_json(output / "metrics.json", metrics)
                write_json(
                    output / "history.json",
                    [
                        dict(epoch=1, optimizer_updates=2, training_windows=4),
                        dict(epoch=2, optimizer_updates=4, training_windows=4),
                    ],
                )
                (output / "best.pt").write_bytes(b"fixture-checkpoint-not-loaded")
                record["kind"] = "training"
            finish(output, record)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "group"
            with (
                patch.object(btc_repeat, "inputs", return_value=({}, {}, {}, {})),
                patch.object(btc_repeat, "identity", side_effect=fixture_identity),
                patch.object(btc_repeat.subprocess, "run", side_effect=launch),
                patch("builtins.print"),
            ):
                summary = btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu")
                self.assertEqual(len(calls), 8)
                self.assertEqual(sum("--profile-only" in command for command in calls), 4)
                self.assertEqual(summary["additional_only"]["seeds"], [20261120, 20261121])
                self.assertEqual(
                    summary["including_historical"]["seeds"], [20261119, 20261120, 20261121]
                )
                self.assertAlmostEqual(
                    summary["additional_only"]["paired_delta"]["tetrads"]["mean"], 0.05
                )
                self.assertEqual(
                    btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu"), summary
                )
                self.assertEqual(len(calls), 8)

                root_record = json.loads((output / "run.json").read_text())
                root_record["status"] = "running"
                write_json(output / "run.json", root_record)
                self.assertEqual(
                    btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu"), summary
                )
                self.assertEqual(len(calls), 8)

                metric_path = output / "batch16-seed20261121/screening/metrics.json"
                original = metric_path.read_bytes()
                metric_path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu")
                metric_path.write_bytes(original)

                root_record = json.loads((output / "run.json").read_text())
                root_record["status"] = "running"
                write_json(output / "run.json", root_record)
                child_path = output / "batch16-seed20261121/screening/run.json"
                child = json.loads(child_path.read_text())
                write_json(child_path, dict(child, initial_state_sha256="different-initialization"))
                with self.assertRaisesRegex(ValueError, "identical weights"):
                    btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu")
                self.assertEqual(len(calls), 8)
                child["status"] = "running"
                write_json(child_path, child)
                with self.assertRaisesRegex(ValueError, "different code"):
                    btc_repeat.run(plan_path, Path("fixture-cache"), output, "cpu")
                self.assertEqual(len(calls), 8)
                self.assertEqual(json.loads(child_path.read_text())["status"], "running")

    def test_notebook_export_checks_completion_before_coordinator(self):
        notebook = json.loads(
            Path("notebooks/baselines/b03_btc_guitarset_seed_repeat.ipynb").read_text()
        )
        source = "".join(notebook["cells"][-1]["source"])
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory)
            full_output = experiment / "repeats"
            full_output.mkdir()
            write_json(full_output / "run.json", dict(status="running", kind="btc_repeats"))
            with patch("shutil.make_archive") as archive:
                with patch("builtins.print"):
                    with self.assertRaises(AssertionError):
                        exec(source, dict(json=json, full_output=full_output))
                archive.assert_not_called()

                write_json(full_output / "run.json", dict(status="complete", kind="btc_repeats"))
                (experiment / "smoke").mkdir()
                write_json(
                    experiment / "smoke/run.json", dict(status="complete", kind="btc_repeats")
                )
                calls = []
                with patch("builtins.print"):
                    exec(
                        source,
                        dict(
                            json=json,
                            full_output=full_output,
                            experiment=experiment,
                            cache=Path("full-cache"),
                            smoke_cache=Path("smoke-cache"),
                            run_repeats=lambda *args, **kwargs: calls.append((args, kwargs)),
                        ),
                    )
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][0], (experiment / "smoke", Path("smoke-cache"), "cpu"))
                self.assertEqual(calls[0][1], dict(smoke=True))
                self.assertEqual(calls[1][0], (full_output, Path("full-cache"), "cuda"))
                archive.assert_called_once()


if __name__ == "__main__":
    unittest.main()
