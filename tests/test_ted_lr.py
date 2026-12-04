import ast
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from acr.data.guitarset.cqt import digest
from acr.experiments.baselines.ted_lr import validate_configs, control_checks, compare
from acr.training.btc import finish, write_json
from acr.training.ted import complete


class FullCorpusLR(unittest.TestCase):
    def setUp(self):
        self.control = json.loads(Path("reports/baselines/b1-swd-fe/full-control.json").read_text())
        self.cfg = json.loads(Path("configs/baselines/ted-swd-lr3e5.json").read_text())
        self.run = dict(
            identity=copy.deepcopy(self.control["identity"]),
            status="complete",
            kind="train",
            initial_state_sha256=self.control["initial_state_sha256"],
        )
        self.run["identity"]["config"] = self.cfg
        self.run["identity"]["source_sha256_lf"][
            "src/acr/experiments/baselines/ted_lr.py"
        ] = "new-helper"
        self.metrics = copy.deepcopy(self.control["metrics"])

    def test_only_lr_can_change_and_additional_experiment_source_does_not_break_reuse(self):
        validate_configs(self.cfg, self.control["identity"]["config"])
        result = compare(self.control, self.run, self.metrics)
        self.assertEqual(result["control_mode"], "verified_historical_control")
        self.assertEqual(result["candidate_minus_control_percentage_points"]["tetrads"], 0.0)
        improved = copy.deepcopy(self.metrics)
        improved["metrics"]["tetrads"]["score"] += 0.01
        self.assertAlmostEqual(
            compare(self.control, self.run, improved)["candidate_minus_control_percentage_points"][
                "tetrads"
            ],
            1.0,
        )
        for field, value in (("global_batch", 8), ("max_epochs", 600), ("patience", 20)):
            bad = copy.deepcopy(self.cfg)
            bad["training"][field] = value
            with self.assertRaisesRegex(ValueError, "only learning_rate"):
                validate_configs(bad, self.control["identity"]["config"])

    def test_historical_drift_requires_a_truly_matched_fresh_control(self):
        self.run["identity"]["python"] = "new-runtime"
        with self.assertRaisesRegex(ValueError, "fresh paired control"):
            compare(self.control, self.run, self.metrics)
        fresh = copy.deepcopy(self.run)
        fresh["identity"]["config"] = self.control["identity"]["config"]
        fresh["metrics"] = self.control["metrics"]
        self.assertEqual(
            compare(self.control, self.run, self.metrics, fresh)["control_mode"],
            "fresh_paired_control",
        )
        fresh["initial_state_sha256"] = "different-init"
        with self.assertRaisesRegex(ValueError, "Fresh control differs"):
            compare(self.control, self.run, self.metrics, fresh)

    def test_smoke_masks_and_reference_denominator_changes_cannot_be_reported_as_full_gain(self):
        for mutation in ("smoke", "audio", "ce", "denominator"):
            candidate = copy.deepcopy(self.run)
            metrics = copy.deepcopy(self.metrics)
            if mutation == "smoke":
                candidate["identity"]["smoke"] = True
            if mutation == "audio":
                metrics["validation_crops"] = 64
            if mutation == "ce":
                metrics["validation_ce_coverage"]["seconds"] -= 25.6
            if mutation == "denominator":
                metrics["metrics"]["tetrads"]["eligible_seconds"] -= 1
            with self.assertRaises(ValueError):
                compare(self.control, candidate, metrics)

    def test_real_notebook_control_fallback_order_comparison_and_sealed_export(self):
        notebook = json.loads(Path("notebooks/baselines/b08_ted_swd_full_lr3e5.ipynb").read_text())
        for fallback in (False, True):
            with self.subTest(
                fallback=fallback
            ), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                working = Path(directory)
                experiment = working / "run"
                experiment.mkdir()
                cache = working / "full"
                smoke_cache = working / "smoke"
                for data in (cache, smoke_cache):
                    data.mkdir()
                    for name in ("metadata.json", "index.json", "references.json"):
                        (data / name).write_text("{}")
                control = copy.deepcopy(self.control)
                control["identity"]["cache_metadata_sha256"] = digest(cache / "metadata.json")
                current = copy.deepcopy(control["identity"])
                if fallback:
                    control["identity"]["python"] = "historical-runtime"
                control_path = working / "control.json"
                write_json(control_path, control)
                configs = dict(candidate=self.cfg, control=self.control["identity"]["config"])
                initial = control["initial_state_sha256"]
                calls = []

                def identity(cfg, data, device, smoke):
                    value = copy.deepcopy(current)
                    value["config"] = cfg
                    value["cache_metadata_sha256"] = digest(data / "metadata.json")
                    value["smoke"] = smoke
                    if smoke:
                        value["device"] = {"type": "cpu"}
                    return value

                def run_stage(name, arm, stage, data, device, smoke=False, profile=None):
                    calls.append(name)
                    folder = experiment / name
                    folder.mkdir()
                    if stage == "profile":
                        write_json(folder / "profile.json", dict(loss=1.0))
                    else:
                        metrics = copy.deepcopy(self.metrics)
                        metrics["profile_manifest_sha256"] = digest(profile / "run.json")
                        write_json(folder / "metrics.json", metrics)
                        (folder / "best.pt").write_bytes(b"fixture-checkpoint")
                    finish(
                        folder,
                        dict(
                            identity=identity(configs[arm], data, device, smoke),
                            kind=stage,
                            initial_state_sha256=initial,
                        ),
                    )

                run_stage("smoke-profile", "candidate", "profile", smoke_cache, "cpu", True)
                run_stage(
                    "smoke",
                    "candidate",
                    "train",
                    smoke_cache,
                    "cpu",
                    True,
                    experiment / "smoke-profile",
                )
                calls.clear()
                scope = dict(
                    Path=Path,
                    json=json,
                    experiment=experiment,
                    cache=cache,
                    smoke_cache=smoke_cache,
                    control=control,
                    control_path=control_path,
                    configs=configs,
                    paths=dict(
                        candidate=Path("configs/baselines/ted-swd-lr3e5.json"),
                        control=Path("configs/baselines/ted-swd.json"),
                    ),
                    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
                    prepare=lambda *a: None,
                    run_stage=run_stage,
                    write_json=write_json,
                    digest=digest,
                    control_checks=control_checks,
                    compare=compare,
                    load_cache=lambda *a: None,
                    ted=SimpleNamespace(identity=identity, complete=complete),
                    RUN_TAG="run",
                )
                for cell in (6, 8):
                    exec(
                        compile("".join(notebook["cells"][cell]["source"]), f"b08:{cell}", "exec"),
                        scope,
                    )
                expected = (
                    ["profile", "control-profile", "control-screening", "screening"]
                    if fallback
                    else ["profile", "screening"]
                )
                self.assertEqual(calls, expected)
                self.assertEqual(
                    scope["comparison"]["control_mode"],
                    "fresh_paired_control" if fallback else "verified_historical_control",
                )

                class LocalArchive(ast.NodeTransformer):
                    def visit_Constant(self, node):
                        if node.value == "/kaggle/working":
                            node.value = str(working)
                        return node

                source = compile(
                    ast.fix_missing_locations(
                        LocalArchive().visit(ast.parse("".join(notebook["cells"][-1]["source"])))
                    ),
                    "b08:export",
                    "exec",
                )
                exec(source, scope)
                with zipfile.ZipFile(working / "run-results.zip") as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertFalse(any(n.endswith((".wav", ".npy")) for n in archive.namelist()))
                (experiment / "screening/best.pt").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    exec(source, scope)


if __name__ == "__main__":
    unittest.main()
