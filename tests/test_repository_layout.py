"""Integration contracts for the installed src layout and migrated entry points."""

import importlib.util
from pathlib import Path
import unittest

from acr.provenance import config_path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryLayout(unittest.TestCase):
    def test_legacy_config_metadata_can_still_be_read(self):
        old = "configs/p2-guitarset-cqt-player.json"
        self.assertEqual(config_path(old), Path("configs/p2/p2-guitarset-cqt-player.json"))
        canonical = Path("configs/p2/p2-guitarset-cqt-player.json")
        self.assertEqual(config_path(canonical), canonical)

    def test_notebook_commands_configs_and_documentation_links(self):
        spec = importlib.util.spec_from_file_location(
            "verify_structure", ROOT / "tools/verify_structure.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report = module.check_static()
        self.assertIn(
            "notebooks/p2/guitarset/02k_guitarset_transposition_repeats.ipynb", report["notebooks"]
        )
        self.assertGreater(len(report["notebook_cli_modules"]), 10)
        self.assertGreater(report["local_documentation_links"], 30)

    def test_notebook_smoke_skips_legacy_pinned_notebooks(self):
        spec = importlib.util.spec_from_file_location(
            "verify_structure", ROOT / "tools/verify_structure.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        path = ROOT / "notebooks/p0/00_data_audit.ipynb"
        self.assertEqual(module.legacy_notebooks([path]), {path: "legacy/pre-refactor-2026-12-11"})

    def test_tools_and_experiment_packages(self):
        tools = sorted(p.name for p in (ROOT / "tools").glob("*.py"))
        self.assertEqual(tools, ["verify_structure.py"])
        experiments = ROOT / "src/acr/experiments"
        self.assertEqual(sorted(p.name for p in experiments.glob("*.py")), ["__init__.py"])
        for folder in sorted(p for p in experiments.iterdir() if p.is_dir()):
            if folder.name == "__pycache__":
                continue
            self.assertTrue((folder / "__init__.py").is_file(), folder.name)
            self.assertTrue((folder / "run.py").is_file(), folder.name)

    def test_data_and_models_do_not_import_training_modules(self):
        import ast

        for folder in ("data", "models"):
            for path in (ROOT / "src/acr" / folder).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith("acr.training"), str(path))
