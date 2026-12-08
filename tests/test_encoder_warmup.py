"""Known-answer targets, encoder-only optimization, selection and B20 routing."""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.data import chroma
from acr.experiments.baselines import encoder_warmup as warmup, mixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_encoder_warmup import boundary_check, history_check, screen_check


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_emb = nn.Linear(24, 5)
        self.encoder = nn.Linear(5, 5)
        self.decoder = nn.Linear(5, 289)

    def enc_embedding(self, spec_seq):
        return self.enc_emb(spec_seq)

    def _encoding(self, values):
        return self.encoder(values).tanh()


def example():
    times = np.arange(20) / 10
    ref = dict(
        duration=2.0,
        events=[
            dict(time=0.0, duration=0.2, value="N"),
            dict(time=0.2, duration=0.2, value="C:maj"),
            dict(time=0.4, duration=0.2, value="C:9"),
        ],
    )
    row = dict(recording="s", start=0.0, duration=1.0, feature=("billboard", 0), partition="train")
    bank = chroma.EventFeatures(
        {"billboard": {"s": (times, np.ones((20, 24), dtype=np.float32))}},
        {"billboard": [row]},
        {"billboard": {"s": ref}},
    )
    return bank, row


class EncoderWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_frame_targets_keep_N_known_OOV_gaps_and_ignore_padding(self):
        bank, row = example()
        targets = warmup.frame_targets(bank, row)
        np.testing.assert_array_equal(targets[:10], [0, 0, 1, 1, 169, 169, 169, 169, 169, 169])
        self.assertTrue((targets[10:] == -100).all())
        # A crop endpoint is context, not a supervised frame from the next crop.
        self.assertEqual(targets[10], -100)
        bank.arrays["billboard"]["s"] = bank.arrays["billboard"]["s"][0][:3], np.ones(
            (3, 24), dtype=np.float32
        )
        self.assertTrue((warmup.frame_targets(bank, row)[3:] == -100).all())

    def test_target_address_and_train_partition_are_enforced(self):
        bank, row = example()
        with self.assertRaisesRegex(ValueError, "address"):
            warmup.frame_targets(bank, dict(row, start=1.0))
        with self.assertRaisesRegex(ValueError, "training recordings"):
            warmup.frame_step(None, None, None, bank, [dict(row, partition="validation")], "cpu", 1)
        with self.assertRaises(ValueError):
            warmup.frame_step(None, None, None, bank, [], "cpu", 1)

    def test_frame_gradient_matches_global_mean_for_unequal_valid_lengths(self):
        torch.manual_seed(11)
        bank, row = example()
        second = dict(row, start=0.5, duration=0.5, feature=("billboard", 1))
        bank.rows["billboard"].append(second)
        rows = [row, second, row]
        model, head = Model(), nn.Linear(5, 170)
        manual, manual_head = deepcopy(model), deepcopy(head)
        x = torch.from_numpy(np.stack([bank[r["feature"]] for r in rows]))
        y = torch.from_numpy(np.stack([warmup.frame_targets(bank, r) for r in rows]))
        expected = F.cross_entropy(
            manual_head(manual._encoding(manual.enc_embedding(x))).flatten(0, 1),
            y.flatten(),
            ignore_index=-100,
        )
        expected.backward()
        before_decoder = warmup.part_hash(model, False)
        before_encoder = warmup.part_hash(model, True)
        optimizer = torch.optim.SGD(list(model.parameters()) + list(head.parameters()), lr=0.01)
        measured = warmup.frame_step(model, head, optimizer, bank, rows, "cpu", 2)
        self.assertEqual(measured["units"], 25)
        self.assertAlmostEqual(
            measured["loss_sum"] / measured["units"], float(expected.detach()), places=5
        )
        for actual, target in zip(
            list(model.parameters()) + list(head.parameters()),
            list(manual.parameters()) + list(manual_head.parameters()),
            strict=True,
        ):
            if target.grad is None:
                self.assertIsNone(actual.grad)
            else:
                torch.testing.assert_close(actual.grad, target.grad, rtol=1e-5, atol=1e-7)
        self.assertEqual(before_decoder, warmup.part_hash(model, False))
        self.assertNotEqual(before_encoder, warmup.part_hash(model, True))

    def test_nonfinite_prefix_loss_fails_before_optimizer_update(self):
        bank, row = example()
        model, head = Model(), nn.Linear(5, 170)
        head.weight.data.fill_(float("nan"))
        optimizer = Mock()
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            warmup.frame_step(model, head, optimizer, bank, [row], "cpu", 1)
        optimizer.step.assert_not_called()

    def test_monitor_preserves_GS_default_and_allows_explicit_Billboard(self):
        model = Model()
        data = dict(
            validation={c: [dict(tokens=[1, 2], value=i)] for i, c in enumerate(chroma.CORPORA)},
            features=None,
        )
        with patch.object(
            mixture.ted,
            "token_loss",
            side_effect=lambda m, f, rows, *a: dict(loss=rows[0]["value"] + 1),
        ):
            score, values = mixture.monitor(model, data, "ted", "cpu", 1)
            self.assertEqual(values, dict(guitarset=1, swd=2))
            self.assertEqual(score, 1.5)
            data["selection_sources"] = ["billboard"]
            self.assertEqual(
                mixture.monitor(model, data, "ted", "cpu", 1), (3.0, dict(billboard=3))
            )
        for scope in ([], ["missing"], ["billboard", "billboard"]):
            with self.assertRaises(ValueError):
                mixture.monitor(model, dict(data, selection_sources=scope), "ted", "cpu", 1)

    def test_fixed_protocol_rejects_changed_budget_or_screen(self):
        plan = warmup.load_plan(warmup.PLAN)
        self.assertEqual(plan["prefix_updates"] + plan["sequence_updates"], 2200)
        for key, value in (
            ("prefix_updates", 401),
            ("screen", {}),
            ("selection_sources", ["guitarset"]),
        ):
            with patch.object(warmup, "read", return_value=dict(plan, **{key: value})):
                with self.assertRaises(ValueError):
                    warmup.load_plan(warmup.PLAN)
        self.assertEqual(warmup.prefix_settings(SimpleNamespace(smoke=True))["updates"], 1)

    def test_boundary_matching_is_one_to_one_and_excludes_endpoints(self):
        refs = {
            "s": dict(
                duration=3.0,
                events=[
                    dict(time=0.0, duration=1.0, value="C:maj"),
                    dict(time=1.0, duration=1.0, value="D:min"),
                    dict(time=2.0, duration=1.0, value="N"),
                ],
            )
        }
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "s.lab").write_text("0 0.9 C:maj\n0.9 1.1 D:min\n1.1 3 N\n")
            measured = warmup.boundary_summary(folder, refs, 0.2)
            self.assertEqual(measured, dict(reference=2, predicted=2, matched=1, f1=0.5))

    def test_comparison_never_starts_missing_training(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(warmup, "run") as launch:
            with self.assertRaisesRegex(ValueError, "completed"):
                warmup.compare(Path(directory), warmup.PLAN, "cpu", True)
            launch.assert_not_called()

    def test_audit_screen_requires_all_prespecified_gates(self):
        screen = warmup.load_plan(warmup.PLAN)["screen"]
        passing = dict(guitarset=-1.0, swd=0.0, billboard=1.0)
        self.assertTrue(all(screen_check(passing, 0.0, screen).values()))
        for corpus, value in (("billboard", 0.99), ("guitarset", -1.01), ("swd", -1.01)):
            measured = screen_check(dict(passing, **{corpus: value}), 0.0, screen)
            self.assertFalse(all(measured.values()))
        self.assertFalse(screen_check(passing, -0.01, screen)["billboard_timing"])

    def test_audit_prefix_recounts_units_and_detects_changed_history(self):
        # One slot per source gives a fixed stream independent of random sampling.
        train = {
            c: [
                dict(
                    partition="train",
                    feature_coverage=True,
                    duration=0.2,
                    tokens=[286, 0, 257, 270, 287],
                )
            ]
            for c in chroma.CORPORA
        }
        settings = dict(updates=2, global_batch=4)
        draws = [("guitarset", 0), ("swd", 0), ("billboard", 0), ("billboard", 0)]
        fingerprint = hashlib.sha256(
            (json.dumps(draws, separators=(",", ":")) * 2).encode()
        ).hexdigest()
        row = dict(
            update=2,
            loss=1.0,
            supervised_units=16,
            units="frames",
            exposure=dict(guitarset=2, swd=2, billboard=4),
            sampled_sha256=fingerprint,
        )
        checked = history_check([row], train, settings, 20261119, True, True)
        self.assertEqual(checked["exposure"]["billboard"]["supervised_units"], 8)
        for key, value in (("supervised_units", 15), ("sampled_sha256", "wrong")):
            with self.assertRaises(AssertionError):
                history_check([dict(row, **{key: value})], train, settings, 20261119, True, True)

    def test_audit_boundary_cardinality_and_N_duration(self):
        refs = {
            "s": dict(
                duration=3.0,
                events=[
                    dict(time=0.0, duration=1.0, value="C:maj"),
                    dict(time=1.0, duration=1.0, value="D:min"),
                    dict(time=2.0, duration=1.0, value="N"),
                ],
            )
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("p/s.lab", "0 0.9 C:maj\n0.9 1.1 D:min\n1.1 3 N\n")
            with zipfile.ZipFile(path) as archive:
                checked = boundary_check(archive, "p/", refs, 0.2)
            self.assertEqual(checked["matched"], 1)
            self.assertEqual(checked["f1"], 0.5)
            self.assertAlmostEqual(checked["predicted_N_seconds"], 1.9)

    def test_export_binds_results_and_separates_two_selected_weights(self):
        project = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="b20-export-", dir=project) as directory:
            root = Path(directory).relative_to(project)
            experiment = root / "experiment"

            def cache_path(plan, corpus, smoke):
                return root / "caches" / ("smoke" if smoke else "full") / corpus

            for smoke in (True, False):
                for corpus in chroma.CORPORA:
                    cache = cache_path(None, corpus, smoke)
                    cache.mkdir(parents=True)
                    for name in ("metadata", "references", "index", "audio"):
                        (cache / (name + ".json")).write_text("{}")
            for condition in warmup.CONDITIONS:
                folder = experiment / "full" / condition / "train"
                folder.mkdir(parents=True)
                (folder / "best.pt").write_bytes(b"selected fixture")
                (folder / "metrics.json").write_text("{}")
            with patch.object(warmup, "compare", return_value={}), patch.object(
                chroma, "cache_path", side_effect=cache_path
            ):
                results, weights = warmup.export(experiment, warmup.PLAN, root / "results.zip")
                with zipfile.ZipFile(weights) as archive:
                    self.assertEqual(len(archive.namelist()), 2)
                    self.assertTrue(all(n.endswith("/train/best.pt") for n in archive.namelist()))
                with zipfile.ZipFile(results) as archive:
                    self.assertFalse(any(n.endswith(".pt") for n in archive.namelist()))
                    self.assertTrue(
                        any(n.endswith("/vendor/btc/LICENSE") for n in archive.namelist())
                    )
                    manifest = json.loads(archive.read("experiment/export_manifest.json"))
                    self.assertEqual(
                        set(archive.namelist()),
                        {"experiment/" + n for n in manifest} | {"experiment/export_manifest.json"},
                    )
                    for name, sha in manifest.items():
                        self.assertEqual(
                            hashlib.sha256(archive.read("experiment/" + name)).hexdigest(), sha
                        )
                with self.assertRaises(FileExistsError):
                    warmup.export(experiment, warmup.PLAN, root / "results.zip")

    def test_notebook_routes_two_E_conditions_and_three_ordered_stages(self):
        notebook = json.loads(
            Path("notebooks/baselines/b20_e_encoder_warmup.ipynb").read_text(encoding="utf-8")
        )
        text = "\n".join(
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        )
        self.assertIn('site.addsitedir(str(project / "src"))', text)
        self.assertNotIn("/kaggle/input", text)
        source = next(
            "".join(c["source"])
            for c in notebook["cells"]
            if "def run_matrix" in "".join(c["source"])
        )
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        launch = Mock()
        scope = dict(
            CONDITIONS=warmup.CONDITIONS,
            experiment=Path("unused"),
            plan_path=warmup.PLAN,
            subprocess=Mock(run=launch),
            sys=__import__("sys"),
            compare=Mock(return_value=dict(screen_pass=False)),
            print=Mock(),
        )
        exec(compile(tree, "b20-routing", "exec"), scope)
        for smoke in (True, False):
            launch.reset_mock()
            scope["run_matrix"]("smoke" if smoke else "full", "cpu" if smoke else "cuda", smoke)
            commands = [c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands), 6)
            self.assertEqual(
                [c[c.index("--stage") + 1] for c in commands], ["prefix", "profile", "train"] * 2
            )
            for command in commands:
                self.assertEqual("--smoke" in command, smoke)
                stage = command[command.index("--stage") + 1]
                self.assertEqual("--profile" in command, stage == "train")
                self.assertEqual("--prefix" in command, stage != "prefix")


if __name__ == "__main__":
    unittest.main()
