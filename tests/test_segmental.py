"""Known-answer B21 geometry, legal heads, gradients, inference and notebook routing."""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.data import chroma
from acr.data.segmental import observed_count, positive_weight, targets
from acr.evaluation import segmental as evaluation
from acr.experiments.baselines import segmental as experiment
from acr.models.segmental import CONDITIONS, FactorReadout, Segmental, label_spans, predicted_spans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_segmental import crop_timeline, decision, history_check


class SegmentalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_audit_stitches_geometry_and_rejects_unavailable_span_cuts(self):
        source = dict(recording="s", crop=0, start=0.0, duration=0.5, observed_duration=0.4)
        reference = dict(
            duration=0.5,
            events=[
                dict(time=0.0, duration=0.2, value="C:maj"),
                dict(time=0.2, duration=0.3, value="D:maj"),
            ],
        )
        row = dict(
            **source,
            intervals=[[0.0, 0.2], [0.2, 0.4], [0.4, 0.5]],
            labels=["C:maj", "D:maj", "X"],
            head_boundaries=[0.2]
        )
        intervals, labels, heads = crop_timeline([row], [source], reference, "span_flat")
        np.testing.assert_array_equal(intervals, row["intervals"])
        self.assertEqual(labels, row["labels"])
        self.assertEqual(heads, [0.2])
        crop_timeline([row], [source], reference, "span_flat", oracle=True)
        bad = deepcopy(row)
        bad["intervals"] = [[0.0, 0.1], [0.1, 0.4], [0.4, 0.5]]
        for oracle in (False, True):
            with self.assertRaises(AssertionError):
                crop_timeline([bad], [source], reference, "span_flat", oracle)
        bad = deepcopy(row)
        bad["labels"][-1] = "N"
        with self.assertRaises(AssertionError):
            crop_timeline([bad], [source], reference, "span_flat")

    def test_audit_prefers_simpler_admitted_model_and_preserves_negative_decision(self):
        screen = experiment.load_plan(experiment.PLAN)["screen"]

        def arm(value):
            return {
                c: dict(metrics=dict(tetrads=dict(score=value)), boundary=dict(f1=0.4))
                for c in chroma.CORPORA
            }

        results = dict(frame_flat=arm(0.5), span_flat=arm(0.52), span_factor=arm(0.525))
        self.assertEqual(decision(results, screen)[1], "span_flat")
        results["span_factor"] = arm(0.54)
        self.assertEqual(decision(results, screen)[1], "span_factor")
        results["span_flat"] = arm(0.49)
        results["span_factor"] = arm(0.48)
        contrasts, candidate = decision(results, screen)
        self.assertIsNone(candidate)
        self.assertTrue(all(not r["screen_pass"] for r in contrasts.values()))

    def test_audit_replays_draws_and_earliest_strict_selection_maximum(self):
        plan = experiment.load_plan(experiment.PLAN)
        settings = dict(updates=3, check_every=1, global_batch=4, microbatch=2)
        train = {c: [dict(observed_duration=0.3)] for c in chroma.CORPORA}
        sampler = experiment.mixture.SourceSampler(
            {c: 1 for c in train}, list(chroma.CORPORA), plan["seed"], plan["source_proportions"]
        )
        stream, rows = hashlib.sha256(), []
        counts = {c: dict(examples=0, frames=0, unique_examples=1) for c in train}
        for step, value in enumerate((0.2, 0.2, 0.1), 1):
            draws = sampler.draw(4)
            stream.update(json.dumps(draws, separators=(",", ":")).encode())
            for c, _ in draws:
                counts[c]["examples"] += 1
                counts[c]["frames"] += 3
            rows.append(
                dict(
                    update=step,
                    learning_rate=experiment.mixture.learning_rate(plan["learning_rate"], step, 3),
                    selection=value,
                    selected=step == 1,
                    best_update=1,
                    training_chord_ce=0.5,
                    training_boundary_bce=0.5,
                    sampled_sha256=stream.hexdigest(),
                    exposure=deepcopy(counts),
                    selection_scope="operational Billboard Tetrads; no oracle",
                )
            )
        self.assertEqual(history_check(rows, train, settings, plan)["selected_update"], 1)
        rows[1]["selected"] = True
        with self.assertRaises(AssertionError):
            history_check(rows, train, settings, plan)

    def test_grid_geometry_excludes_endpoint_and_missing_tail(self):
        row = dict(
            recording="s",
            start=0.0,
            duration=0.5,
            observed_duration=0.4,
            feature=("billboard", 0),
            partition="train",
        )
        ref = dict(
            duration=0.5,
            events=[
                dict(time=0.0, duration=0.1, value="N"),
                dict(time=0.1, duration=0.15, value="C:maj"),
                dict(time=0.25, duration=0.25, value="C:9"),
            ],
        )
        bank = chroma.EventFeatures(
            {"billboard": {"s": (np.arange(10) / 10, np.ones((10, 24), dtype=np.float32))}},
            {"billboard": [row]},
            {"billboard": {"s": ref}},
        )
        measured = targets(bank, row)
        np.testing.assert_array_equal(measured["labels"], [0, 1, 1, 169])
        np.testing.assert_array_equal(measured["boundary"], [-1, 1, 0, 1])
        self.assertEqual(measured["spans"], [(0, 1), (1, 3), (3, 4)])
        self.assertEqual(observed_count(dict(duration=25.6)), 256)
        self.assertEqual(observed_count(dict(duration=0.5, observed_duration=0)), 0)
        with self.assertRaises(ValueError):
            targets(bank, dict(row, start=1))
        with self.assertRaises(ValueError):
            observed_count(dict(duration=1, observed_duration=2))

    def test_boundary_weight_is_train_only_and_source_sampler_weighted(self):
        rows = {c: [dict(feature=(c, 0), partition="train")] for c in chroma.CORPORA}
        labels = {
            r[0]["feature"]: dict(
                boundary=np.array([-1, 1, 0, 0] if c == "billboard" else [-1, 1, 0])
            )
            for c, r in rows.items()
        }
        measured = positive_weight(rows, labels, dict(guitarset=1, swd=1, billboard=2))
        self.assertEqual(measured["expected_positive_per_crop"], 1)
        self.assertEqual(measured["positive_weight"], 1.5)
        rows["billboard"][0]["partition"] = "validation"
        with self.assertRaises(ValueError):
            positive_weight(rows, labels, dict(guitarset=1, swd=1, billboard=2))

    def test_legal_factor_joint_scores_preserve_N_X_and_project_order(self):
        head = FactorReadout(2)
        with torch.no_grad():
            head.root.weight.zero_()
            head.quality.weight.zero_()
            head.root.bias.copy_(torch.arange(13))
            head.quality.bias.copy_(torch.arange(16) * 2)
        scores = head(torch.zeros(2))
        self.assertEqual(scores.shape, (170,))
        self.assertEqual(float(scores[0].detach()), 12 + 14 * 2)
        self.assertEqual(float(scores[169].detach()), 12 + 15 * 2)
        self.assertEqual(float(scores[15].detach()), 1)
        self.assertAlmostEqual(float(scores.softmax(-1).sum().detach()), 1, places=6)

    def test_fixed_boundary_peaks_have_earliest_plateau_and_no_crop_edge(self):
        logits = torch.tensor([30.0, -5.0, 3.0, 3.0, -5.0, 2.0, 1.0])
        self.assertEqual(predicted_spans(logits, 7), [(0, 2), (2, 5), (5, 7)])
        self.assertEqual(predicted_spans(logits, 1), [(0, 1)])
        with self.assertRaises(ValueError):
            predicted_spans(torch.tensor([float("nan")]), 1)

    def test_pool_readout_is_constant_within_span_and_gradients_do_not_cross_hard_cut(self):
        torch.manual_seed(2)
        model = Segmental(nn.Linear(24, 8), 8, "span_flat")
        memory, boundary = model(torch.randn(1, 5, 24))
        values = model.chord_logits(memory[0], [(0, 2), (2, 5)])
        torch.testing.assert_close(values[0], values[1])
        torch.testing.assert_close(values[2], values[4])
        F.cross_entropy(values, torch.tensor([1, 1, 15, 15, 15])).backward()
        self.assertIsNone(model.boundary.weight.grad)
        self.assertIsNotNone(model.encoder.weight.grad)
        with self.assertRaises(ValueError):
            model.chord_logits(memory[0], [(0, 2), (3, 5)])

    def test_microbatch_gradient_matches_global_observed_frame_objective(self):
        torch.manual_seed(13)
        features = {
            i: np.random.default_rng(i).normal(size=(257, 24)).astype(np.float32) for i in range(3)
        }
        rows = [dict(feature=i, partition="train") for i in range(3)]
        supervised = {
            i: dict(
                labels=np.array(y),
                spans=label_spans(y),
                boundary=np.array([-1] + [int(a != b) for a, b in zip(y, y[1:])], dtype=np.float32),
            )
            for i, y in enumerate(([1, 1, 15], [0, 1], [169, 169, 1, 1]))
        }
        data = dict(features=features, targets=supervised)
        for condition in CONDITIONS:
            model = Segmental(nn.Linear(24, 8), 8, condition)
            manual = deepcopy(model)
            x = torch.from_numpy(np.stack(list(features.values())))
            memory, boundary = manual(x)
            chord = memory.sum() * 0
            change = memory.sum() * 0
            for i, t in supervised.items():
                chord = chord + F.cross_entropy(
                    manual.chord_logits(memory[i], t["spans"]),
                    torch.from_numpy(t["labels"]),
                    reduction="sum",
                )
                change = change + F.binary_cross_entropy_with_logits(
                    boundary[i, 1 : len(t["labels"])],
                    torch.from_numpy(t["boundary"][1:]),
                    pos_weight=torch.tensor(2.0),
                    reduction="sum",
                )
            (chord / 9 + change / 6).backward()
            measured = experiment.optimizer_step(
                model, torch.optim.SGD(model.parameters(), lr=0), data, rows, "cpu", 2, 2.0, 1.0
            )
            self.assertEqual(measured["frames"], 9)
            self.assertEqual(measured["boundary_frames"], 6)
            for a, b in zip(model.parameters(), manual.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)
        with self.assertRaises(ValueError):
            experiment.optimizer_step(
                None, None, data, [dict(feature=0, partition="validation")], "cpu", 1, 2, 1
            )

    def test_operational_evaluation_never_reads_gold_targets_and_tail_is_X(self):
        model = Segmental(nn.Linear(24, 8), 8, "span_flat")
        with torch.no_grad():
            model.boundary.weight.zero_()
            model.boundary.bias.fill_(-20)
            model.head.weight.zero_()
            model.head.bias.fill_(-20)
            model.head.bias[1] = 20
        rows = [
            dict(
                feature=0,
                recording="s",
                crop=0,
                start=0.0,
                duration=0.4,
                observed_duration=0.2,
                partition="validation",
                tokens=object(),
            )
        ]
        refs = {"s": dict(duration=0.4, events=[dict(time=0.0, duration=0.4, value="C:maj")])}
        features = {0: np.ones((257, 24), dtype=np.float32)}
        with patch.object(evaluation, "targets", side_effect=AssertionError("Gold was read")):
            result = evaluation.evaluate(model, features, rows, refs, "cpu", 0.5)
        self.assertAlmostEqual(result["metrics"]["tetrads"]["score"], 0.5)
        with self.assertRaises(ValueError):
            evaluation.evaluate(
                Segmental(nn.Linear(24, 8), 8, "frame_flat"),
                features,
                rows,
                refs,
                "cpu",
                0.5,
                oracle=True,
            )

    def test_admission_requires_recognition_transfer_and_timing(self):
        def measured(value, f1):
            return {
                c: dict(metrics=dict(tetrads=dict(score=value)), boundary=dict(f1=f1))
                for c in chroma.CORPORA
            }

        screen = experiment.load_plan(experiment.PLAN)["screen"]
        control = measured(0.2, 0.1)
        self.assertTrue(experiment.admission(measured(0.22, 0.1), control, screen)["screen_pass"])
        self.assertFalse(experiment.admission(measured(0.22, 0.09), control, screen)["screen_pass"])

    def test_prepare_records_active_study_scope_selection_and_normalization(self):
        study = Mock()
        study.base_plan.return_value = dict(
            scope="historical scope", frame_normalization="old scalar"
        )
        rows = {
            c: [dict(feature=(c, 0), partition="train", recording="s", crop=0)]
            for c in chroma.CORPORA
        }
        study.load_inputs.return_value = dict(train=rows, features=None)
        supervised = dict(
            labels=np.array([1, 1, 15]), boundary=np.array([-1, 0, 1]), spans=[(0, 2), (2, 3)]
        )
        with patch.object(experiment.billboard, "Study", return_value=study), patch.object(
            experiment.mixture, "effective", return_value=(dict(model={}, training={}), {})
        ), patch.object(experiment.mixture, "experiment_identity", return_value={}), patch.object(
            experiment, "targets", return_value=supervised
        ):
            plan, _, _, _, _ = experiment.prepare(experiment.PLAN, "frame_flat", "cpu", True)
        active = study.load_inputs.call_args.args[0]
        self.assertEqual(active["scope"], plan["scope"])
        self.assertEqual(active["selection_sources"], ["billboard"])
        self.assertIn("no fitted scalar", active["frame_normalization"])

    def test_notebook_launches_three_conditions_with_matching_isolated_profiles(self):
        notebook = json.loads(
            Path("notebooks/baselines/b21_e_segmental.ipynb").read_text(encoding="utf-8")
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
            CONDITIONS=CONDITIONS,
            experiment=Path("unused"),
            plan_path=experiment.PLAN,
            subprocess=Mock(run=launch),
            sys=__import__("sys"),
            compare=Mock(return_value=dict(candidate_for_confirmation=None)),
            print=Mock(),
        )
        exec(compile(tree, "b21-routing", "exec"), scope)
        for smoke in (True, False):
            launch.reset_mock()
            scope["run_matrix"]("smoke" if smoke else "full", "cpu" if smoke else "cuda", smoke)
            commands = [c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands), 6)
            self.assertEqual(
                [c[c.index("--stage") + 1] for c in commands], ["profile", "train"] * 3
            )
            for c in commands:
                self.assertEqual("--profile" in c, c[c.index("--stage") + 1] == "train")
                self.assertEqual("--smoke" in c, smoke)

    def test_export_separates_three_selected_weights_and_binds_manifest(self):
        project = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="b21-export-", dir=project) as directory:
            root = Path(directory).relative_to(project)
            output = root / "experiment"

            def cache_path(plan, corpus, smoke):
                return root / "caches" / ("smoke" if smoke else "full") / corpus

            for smoke in (True, False):
                for corpus in chroma.CORPORA:
                    cache = cache_path(None, corpus, smoke)
                    cache.mkdir(parents=True)
                    for name in ("metadata", "references", "index", "audio"):
                        (cache / (name + ".json")).write_text("{}")
            for condition in CONDITIONS:
                folder = output / "full" / condition / "train"
                folder.mkdir(parents=True)
                (folder / "best.pt").write_bytes(b"selected fixture")
                (folder / "metrics.json").write_text("{}")
            with patch.object(experiment, "compare", return_value={}), patch.object(
                chroma, "cache_path", side_effect=cache_path
            ):
                results, weights = experiment.export(output, experiment.PLAN, root / "results.zip")
                with zipfile.ZipFile(weights) as archive:
                    self.assertEqual(len(archive.namelist()), 3)
                with zipfile.ZipFile(results) as archive:
                    self.assertFalse(any(n.endswith(".pt") for n in archive.namelist()))
                    manifest = json.loads(archive.read("experiment/export_manifest.json"))
                    self.assertEqual(
                        set(archive.namelist()),
                        {"experiment/" + n for n in manifest} | {"experiment/export_manifest.json"},
                    )
                    for name, sha in manifest.items():
                        self.assertEqual(
                            hashlib.sha256(archive.read("experiment/" + name)).hexdigest(), sha
                        )


if __name__ == "__main__":
    unittest.main()
