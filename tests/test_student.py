"""S1 known-answer hard-transfer objectives, time geometry and frozen input handling."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.data.event_tokens import encode_events
from acr.data.student import StudentWindows, align_predictions, project_components
from acr.experiments import student as experiment, student_targets as targets
from acr.models.btc import BTC_QUALITIES, btc_to_project, project_to_btc
from acr.training import student
from acr.training.btc import write_json
from acr.vocabulary import COMPONENTS, TRIADS


class StudentLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_marginals_keep_n_x_mass_and_use_actual_btc_order(self):
        logits = torch.zeros(1, 170, 3)
        root, triad = student.component_log_probs(logits)
        self.assertEqual(root.shape, (1, 3, 12))
        self.assertAlmostEqual(float(root.exp()[0, 0, 0]), 14 / 170, places=6)
        for i, name in enumerate(TRIADS):
            count = sum(COMPONENTS[q][0] == name for q in BTC_QUALITIES) * 12
            self.assertAlmostEqual(float(triad.exp()[0, 0, i]), count / 170, places=6)
        logits[:, 168:] = 10
        self.assertLess(float(student.component_log_probs(logits)[0].exp().sum(-1).max()), 0.01)

    def test_weighted_human_ce_and_unknown_auxiliary_are_exact(self):
        logits = torch.arange(170, dtype=torch.float32).reshape(1, 170, 1).expand(1, 170, 3) / 100
        human = torch.tensor([[0, 1, -100]])
        weights = torch.tensor([[0.1, 0.3, 0.6]])
        unknown = torch.full((1, 3, 2), -100, dtype=torch.long)
        hs, auxiliary, mass = student.losses(logits, human, weights, [unknown, unknown])
        expected = F.cross_entropy(
            logits, project_to_btc(human), reduction="none", ignore_index=-100
        )
        self.assertAlmostEqual(float(hs), float((expected * weights).sum()))
        self.assertEqual([float(x) for x in auxiliary], [0, 0])
        self.assertEqual(mass, [[0, 0], [0, 0]])

    def test_global_microbatch_gradients_match_for_all_four_conditions(self):
        torch.manual_seed(12)
        x = torch.randn(3, 24, 108)
        human = torch.randint(0, 169, (3, 108))
        human[0, :9] = -100
        weights = torch.rand(3, 108) / 10
        weights[-1, -20:] = 0
        f = torch.tensor(project_components(np.arange(324) % 169)).reshape(3, 108, 2)
        e = f.clone()
        e[:, ::3] = -100
        initial = nn.Conv1d(24, 170, 1)
        for condition in student.CONDITIONS:
            a, b = deepcopy(initial), deepcopy(initial)
            batch = (x, human, weights, f, e)
            sa, sb = torch.optim.SGD(a.parameters(), lr=0.01), torch.optim.SGD(
                b.parameters(), lr=0.01
            )
            ra = student.optimizer_step(a, sa, batch, condition, "cpu", 3)
            rb = student.optimizer_step(b, sb, batch, condition, "cpu", 1)
            for va, vb in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(va, vb, rtol=1e-5, atol=1e-7)
            self.assertAlmostEqual(ra["human_loss"], rb["human_loss"], places=5)
            self.assertAlmostEqual(ra["auxiliary_loss"], rb["auxiliary_loss"], places=5)

    def test_fe_keeps_fixed_half_slots_when_e_abstains(self):
        torch.manual_seed(3)
        model = nn.Conv1d(24, 170, 1)
        x = torch.randn(1, 24, 108)
        y = torch.full((1, 108), -100, dtype=torch.long)
        weights = torch.ones(1, 108) / 10
        f = torch.zeros((1, 108, 2), dtype=torch.long)
        e = torch.full_like(f, -100)
        values = {}
        for condition in ("F", "E", "FE", "human"):
            copy = deepcopy(model)
            values[condition] = student.optimizer_step(
                copy,
                torch.optim.SGD(copy.parameters(), lr=0),
                (x, y, weights, f, e),
                condition,
                "cpu",
                1,
            )
        self.assertAlmostEqual(values["FE"]["auxiliary_loss"], values["F"]["auxiliary_loss"] / 2)
        self.assertEqual(values["E"]["auxiliary_loss"], 0)
        self.assertEqual(values["human"]["human_loss"], 0)
        self.assertEqual(values["human"]["auxiliary_loss"], 0)

    def test_padding_does_not_affect_losses_or_component_mass(self):
        torch.manual_seed(5)
        logits = torch.randn(1, 170, 4)
        y = torch.tensor([[1, 2, 0, 42]])
        w = torch.tensor([[0.1, 0.2, 0, 0]])
        labels = torch.zeros((1, 4, 2), dtype=torch.long)
        a = student.losses(logits, y, w, [labels, labels])
        logits[:, :, 2:] = 1000
        y[:, 2:] = 123
        labels[:, 2:] = 5
        b = student.losses(logits, y, w, [labels, labels])
        self.assertEqual(float(a[0]), float(b[0]))
        for va, vb in zip(a[1], b[1]):
            self.assertEqual(float(va), float(vb))
        self.assertEqual(a[2], b[2])


class StudentGeometryTests(unittest.TestCase):
    def test_btc_to_project_to_component_order_n_and_x(self):
        ids = btc_to_project(torch.tensor([0, 14, 168, 169]))
        actual = project_components(ids.numpy())
        self.assertEqual(
            actual.tolist(),
            [[0, TRIADS.index("min")], [1, TRIADS.index("min")], [-100, -100], [-100, -100]],
        )
        with self.assertRaises(ValueError):
            project_components([169])

    def test_half_open_alignment_uses_predicted_cuts_and_unknown_outside(self):
        values = align_predictions(
            [[0, 0.35], [0.35, 0.7], [0.7, 1.0]],
            [1, 15, -100],
            np.array([0.0, 0.349, 0.35, 0.699, 0.7, 1.0]),
        )
        self.assertEqual(values.tolist(), [1, 1, 15, 15, -100, -100])

    def test_all_windows_survive_human_unknown_and_padding_is_zero_weight(self):
        song = dict(
            x=np.ones((110, 24), dtype=np.float32),
            times=np.arange(110) / 10,
            y=np.full(110, -100, dtype=np.int64),
            weights=np.full(110, 0.1, dtype=np.float32),
        )
        target = {"s": {t: np.zeros((110, 2), dtype=np.int64) for t in ("F", "E")}}
        pool = StudentWindows({"s": song}, target)
        self.assertEqual(pool.windows, [("s", 0), ("s", 108)])
        _, y, weights, f, e = pool[1]
        self.assertEqual(int((weights > 0).sum()), 2)
        self.assertTrue((weights[2:] == 0).all())
        self.assertTrue((f[2:] == -100).all() and (e[2:] == -100).all())
        self.assertTrue((y == -100).all())
        song["y"][:] = 1
        self.assertEqual(StudentWindows({"s": song}, target).windows, pool.windows)

    def test_event_generation_never_reads_reference_tokens_or_eligibility(self):
        features = {0: np.zeros((257, 24), dtype=np.float32)}
        rows = [
            dict(
                recording="s",
                partition="train",
                crop=0,
                start=0.0,
                duration=1.0,
                observed_duration=0.5,
                feature=0,
                tokens=object(),
                target_eligible=False,
            ),
            dict(
                recording="s",
                partition="train",
                crop=1,
                start=1.0,
                duration=1.0,
                observed_duration=0.0,
                feature=None,
            ),
        ]
        tokens = encode_events([(0.0, 1)], 0.5, vocabulary_size=289)
        with patch.object(
            targets, "greedy_tokens", return_value=dict(tokens=tokens, forced_stop=False)
        ) as decode:
            intervals, labels, crops = targets.predict_events(
                nn.Linear(1, 1), features, rows, "cpu", 512
            )
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(labels, [1, -100])
        np.testing.assert_array_equal(intervals, [[0, 0.5], [0.5, 2]])
        self.assertEqual(crops[0]["tokens"], tokens)
        self.assertNotIn("target_eligible", crops[0])


class StudentInputTests(unittest.TestCase):
    def fixture(self, root):
        spec = dict(
            root="original", results="original-results.zip", checkpoints="original-checkpoints.zip"
        )
        evidence, result_files, weight_files = {}, {}, {}
        for teacher, family in (("F", "btc"), ("E", "ted")):
            stem = f"full/billboard/{family}/train/"
            payload = ("fixture-" + teacher).encode()
            evidence[teacher] = dict(
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                state_sha256="fixture-state-" + teacher,
                update=2,
            )
            result_files[stem + "run.json"] = json.dumps(
                dict(
                    status="complete",
                    identity=dict(
                        arm="billboard", plan=dict(seed=20261119), frontend=dict(model_config={})
                    ),
                    parameter_count=10,
                    artifact_sha256={"best.pt": evidence[teacher]["checkpoint_sha256"]},
                )
            ).encode()
            result_files[stem + "metrics.json"] = json.dumps(
                dict(selected_state_sha256=evidence[teacher]["state_sha256"], selected_update=2)
            ).encode()
            result_files[stem + "inputs.json"] = json.dumps(dict(normalization=None)).encode()
            weight_files[stem + "best.pt"] = payload
        result_files["unused/guitarset/05_Rock-C#_comp.lab"] = b"fixture evaluation only"
        manifest = json.dumps(
            {p: hashlib.sha256(b).hexdigest() for p, b in result_files.items()}
        ).encode()
        result_files["export_manifest.json"] = manifest
        spec["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        for kind, files in (("results", result_files), ("checkpoints", weight_files)):
            path = root / spec[kind]
            with zipfile.ZipFile(path, "w") as archive:
                for name, payload in files.items():
                    archive.writestr("original/" + name, payload)
                    expanded = root / "expanded" / name
                    expanded.parent.mkdir(parents=True, exist_ok=True)
                    expanded.write_bytes(payload)
            spec[kind + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            spec[kind] = str(path)
        write_json(root / "evidence.json", dict(teachers=evidence))
        return dict(teachers=spec, teacher_evidence=str(root / "evidence.json"))

    def test_compact_bundle_removes_forbidden_paths_and_preserves_every_needed_byte(self):
        with tempfile.TemporaryDirectory(prefix="s1-compact-", dir=Path.cwd()) as folder:
            root = Path(folder)
            plan = self.fixture(root)
            path = root / "plan.json"
            write_json(path, plan)
            with patch.object(targets, "load_plan", return_value=plan):
                compact = targets.package_inputs(path, root / targets.INPUT_NAME)
                found = targets.find_inputs(root, plan)
                self.assertEqual(found["results"], found["checkpoints"])
                original = targets.restore(
                    path,
                    root / "old",
                    root / plan["teachers"]["results"],
                    root / plan["teachers"]["checkpoints"],
                )
                packed = targets.restore(
                    path, root / "new", **dict(results_source=compact, checkpoints_source=compact)
                )
                self.assertEqual(packed["sources"]["results"]["format"], "compact_zip")
                for teacher in ("F", "E"):
                    self.assertEqual(packed[teacher], original[teacher])
                    self.assertEqual(
                        (root / "old" / (teacher + ".pt")).read_bytes(),
                        (root / "new" / (teacher + ".pt")).read_bytes(),
                    )
            with zipfile.ZipFile(compact) as archive:
                self.assertEqual(len(archive.namelist()), 9)
                self.assertFalse(any("#" in name for name in archive.namelist()))
                expanded = root / "compact-expanded"
                archive.extractall(expanded)
            found = targets.find_inputs(expanded, plan)
            with patch.object(targets, "load_plan", return_value=plan):
                restored = targets.restore(
                    path, root / "from-expanded", found["results"], found["checkpoints"]
                )
            self.assertEqual(restored["F"], original["F"])
            self.assertEqual(restored["E"], original["E"])

    def test_compact_bundle_rejects_modified_checkpoint_even_with_valid_manifest(self):
        with tempfile.TemporaryDirectory(prefix="s1-corrupt-", dir=Path.cwd()) as folder:
            root = Path(folder)
            plan = self.fixture(root)
            path = root / "plan.json"
            write_json(path, plan)
            with patch.object(targets, "load_plan", return_value=plan):
                compact = targets.package_inputs(path, root / targets.INPUT_NAME)
            with zipfile.ZipFile(compact) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
            contents["original/full/billboard/ted/train/best.pt"] = b"changed"
            bad = root / "bad.zip"
            with zipfile.ZipFile(bad, "w") as archive:
                for name, value in contents.items():
                    archive.writestr(name, value)
            with self.assertRaisesRegex(ValueError, "weight differs"):
                targets.Bundle(bad, plan["teachers"], "results")

    def test_compact_bundle_rejects_extra_or_renamed_members(self):
        with tempfile.TemporaryDirectory(prefix="s1-extra-", dir=Path.cwd()) as folder:
            root = Path(folder)
            plan = self.fixture(root)
            path = root / "plan.json"
            write_json(path, plan)
            with patch.object(targets, "load_plan", return_value=plan):
                compact = targets.package_inputs(path, root / targets.INPUT_NAME)
            with zipfile.ZipFile(compact, "a") as archive:
                archive.writestr("original/unused-C#_comp.lab", b"unexpected")
            with self.assertRaisesRegex(ValueError, "exact compact"):
                targets.Bundle(compact, plan["teachers"], "results")

    def test_zip_and_kaggle_expanded_inputs_restore_identical_pinned_bytes(self):
        with tempfile.TemporaryDirectory(prefix="s1-input-", dir=Path.cwd()) as folder:
            root = Path(folder)
            plan = self.fixture(root)
            source_plan = root / "plan.json"
            write_json(source_plan, plan)
            found_zip = targets.find_inputs(root, plan)
            self.assertTrue(found_zip["results"].is_file())
            found_dir = targets.find_inputs(root / "expanded", plan)
            self.assertTrue(found_dir["results"].is_dir())
            with patch.object(targets, "load_plan", return_value=plan):
                a = targets.restore(
                    source_plan, root / "a", found_zip["results"], found_zip["checkpoints"]
                )
                b = targets.restore(
                    source_plan, root / "b", found_dir["results"], found_dir["checkpoints"]
                )
                self.assertEqual(a["F"], b["F"])
                self.assertEqual((root / "a/F.pt").read_bytes(), (root / "b/F.pt").read_bytes())
                self.assertIsNone(b["sources"]["results"]["archive_sha256"])
                (root / "expanded/full/billboard/ted/train/best.pt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    targets.restore(source_plan, root / "bad", root / "expanded", root / "expanded")

    def test_missing_inputs_fail_early_with_original_b13_names(self):
        plan = student.load_plan()
        with tempfile.TemporaryDirectory(prefix="s1-empty-", dir=Path.cwd()) as folder:
            with self.assertRaisesRegex(FileNotFoundError, "original B13"):
                targets.find_inputs(folder, plan)

    def test_target_bank_rejects_validation_recordings_and_incomplete_cohort(self):
        with tempfile.TemporaryDirectory(prefix="s1-bank-", dir=Path.cwd()) as folder:
            root = Path(folder)
            expected = dict(roster=dict(billboard=["train"]))
            meta = dict(
                status="complete",
                identity=expected,
                artifact_sha256={},
                records={"billboard/dev": dict(partition="validation")},
            )
            write_json(root / "metadata.json", meta)
            with self.assertRaisesRegex(ValueError, "non-train"):
                targets.validate_targets(root, expected)

    def test_protocol_refuses_selective_or_changed_budget(self):
        plan = student.load_plan()
        with tempfile.TemporaryDirectory(prefix="s1-plan-", dir=Path.cwd()) as folder:
            p = Path(folder) / "plan.json"
            plan["updates"] += 1
            write_json(p, plan)
            with self.assertRaises(ValueError):
                student.load_plan(p)


if __name__ == "__main__":
    unittest.main()
