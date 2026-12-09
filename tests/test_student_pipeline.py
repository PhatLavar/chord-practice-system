"""S1 target-bank reuse, fresh-notebook routing and compact export contracts."""

import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch
from torch import nn

from acr.data.guitarset.cqt import digest
from acr.experiments import student as experiment, student_targets as targets
from acr.training.student import CONDITIONS, PLAN
from acr.training.btc import write_json
from acr.evaluation.student import evaluate


class StudentPipelineTests(unittest.TestCase):
    def setUp(self):
        # Fixture progress/mock full-mode messages must not look like Kaggle results.
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_student_operational_metrics_use_raw_n_reference_and_merged_changes(self):
        class ConstantMajor(nn.Module):
            feature_size = 24

            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(()))

            def forward(self, x):
                logits = x.new_zeros((len(x), 170, 108)) + self.anchor * 0
                logits[:, 1] = 10  # BTC C:maj; no reference input.
                return logits

        songs = dict(
            s=dict(
                x=np.zeros((4, 24), dtype=np.float32),
                times=np.array([0, 0.1, 0.2, 0.3]),
                y=np.array([1, 1, 0, 0]),
                coverage_end=0.4,
            )
        )
        refs = dict(
            s=dict(
                duration=0.4,
                events=[
                    dict(time=0, duration=0.2, value="C:maj"),
                    dict(time=0.2, duration=0.2, value="N"),
                ],
            )
        )
        with tempfile.TemporaryDirectory(prefix="s1-score-", dir=Path.cwd()) as temporary:
            result = evaluate(ConstantMajor(), songs, refs, Path(temporary) / "output")
        self.assertAlmostEqual(result["metrics"]["tetrads"]["score"], 0.5)
        self.assertEqual(result["boundary"]["reference"], 1)
        self.assertEqual(result["boundary"]["predicted"], 0)
        self.assertEqual(result["boundary"]["f1"], 0)
        self.assertAlmostEqual(result["quality_tetrads_duration"]["N"]["correct_seconds"], 0)
        self.assertAlmostEqual(result["quality_tetrads_duration"]["maj"]["correct_seconds"], 0.2)

    def test_completed_target_bank_reuses_without_teacher_forward_and_checks_hashes(self):
        with tempfile.TemporaryDirectory(prefix="s1-generate-", dir=Path.cwd()) as temporary:
            root = Path(temporary)
            path, teacher_dir, bank = root / "plan.json", root / "teachers", root / "bank"
            write_json(path, {})
            teacher_dir.mkdir()
            write_json(
                teacher_dir / "info.json", dict(plan_sha256=digest(path), F=dict(normalization={}))
            )
            data = dict(
                train=dict(
                    billboard=dict(
                        s=dict(
                            times=np.array([0.0, 0.5]),
                            x=np.zeros((2, 24), dtype=np.float32),
                            weights=np.array([0.5, 0.5]),
                        )
                    )
                ),
                crops=dict(billboard=[dict(recording="s", partition="train")]),
                features={},
            )
            expected = dict(roster=dict(billboard=["s"]))
            logits = torch.zeros((170, 2))
            with patch.object(
                targets,
                "load_plan",
                return_value=dict(target_runtime_cap_seconds=7200, max_tokens=512),
            ), patch.object(targets, "load_inputs", return_value=data), patch.object(
                targets, "target_identity", return_value=expected
            ), patch.object(
                targets, "frozen_model", side_effect=lambda *a: nn.Linear(2, 2)
            ) as model, patch.object(
                targets, "predict_frames", return_value=logits
            ) as frame, patch.object(
                targets,
                "predict_events",
                return_value=(np.array([[0.0, 1.0]]), [1], [dict(forced_stop=False)]),
            ):
                first = targets.generate(path, teacher_dir, bank)
                self.assertEqual(first["status"], "complete")
                self.assertEqual(first["frozen_states_before"], first["frozen_states_after"])
                model.reset_mock()
                frame.reset_mock()
                self.assertEqual(targets.generate(path, teacher_dir, bank), first)
                model.assert_not_called()
                frame.assert_not_called()
                (bank / "billboard/s.npz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    targets.generate(path, teacher_dir, bank)

    def test_notebook_routes_one_train_target_bank_and_eight_isolated_stages(self):
        book = json.loads(
            Path("notebooks/student/s01_hard_transfer.ipynb").read_text(encoding="utf-8")
        )
        setup = "".join(book["cells"][1]["source"])
        self.assertIn("site.addsitedir", setup)
        self.assertIn('"-e"', setup)
        self.assertIn("find_inputs", "".join(book["cells"][2]["source"]))
        tree = ast.parse("".join(book["cells"][6]["source"]))
        launch = Mock()
        compare = Mock(return_value=dict(screen_pass=False))
        scope = dict(
            subprocess=SimpleNamespace(run=launch),
            sys=SimpleNamespace(executable="python"),
            Path=Path,
            CONDITIONS=CONDITIONS,
            experiment=Path("runs/s1-fixture"),
            teachers=Path("runs/s1-fixture/teachers"),
            plan_path=PLAN,
            data_plan_path=Path("configs/baselines/billboard-mixture.json"),
            chroma=SimpleNamespace(CORPORA=("guitarset", "swd", "billboard")),
            compare=compare,
            read=Mock(return_value=dict(status="complete", records={str(i): {} for i in range(6)})),
        )
        exec(compile(tree, "s1-routing", "exec"), scope)
        scope["prepare_inputs"](True)
        self.assertEqual(launch.call_count, 3)
        for smoke, device in ((True, "cpu"), (False, "cuda")):
            launch.reset_mock()
            scope["run_matrix"]("smoke" if smoke else "full", device, smoke)
            commands = [c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands), 9)
            self.assertEqual(
                [c[c.index("--stage") + 1] for c in commands],
                ["targets"] + ["profile", "train"] * 4,
            )
            for c in commands:
                self.assertEqual("--smoke" in c, smoke)
                self.assertEqual("--profile" in c, c[c.index("--stage") + 1] == "train")
                self.assertEqual(c[c.index("--device") + 1], device)
        self.assertEqual(compare.call_count, 2)

    def test_export_contains_only_four_full_selected_student_weights(self):
        project = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="s1-export-", dir=project) as temporary:
            root = Path(temporary).relative_to(project)
            experiment_root = root / "experiment"

            def cache_path(plan, corpus, smoke):
                return root / "caches" / ("smoke" if smoke else "full") / corpus

            for smoke in (True, False):
                for corpus in ("guitarset", "swd", "billboard"):
                    cache = cache_path({}, corpus, smoke)
                    cache.mkdir(parents=True)
                    for name in ("metadata", "references", "index", "audio"):
                        write_json(cache / (name + ".json"), {})
            for condition in CONDITIONS:
                folder = experiment_root / "full" / condition / "train"
                folder.mkdir(parents=True)
                (folder / "best.pt").write_bytes(b"student selected fixture")
                (folder / "last.pt").write_bytes(b"student last fixture")
                write_json(folder / "metrics.json", {})
            teachers = experiment_root / "teachers"
            teachers.mkdir()
            (teachers / "F.pt").write_bytes(b"original frozen F fixture")
            (teachers / "E.pt").write_bytes(b"original frozen E fixture")
            write_json(teachers / "info.json", {})
            with patch.object(experiment, "compare", return_value={}), patch.object(
                experiment.chroma, "cache_path", side_effect=cache_path
            ):
                result, weights = experiment.export(experiment_root, PLAN, root / "results.zip")
            with zipfile.ZipFile(weights) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {f"experiment/full/{c}/train/best.pt" for c in CONDITIONS},
                )
            with zipfile.ZipFile(result) as archive:
                self.assertFalse(any(n.endswith(".pt") for n in archive.namelist()))
                manifest = json.loads(archive.read("experiment/export_manifest.json"))
                self.assertEqual(
                    set(archive.namelist()),
                    {"experiment/" + n for n in manifest} | {"experiment/export_manifest.json"},
                )
                self.assertIn("teachers/info.json", manifest)
                for name, checksum in manifest.items():
                    self.assertEqual(
                        hashlib.sha256(archive.read("experiment/" + name)).hexdigest(), checksum
                    )


if __name__ == "__main__":
    unittest.main()
