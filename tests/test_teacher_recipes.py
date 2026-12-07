"""Paired waveform/target augmentation and fresh-clone notebook/export contracts."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch

from acr.data import teacher_recipes as data
from acr.data.event_tokens import encode_events, decode_events
from acr.data.guitarset.event_crops import canonical_intervals
from acr.experiments.baselines import recipes


class TeacherRecipeTests(unittest.TestCase):
    def test_smoke_reference_stops_at_the_only_decoded_crop(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            plan = deepcopy(data.load_plan())
            root = Path(temporary)
            plan["cache_root"] = (root / "cache").as_posix()
            plan["tools_root"] = (root / "tools").as_posix()
            (root / "tools").mkdir()
            (root / "tools/tools.json").write_text("{}")
            identity = dict(roles=dict(one="train", two="validation"), raw_sources={})
            ref = dict(duration=30, events=[dict(time=0, duration=30, value="C:maj")])
            records = [
                (rid, ref, (np.ones(30 * 44100, np.float32), 44100), "sha")
                for rid in identity["roles"]
            ]
            with (
                patch.object(data, "identity", return_value=identity),
                patch.object(data, "load_author"),
                patch.object(data.chroma, "records", return_value=iter(records)),
                patch.object(data, "waveform", return_value=np.ones(10, np.float32)),
                patch.object(
                    data,
                    "extract_pair",
                    return_value=(np.ones((257, 144), np.float32), np.ones((257, 24), np.float32)),
                ),
            ):
                data.prepare(plan, "guitarset", True)
                cache = data.cache_path(plan, "guitarset", True)
                with patch.object(data, "cache_path", return_value=cache):
                    loaded = data.inputs(plan, "cqt_control", True)
                    for corpus in data.CORPORA:
                        self.assertEqual(loaded["references"][corpus]["two"]["duration"], 25.6)
                        self.assertEqual(loaded["validation"][corpus][0]["duration"], 25.6)
                        self.assertEqual(
                            loaded["references"][corpus]["two"]["events"][-1]["duration"], 25.6
                        )

    def test_recipe_identity_survives_JSON_round_trip(self):
        study = recipes.Study(data.PLAN, "cqt_control", True)
        row = dict(
            recording="sample",
            crop=0,
            duration=1,
            tokens=encode_events([(0, 1)], 1, vocabulary_size=289),
        )
        inputs = dict(train={c: [row] for c in data.CORPORA})
        _, _, declared = study.configure(study.base_plan(), "ted", dict(model={}), inputs, True)
        self.assertEqual(json.loads(json.dumps(declared)), declared)

    def test_root_transposition_preserves_quality_N_X_and_time(self):
        for label in range(1, 169):
            tokens = encode_events([(0, label), (1, 0), (2, -100)], 3, vocabulary_size=289)
            for shift in (-2, 0, 2):
                changed = data.transpose_tokens(tokens, shift)
                events = decode_events(changed, 3, vocabulary_size=289)
                expected = 1 + (((label - 1) // 14 + shift) % 12) * 14 + (label - 1) % 14
                self.assertEqual([c for _, _, c in events], [expected, 0, -100])
                self.assertEqual(changed[1:-1:3], tokens[1:-1:3])
                self.assertEqual(changed[3:-1:3], tokens[3:-1:3])
        with self.assertRaises(ValueError):
            data.transpose_tokens(tokens, 1.5)

    def test_stable_full_duration_and_invalid_colliding_onsets(self):
        intervals = [dict(start=0, end=102.4, label=1)]
        tokens = data.tokens_for_crop(intervals, 76.8, 25.6)
        self.assertEqual(decode_events(tokens, 25.6, vocabulary_size=289), [(0, 25.6, 1)])
        invalid = [dict(start=0, end=0.01, label=1), dict(start=0.01, end=1, label=15)]
        self.assertIsNone(data.tokens_for_crop(invalid, 0, 1))

    def test_frozen_random_crop_is_deterministic_and_fallback_explicit(self):
        intervals = [dict(start=0, end=10, label=1)]
        row = dict(start=0, duration=3, tokens=encode_events([(0, 1)], 3, vocabulary_size=289))
        settings = data.load_plan()["augmentation"]
        a = data.augmented_crop(intervals, row, 10, 123, settings)
        self.assertEqual(a, data.augmented_crop(intervals, row, 10, 123, settings))
        self.assertLessEqual(a["start"] + a["duration"], 10)
        self.assertFalse(a["fallback"])
        with patch.object(data, "tokens_for_crop", return_value=None):
            b = data.augmented_crop(intervals, row, 10, 123, settings)
        self.assertTrue(b["fallback"])
        self.assertEqual(b["attempts"], 16)
        self.assertEqual(b["start"], row["start"])
        self.assertEqual(b["tokens"], data.transpose_tokens(row["tokens"], b["semitones"]))

    def test_waveform_pitch_direction_and_length(self):
        rate = 44100
        samples = np.sin(2 * np.pi * 440 * np.arange(rate // 2) / rate).astype(np.float32)
        shifted = data.waveform(samples, rate, 0, 0.5, 2)
        self.assertEqual(len(shifted), len(samples))
        self.assertTrue(np.isfinite(shifted).all())
        frequencies = np.fft.rfftfreq(len(shifted), 1 / rate)
        peak = frequencies[np.abs(np.fft.rfft(shifted)).argmax()]
        self.assertAlmostEqual(peak, 440 * 2 ** (2 / 12), delta=3)

    def test_both_features_receive_identical_waveform_and_padding(self):
        seen = []

        def extractor(wave):
            seen.append(wave[0].numpy().copy())
            return torch.ones(1, 144, 257)

        def chroma(wave, rate, spec):
            seen.append(wave.copy())
            times = np.arange(553) * 2048 / 44100
            return times, np.ones((len(times), 24), np.float32)

        with patch.object(data.chroma, "extract", side_effect=chroma):
            cqt, chromatic = data.extract_pair(np.ones(44100, np.float32), 1, extractor, {})
        np.testing.assert_array_equal(seen[0], seen[1])
        self.assertEqual(len(seen[0]), data.SAMPLES)
        self.assertTrue(cqt[:10].all() and chromatic[:10].all())
        self.assertFalse(cqt[10:].any() or chromatic[10:].any())

    def test_preparation_recovers_sealed_records_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            plan = deepcopy(data.load_plan())
            root = Path(temporary)
            plan["cache_root"] = (root / "cache").as_posix()
            plan["tools_root"] = (root / "tools").as_posix()
            (root / "tools").mkdir()
            (root / "tools/tools.json").write_text("{}")
            identity = dict(roles=dict(one="train", two="validation"), raw_sources={})
            reference = dict(duration=1, events=[dict(time=0, duration=1, value="C:maj")])
            records = [
                (rid, reference, (np.ones(44100, np.float32), 44100), "sha")
                for rid in identity["roles"]
            ]

            def interrupted(*args):
                yield records[0]
                raise RuntimeError("interrupted")

            extract = Mock(
                return_value=(np.ones((257, 144), np.float32), np.ones((257, 24), np.float32))
            )
            with (
                patch.object(data, "identity", return_value=identity),
                patch.object(data, "load_author"),
                patch.object(data, "waveform", return_value=np.ones(44100, np.float32)),
                patch.object(data, "extract_pair", extract),
            ):
                with patch.object(data.chroma, "records", side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        data.prepare(plan, "guitarset")
                self.assertEqual(extract.call_count, 2)
                with patch.object(data.chroma, "records", return_value=iter(records)):
                    meta = data.prepare(plan, "guitarset")
                self.assertEqual(meta["status"], "complete")
                self.assertEqual(extract.call_count, 3)
                cache = data.cache_path(plan, "guitarset", False)
                (cache / "one.npz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    data.validate(cache, identity)

    def test_b14_routes_four_E_conditions_as_isolated_profile_train_processes(self):
        notebook = json.loads(
            Path("notebooks/baselines/b14_e_waveform_augmentation.ipynb").read_text()
        )
        source = next(
            "".join(c["source"])
            for c in notebook["cells"]
            if "def run_matrix" in "".join(c["source"])
        )
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        launch = Mock()
        scope = dict(
            plan=data.load_plan(),
            experiment=Path("unused"),
            plan_path=data.PLAN,
            sys=__import__("sys"),
            subprocess=Mock(run=launch),
            read=Mock(return_value=dict(elapsed_seconds=0, peak_cuda_bytes=0)),
            print=Mock(),
            compare=Mock(),
            write_json=Mock(),
        )
        exec(compile(tree, "b14-routing", "exec"), scope)
        for smoke, device in ((True, "cpu"), (False, "cuda")):
            launch.reset_mock()
            scope["run_matrix"]("smoke" if smoke else "full", device, smoke)
            commands = [c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands), 8)
            trained = [c for c in commands if c[c.index("--stage") + 1] == "train"]
            self.assertEqual(
                {c[c.index("--condition") + 1] for c in trained},
                set(data.load_plan()["conditions"]),
            )
            for command in commands:
                self.assertEqual("--profile" in command, command in trained)
                self.assertEqual("--smoke" in command, smoke)

    def test_export_is_fresh_clone_safe_and_separates_four_selected_weights(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            plan = deepcopy(data.load_plan())
            plan["cache_root"] = (root / "cache").relative_to(Path.cwd()).as_posix()
            experiment = root / "experiment"
            for smoke in (False, True):
                for corpus in data.CORPORA:
                    cache = data.cache_path(plan, corpus, smoke)
                    cache.mkdir(parents=True)
                    for name in ("metadata", "index", "references", "audio"):
                        (cache / (name + ".json")).write_text("{}")
            for condition in plan["conditions"]:
                train = experiment / "full" / condition / "train"
                train.mkdir(parents=True)
                (train / "best.pt").write_bytes(b"selected fixture")
                (train / "metrics.json").write_text("{}")
            with (
                patch.object(data, "load_plan", return_value=plan),
                patch.object(recipes, "compare", return_value={}),
            ):
                result, weights = recipes.export(experiment, data.PLAN, root / "results.zip")
                with zipfile.ZipFile(weights) as archive:
                    self.assertEqual(len(archive.namelist()), 4)
                with zipfile.ZipFile(result) as archive:
                    self.assertFalse(any(n.endswith(".pt") for n in archive.namelist()))
                    self.assertIn("experiment/export_manifest.json", archive.namelist())
                (experiment / "unexpected.npy").write_bytes(b"not allowed")
                with self.assertRaises(ValueError):
                    recipes.export(experiment, data.PLAN, root / "results.zip")


if __name__ == "__main__":
    unittest.main()
