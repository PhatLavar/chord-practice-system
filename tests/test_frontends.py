import ast
import csv
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import os
import zipfile

import soundfile as sf

import numpy as np
import torch

from acr.data import nnls
from acr.data.multicorpus import read
from acr.experiments.baselines.frontends import Frontend
from acr.experiments.baselines import frontends, mixture
from acr.models.btc import predict_frames
from acr.models.ted import greedy_tokens
from acr.training import btc, ted

PLAN = Path("configs/baselines/frontend-comparison.json")
REPEATS = Path("configs/baselines/frontend-repeats.json")


class FrontendTests(unittest.TestCase):
    def test_repeat_seed_reaches_initialization_and_sampler_with_unchanged_recipe(self):
        original = Frontend(PLAN, "cqt").base_plan()
        hashes, draws = [], []
        for seed in (20261120, 20261121):
            frontend = Frontend(REPEATS, "cqt", seed)
            base = frontend.base_plan()
            expected = dict(original, seed=seed)
            self.assertEqual(base, expected)
            for family in ("btc", "ted"):
                cfg, budget = mixture.effective(base, family, "mixture", False)
                self.assertEqual(cfg["seed"], seed)
                self.assertEqual(budget["updates"], 2000 if family == "btc" else 1800)
            cfg, _ = mixture.effective(base, "btc", "mixture", False)
            native, _ = frontend.initialize(cfg, "cpu", "btc")
            cfg["model"]["feature_size"] = 24
            chroma, _ = Frontend(REPEATS, "chroma", seed).initialize(cfg, "cpu", "btc")
            self.assertEqual(native.frontend_backbone_sha256, chroma.frontend_backbone_sha256)
            hashes.append(native.frontend_backbone_sha256)
            sizes = dict(guitarset=100, swd=100)
            a = mixture.SourceSampler(sizes, ["guitarset", "swd"], base["seed"])
            b = mixture.SourceSampler(sizes, ["guitarset", "swd"], seed)
            draws.append(a.draw(16))
            self.assertEqual(draws[-1], b.draw(16))
            self.assertEqual(
                frontend.cache("guitarset", "btc", False),
                Frontend(PLAN, "chroma").cache("guitarset", "btc", False),
            )
        self.assertNotEqual(*hashes)
        self.assertNotEqual(*draws)
        with self.assertRaisesRegex(ValueError, "outside"):
            Frontend(REPEATS, "chroma", 20261119)
        with self.assertRaises(ValueError):
            Frontend(PLAN, "chroma", 20261120)

    @staticmethod
    def repeat_pairs():
        pairs = []
        for seed, delta in ((20261120, 0.02), (20261121, -0.01)):
            conditions = {
                condition: {
                    stage: {
                        corpus: dict(
                            metrics={
                                metric: dict(score=0.4 + (delta if condition == "chroma" else 0))
                                for metric in ("root", "majmin", "triads", "tetrads")
                            }
                        )
                        for corpus in ("guitarset", "swd")
                    }
                    for stage in ("selected", "terminal")
                }
                for condition in ("cqt", "chroma")
            }
            pairs.append(
                dict(
                    protocol=dict(seed=seed),
                    smoke=False,
                    families={f: dict(conditions=conditions) for f in ("btc", "ted")},
                )
            )
        return pairs

    def test_repeat_aggregate_uses_paired_deltas_and_rejects_incomplete_or_smoke(self):
        pairs = self.repeat_pairs()
        result = frontends.summarize_repeats(pairs)
        stats = result["families"]["ted"]["selected"]["equal_corpus_mean"]["tetrads"]
        np.testing.assert_allclose(stats["chroma_minus_cqt"]["values"], [2.0, -1.0])
        self.assertAlmostEqual(stats["chroma_minus_cqt"]["mean"], 0.5)
        self.assertAlmostEqual(stats["chroma_minus_cqt"]["sample_std"], 3 / 2**0.5)
        self.assertEqual(stats["positive_seeds"], 1)
        for invalid in (pairs[:1], pairs[::-1], [pairs[0], pairs[0]]):
            with self.assertRaises(ValueError):
                frontends.summarize_repeats(invalid)
        pairs[0]["smoke"] = True
        with self.assertRaises(ValueError):
            frontends.summarize_repeats(pairs)

    def test_repeat_comparison_rejects_changed_runtime_and_unchanged_initialization(self):
        pairs = self.repeat_pairs()

        def record(path):
            seed = 20261120 if "seed20261120" in str(path) else 20261121
            return dict(
                identity=dict(
                    plan=dict(seed=seed), frontend=dict(plan=dict(seed=seed)), runtime="fixed"
                ),
                frontend_backbone_sha256=str(seed),
            )

        with (
            patch.object(frontends, "compare", side_effect=pairs),
            patch.object(frontends, "read", side_effect=record),
        ):
            # Plan loading shares read(), so keep that boundary real.
            with patch.object(
                frontends, "load_plan", return_value=dict(seeds=[20261120, 20261121])
            ):
                result = frontends.compare_repeats(Path("unused"), REPEATS, "cuda")
                self.assertEqual(result["n"], 2)
        for failure in ("runtime", "initialization"):

            def invalid(path):
                value = record(path)
                if failure == "runtime":
                    value["identity"]["runtime"] = str(path)
                else:
                    value["frontend_backbone_sha256"] = "identical"
                return value

            with (
                patch.object(frontends, "compare", side_effect=pairs),
                patch.object(frontends, "load_plan", return_value=dict(seeds=[20261120, 20261121])),
                patch.object(frontends, "read", side_effect=invalid),
            ):
                with self.assertRaisesRegex(ValueError, "inputs/runtime"):
                    frontends.compare_repeats(Path("unused"), REPEATS, "cuda")

    def test_repeat_notebook_launches_both_seeds_with_profile_linkage(self):
        notebook = read("notebooks/baselines/b12_cqt_chroma_fe_seed_repeat.ipynb")
        source = next(
            "".join(c["source"])
            for c in notebook["cells"]
            if "def run_matrix" in "".join(c["source"])
        )
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        launch = Mock()
        scope = dict(
            seeds=[20261120, 20261121],
            experiment=Path("unused"),
            plan_path=REPEATS,
            sys=__import__("sys"),
            subprocess=Mock(run=launch),
            read=Mock(return_value=dict(elapsed_seconds=0, peak_cuda_bytes=0)),
            compare=Mock(),
            compare_repeats=Mock(),
            write_json=Mock(),
            print=Mock(),
        )
        exec(compile(tree, "b12-routing", "exec"), scope)
        for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
            launch.reset_mock()
            scope["run_matrix"](mode, device, smoke)
            commands = [call.args[0] for call in launch.call_args_list]
            self.assertEqual(len(commands), 16)
            for seed in (20261120, 20261121):
                selected = [c for c in commands if c[c.index("--seed") + 1] == str(seed)]
                self.assertEqual(len(selected), 8)
                self.assertEqual(sum(c[c.index("--stage") + 1] == "train" for c in selected), 4)
            for command in commands:
                self.assertEqual("--smoke" in command, smoke)
                stage = command[command.index("--stage") + 1]
                self.assertEqual("--profile" in command, stage == "train")
                if stage == "train":
                    output = Path(command[command.index("--output") + 1])
                    self.assertEqual(
                        Path(command[command.index("--profile") + 1]), output.parent / "profile"
                    )

    def test_repeat_export_contains_eight_weights_and_reuses_sealed_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "repeat"
            for seed in (20261120, 20261121):
                for mode in ("smoke", "full"):
                    for condition in ("cqt", "chroma"):
                        for family in ("btc", "ted"):
                            folder = (
                                experiment
                                / ("seed" + str(seed))
                                / mode
                                / condition
                                / family
                                / "train"
                            )
                            folder.mkdir(parents=True)
                            (folder / "best.pt").write_bytes(b"test checkpoint inventory only")
                            (folder / "metrics.json").write_text("{}")
            destination = Path(directory) / "results.zip"
            pairs = self.repeat_pairs()
            with (
                patch.object(frontends, "compare", side_effect=lambda *a: pairs[0]),
                patch.object(
                    frontends, "compare_repeats", return_value=frontends.summarize_repeats(pairs)
                ),
            ):
                for _ in range(2):
                    result, weights = frontends.export(experiment, REPEATS, destination)
                    with zipfile.ZipFile(weights) as archive:
                        self.assertEqual(len(archive.namelist()), 8)
                        self.assertTrue(all("/full/" in name for name in archive.namelist()))
                    with zipfile.ZipFile(result) as archive:
                        self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
                        self.assertIn("repeat/inputs/repeat-summary.json", archive.namelist())
                        manifest = json.loads(archive.read("repeat/export_manifest.json"))
                        for name, sha in manifest.items():
                            self.assertEqual(
                                hashlib.sha256(archive.read("repeat/" + name)).hexdigest(), sha
                            )

    def test_audio_cache_keeps_frame_targets_and_pads_event_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "data/raw/guitarset"
            raw.mkdir(parents=True)
            stream = io.BytesIO()
            sf.write(
                stream, np.ones(88200, dtype=np.float32) * 0.1, 44100, format="WAV", subtype="FLOAT"
            )
            waveform = stream.getvalue()
            sha = hashlib.sha256(waveform).hexdigest()
            with zipfile.ZipFile(raw / "audio_mono-mic.zip", "w") as archive:
                archive.writestr("recording_mic.wav", waveform)
            original = Path.cwd()
            try:
                os.chdir(root)
                for family in ("btc", "ted"):
                    native, cache = root / family, root / (family + "-chroma")
                    native.mkdir()
                    metadata = dict(audio_sha256={"recording": sha})
                    (native / "metadata.json").write_text(json.dumps(metadata))
                    (native / "references.json").write_text(
                        json.dumps({"recording": dict(duration=2.0, events=[])})
                    )
                    if family == "btc":
                        times = np.arange(22) * 2048 / 22050
                        targets = np.arange(22, dtype=np.int64)
                        targets[0] = -100
                        np.savez(native / "recording.npz", times=times, y=targets)
                    else:
                        (native / "admission.json").write_text(
                            json.dumps(dict(recordings={"recording": dict(audio_sha256=sha)}))
                        )
                        (native / "index.json").write_text(
                            json.dumps(
                                [
                                    dict(
                                        recording="recording",
                                        feature=0,
                                        start=0.0,
                                        duration=2.0,
                                        tokens=[286, 287],
                                    )
                                ]
                            )
                        )
                    with patch(
                        "acr.data.nnls.extract",
                        return_value=(
                            np.arange(552) * nnls.STEP / nnls.RATE,
                            np.ones((552, 24), dtype=np.float32),
                        ),
                    ) as extraction:
                        nnls.prepare(native, cache, {}, family, "guitarset", {"recording"})
                    if family == "btc":
                        with np.load(cache / "recording.npz") as arrays:
                            np.testing.assert_array_equal(arrays["times"], times)
                            np.testing.assert_array_equal(arrays["y"], targets)
                            self.assertEqual(arrays["x"].shape, (22, 24))
                    else:
                        self.assertEqual(len(extraction.call_args.args[0]), 1128960)
                        self.assertEqual(np.load(cache / "0.npy").shape, (257, 24))
            finally:
                os.chdir(original)

    def test_csv_and_time_alignment_preserve_values_not_chord_targets(self):
        stream = io.StringIO()
        writer = csv.writer(stream)
        for i in range(5):
            writer.writerow(["input.wav" if i == 0 else "", i * nnls.STEP / nnls.RATE, *([i] * 24)])
        times, x = nnls.parse_csv(stream.getvalue())
        aligned, error = nnls.align(times, x, np.array([0, 0.1, 0.2]))
        np.testing.assert_array_equal(aligned[:, 0], [0, 2, 4])
        self.assertLessEqual(error, nnls.STEP / nnls.RATE)
        with self.assertRaisesRegex(ValueError, "cover"):
            nnls.align(times, x, np.array([10.0]))
        with self.assertRaises(ValueError):
            nnls.parse_csv(stream.getvalue().replace("input.wav,0.0,", "input.wav,nan,"))
        with self.assertRaises(ValueError):
            nnls.parse_csv("input.wav,0,1,2\n")

    def test_cache_rejects_modified_values_and_extra_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            np.save(cache / "0.npy", np.zeros((257, 24), dtype=np.float32))
            expected = dict(ids=["train_recording"])
            metadata = dict(
                status="complete",
                identity=expected,
                artifact_sha256={"0.npy": nnls.digest(cache / "0.npy")},
            )
            (cache / "metadata.json").write_text(json.dumps(metadata))
            nnls.validate(cache, expected)
            np.save(cache / "0.npy", np.ones((257, 24), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                nnls.validate(cache, expected)
            (cache / "extra").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                nnls.validate(cache, expected)

    def test_native_plan_protects_old_caches_and_preserves_optimization(self):
        frontend = Frontend(PLAN, "chroma")
        original = read(frontend.plan["mixture_config"])
        changed = frontend.base_plan()
        for corpus in ("guitarset", "swd"):
            for family in ("btc", "ted"):
                self.assertNotEqual(
                    changed["sources"][corpus][family + "_cache"],
                    original["sources"][corpus][family + "_cache"],
                )
                changed["sources"][corpus][family + "_cache"] = original["sources"][corpus][
                    family + "_cache"
                ]
        self.assertEqual(changed, original)

    def test_full_btc_chroma_backward_and_paired_backbone(self):
        frontend = Frontend(PLAN, "chroma")
        cfg = read("configs/baselines/btc-b11-guitarset-batch16.json")
        native, _ = btc.initialize(cfg, "cpu")
        cfg["model"]["feature_size"] = 24
        adapted, optimizer = frontend.initialize(cfg, "cpu", "btc")
        for name, value in native.state_dict().items():
            if value.shape == adapted.state_dict()[name].shape:
                self.assertTrue(torch.equal(value, adapted.state_dict()[name]), name)
        x = torch.randn(2, 24, 108)
        result = btc.optimizer_step(
            adapted, optimizer, x, torch.ones((2, 108), dtype=torch.long), 1
        )
        self.assertEqual(result["scored_frames"], 216)
        self.assertEqual(
            predict_frames(adapted, np.ones((110, 24), dtype=np.float32)).shape, (170, 110)
        )
        with self.assertRaises(ValueError):
            adapted(torch.randn(1, 144, 108))

    @unittest.skipUnless(
        Path("runs/external/ACR_seq2seq/full_train/model.py").exists(),
        "Pinned external E source needed",
    )
    def test_full_event_chroma_backward_decode_and_paired_backbone(self):
        frontend = Frontend(PLAN, "chroma")
        cfg = read("configs/baselines/ted-b11-budget300.json")
        native, _ = ted.initialize(cfg, "cpu")
        cfg["model"]["d_src_enc"] = 24
        adapted, optimizer = frontend.initialize(cfg, "cpu", "ted")
        for name, value in native.state_dict().items():
            if not name.startswith(("ln_src_enc.", "enc_emb.")):
                self.assertTrue(torch.equal(value, adapted.state_dict()[name]), name)
        features = np.ones((1, 257, 24), dtype=np.float32)
        rows = [dict(feature=0, tokens=[286, 0, 257, 270, 287])]
        measured = ted.token_loss(adapted, features, rows, "cpu", 1, optimizer, 1)
        self.assertEqual(measured["updates"], 1)
        self.assertTrue(np.isfinite(measured["loss"]))
        generated = greedy_tokens(
            adapted, torch.from_numpy(features), 25.6, max_tokens=8, vocabulary_size=289
        )
        self.assertIn("tokens", generated)
        with self.assertRaises(ValueError):
            greedy_tokens(adapted, torch.ones(1, 257, 144), 25.6, max_tokens=8, vocabulary_size=289)


if __name__ == "__main__":
    unittest.main()
