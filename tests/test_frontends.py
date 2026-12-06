import csv
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import zipfile

import soundfile as sf

import numpy as np
import torch

from acr.data import nnls
from acr.data.multicorpus import read
from acr.experiments.baselines.frontends import Frontend
from acr.models.btc import predict_frames
from acr.models.ted import greedy_tokens
from acr.training import btc, ted

PLAN = Path("configs/baselines/frontend-comparison.json")


class FrontendTests(unittest.TestCase):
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
