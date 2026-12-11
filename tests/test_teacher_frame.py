"""Known answers for the frozen frame teacher F: pinned restore, loading and decoding."""

import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from acr.common.hashing import sha256_bytes, state_sha256
from acr.decoding.hmm import count_changes, viterbi_penalty
from acr.decoding.smoothing import smooth_argmax
from acr.models.btc import BTCFrame
from acr.teachers import frame

CONFIG = dict(
    feature_size=24,
    timestep=108,
    num_chords=170,
    input_dropout=0.0,
    layer_dropout=0.0,
    attention_dropout=0.0,
    relu_dropout=0.0,
    num_layers=1,
    num_heads=2,
    hidden_size=16,
    total_key_depth=16,
    total_value_depth=16,
    filter_size=16,
    loss="ce",
    probs_out=True,
)
PREFIX = "full/billboard/btc/train/"


def write_bundle(folder, tamper=None):
    """Synthetic B13-like export with one tiny F; returns (plan path, bundle path, state pin)."""
    torch.manual_seed(0)
    model = BTCFrame(CONFIG)
    buffer = io.BytesIO()
    torch.save(dict(state_dict=model.state_dict(), update=7), buffer)
    payload = buffer.getvalue()
    members = {
        PREFIX
        + "run.json": json.dumps(
            dict(
                status="complete",
                parameter_count=1,
                identity=dict(
                    arm="billboard", frontend=dict(model_config=CONFIG), plan=dict(seed=1)
                ),
            )
        ).encode(),
        PREFIX
        + "metrics.json": json.dumps(
            dict(selected_state_sha256=state_sha256(model.state_dict()), selected_update=7)
        ).encode(),
        PREFIX + "inputs.json": json.dumps(dict(normalization=dict(mean=0.5, std=2.0))).encode(),
    }
    manifest = json.dumps({name: sha256_bytes(raw) for name, raw in members.items()}).encode()
    if tamper:
        members[tamper] = members[tamper] + b" "
    bundle = folder / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("root/export_manifest.json", manifest)
        for name, raw in members.items():
            archive.writestr("root/" + name, raw)
        archive.writestr("root/" + PREFIX + "best.pt", payload)
    pin = dict(
        family="btc",
        update=7,
        state_sha256=state_sha256(model.state_dict()),
        checkpoint_sha256=sha256_bytes(payload),
    )
    (folder / "evidence.json").write_text(json.dumps(dict(teachers=dict(F=pin))))
    plan = folder / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                teachers=dict(root="root", manifest_sha256=sha256_bytes(manifest)),
                teacher_evidence=str(folder / "evidence.json"),
            )
        )
    )
    return plan, bundle, pin, payload


class RestoreTests(unittest.TestCase):
    def test_restore_load_predict(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plan, bundle, pin, payload = write_bundle(folder)
            info = frame.restore(plan, folder / "teachers", bundle)
            self.assertEqual((folder / "teachers/F.pt").read_bytes(), payload)
            self.assertEqual(info["F"]["normalization"], dict(mean=0.5, std=2.0))
            self.assertEqual(
                sorted(info["consumed"]),
                sorted(PREFIX + n for n in ("run.json", "metrics.json", "inputs.json")),
            )
            self.assertNotIn("E", info)
            self.assertEqual(frame.restore(plan, folder / "teachers", bundle), info)
            model = frame.load(folder / "teachers")
            self.assertFalse(model.training)
            self.assertEqual(state_sha256(model.state_dict()), pin["state_sha256"])
            logits = frame.predict_logits(model, np.zeros((130, 24), dtype=np.float32))
            self.assertEqual(tuple(logits.shape), (170, 130))
            (folder / "teachers/F.pt").write_bytes(payload + b"0")
            with self.assertRaises(ValueError):
                frame.load(folder / "teachers")

    def test_restore_rejects_changed_members_and_pins(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plan, bundle, _, _ = write_bundle(folder, tamper=PREFIX + "metrics.json")
            with self.assertRaises(ValueError):
                frame.restore(plan, folder / "teachers", bundle)
            self.assertFalse((folder / "teachers").exists())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plan, bundle, pin, _ = write_bundle(folder)
            evidence = dict(teachers=dict(F=dict(pin, checkpoint_sha256="0" * 64)))
            (folder / "evidence.json").write_text(json.dumps(evidence))
            with self.assertRaises(ValueError):
                frame.restore(plan, folder / "teachers", bundle)

    def test_from_checkpoint_checks_state_pin(self):
        with tempfile.TemporaryDirectory() as folder:
            _, _, pin, payload = write_bundle(Path(folder))
        with self.assertRaises(ValueError):
            frame.from_checkpoint(payload, CONFIG, "0" * 64, pin["update"])
        with self.assertRaises(ValueError):
            frame.from_checkpoint(payload, CONFIG, pin["state_sha256"], pin["update"] + 1)


class DecodeTests(unittest.TestCase):
    def test_decoders_known_answers(self):
        logits = np.zeros((9, 170))
        logits[:, 5] = 3.0
        logits[4, 7] = 4.0
        np.testing.assert_array_equal(frame.decode(logits, "argmax"), logits.argmax(1))
        self.assertEqual(count_changes(frame.decode(logits, "argmax")), 2)
        np.testing.assert_array_equal(frame.decode(logits, "smooth", 0), logits.argmax(1))
        np.testing.assert_array_equal(frame.decode(logits, "smooth", 2.0), np.full(9, 5))
        np.testing.assert_array_equal(frame.decode(logits, "viterbi", 0.0), logits.argmax(1))
        np.testing.assert_array_equal(frame.decode(logits, "viterbi", 1e6), np.full(9, 5))
        with self.assertRaises(ValueError):
            frame.decode(logits, "beam")

    def test_decoders_match_the_s2a_bank_expressions(self):
        z = np.random.default_rng(1).normal(size=(170, 60))
        logits = torch.from_numpy(z).double().T.numpy()
        np.testing.assert_array_equal(
            frame.decode(logits, "viterbi", 3.0),
            viterbi_penalty(torch.log_softmax(torch.from_numpy(logits), dim=1).numpy(), [3.0])[0],
        )
        np.testing.assert_array_equal(
            frame.decode(logits, "smooth", 1.5), smooth_argmax(logits, 1.5)
        )
        self.assertEqual(frame.decode(logits, "argmax").dtype, np.int64)


if __name__ == "__main__":
    unittest.main()
