"""S2a known-answer tests: label-free hidden features, pseudo targets, objective and gate."""

from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acr.common.hashing import sha256_file
from acr.common.io import write_json
from acr.data import pseudo
from acr.data.student import StudentWindows
from acr.decoding import hmm
from acr.decoding.smoothing import smooth_argmax
from acr.experiments.s2a import run as s2a, targets as pseudo_targets
from acr.models.btc import project_to_btc
from acr.training import pseudo as objective
from acr.training import student as s1

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/student/s2a-pseudo-labels.json"


def chordino_csv(frames, offset=0.0):
    step = 2048 / 44100
    return "".join(
        f'"x",{i * step:.9f},' + ",".join(f"{offset + (i + j) % 5:.3f}" for j in range(24)) + "\n"
        for i in range(frames)
    )


def write_tar(path, members):
    with tarfile.open(path, "w:xz") as archive:
        for name, text in members.items():
            payload = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


class HiddenFeatureTests(unittest.TestCase):
    def test_hidden_reader_never_opens_annotation_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            features = folder / "billboard-2.0-chordino.tar.xz"
            write_tar(
                features,
                {
                    "x/0004/bothchroma.csv": chordino_csv(5),
                    "x/0004/tuning.csv": "ignored",
                    "x/0005/bothchroma.csv": chordino_csv(4, 1.0),
                    "x/0003/bothchroma.csv": chordino_csv(3),
                },
            )
            write_tar(folder / "full.tar.xz", {"x/0004/full.lab": "0 1 A:maj\n"})
            opened = []

            def audit(event, args):
                if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
                    opened.append(str(args[0]))

            sys.addaudithook(audit)
            start = len(opened)
            rows = list(pseudo.hidden_features(["0005", "0004"], features))
            seen = opened[start:]
            # Audit hooks cannot be removed; later opens elsewhere are ignored by slicing.
            self.assertEqual([r[0] for r in rows], ["0004", "0005"])
            self.assertTrue(any(p.endswith("billboard-2.0-chordino.tar.xz") for p in seen))
            self.assertFalse(any("full.tar.xz" in p for p in seen), seen)
            self.assertEqual(rows[0][2].shape, (5, 24))
            with self.assertRaises(ValueError):
                list(pseudo.hidden_features(["0004"], folder / "full.tar.xz"))
            with self.assertRaises(FileNotFoundError):
                list(pseudo.hidden_features(["0004", "0009"], features))

    def test_feature_modules_do_not_reference_label_loaders(self):
        for path in (
            "src/acr/data/pseudo.py",
            "src/acr/experiments/s2a/targets.py",
            "src/acr/teachers/frame.py",
            "src/acr/decoding/smoothing.py",
        ):
            text = (ROOT / path).read_text(encoding="utf-8")
            self.assertNotIn("read_events", text)
            self.assertNotIn("chroma.records", text)
            self.assertNotIn('"data/raw/full.tar.xz"', text)

    def test_hidden_roster_is_146_representatives_disjoint_from_labeled(self):
        from acr.data.billboard.admission import roles

        roster = pseudo.hidden_roster(ROOT / "splits/billboard-v1.csv")
        _, selected = roles(ROOT / "splits/billboard-v1.csv")
        self.assertEqual(len(roster), 146)
        self.assertFalse(set(roster) & set(selected))
        self.assertEqual(roster, sorted(roster))

    def test_hidden_grid_is_trimmed_to_feature_extent(self):
        times = np.arange(7) * 2048 / 44100
        x = np.arange(7 * 24, dtype=np.float32).reshape(7, 24)
        song = pseudo.hidden_song(times, x)
        np.testing.assert_array_equal(song["times"], times[::2])
        np.testing.assert_array_equal(song["x"], x[::2])
        self.assertAlmostEqual(song["coverage_end"], times[6] + 2048 / 22050)
        np.testing.assert_allclose(song["weights"], np.full(4, 2048 / 22050), rtol=1e-6)
        self.assertEqual(len(pseudo.hidden_song(times, x, frames=2)["times"]), 2)


class PseudoTargetTests(unittest.TestCase):
    def test_smoothing_zero_is_argmax_and_removes_a_blip(self):
        logits = np.zeros((9, 170))
        logits[:, 5] = 3.0
        logits[4, 7] = 4.0
        np.testing.assert_array_equal(smooth_argmax(logits, 0), logits.argmax(1))
        self.assertEqual(hmm.count_changes(smooth_argmax(logits, 0)), 2)
        np.testing.assert_array_equal(smooth_argmax(logits, 2.0), np.full(9, 5))
        with self.assertRaises(ValueError):
            smooth_argmax(logits, -1)

    def test_sigma_match_uses_only_predicted_changes(self):
        rng = np.random.default_rng(0)
        logits = [rng.normal(size=(200, 170)) for _ in range(2)]
        target = sum(
            hmm.count_changes(
                hmm.viterbi_penalty(torch.log_softmax(torch.tensor(z), 1).numpy(), [3.0])[0]
            )
            for z in logits
        )
        spec = dict(sigma_grid_frames=[0, 1, 2, 4, 8], bisection_steps=12, count_tolerance=0.01)
        result = pseudo_targets.match_sigma(logits, target, spec)
        self.assertEqual(result["status"], "matched")
        got = sum(hmm.count_changes(smooth_argmax(z, result["penalty"])) for z in logits)
        self.assertLessEqual(abs(got - target), 0.01 * target)

    def test_x_ignored_n_kept(self):
        np.testing.assert_array_equal(
            pseudo.training_targets([0, 168, 169, 167]), [0, -100, 169, 167]
        )
        with self.assertRaises(ValueError):
            pseudo.training_targets([170])

    def test_pooled_statistics_known_answer(self):
        w = [np.ones(4, dtype=np.float32)]
        labels = dict(
            b=[np.array([1, 2, 1, 168])],
            c=[np.array([1, 1, 1, 169])],
            d=[np.array([1, 1, 1, 1])],
        )
        stats = pseudo_targets.pooled_statistics(labels, w)
        self.assertEqual(stats["b"]["changes"], 3)
        self.assertEqual(stats["d"]["change_rate"], 0)
        self.assertAlmostEqual(stats["b"]["unknown_fraction"], 0.25)
        self.assertAlmostEqual(stats["c"]["no_chord_fraction"], 0.25)
        self.assertAlmostEqual(stats["agreement"]["b-c"], 0.5)
        self.assertAlmostEqual(stats["agreement"]["c-d"], 0.75)

    def test_pseudo_windows_are_label_independent_and_masked(self):
        songs = {
            "0004": dict(
                times=np.arange(110) * 0.1,
                x=np.ones((110, 24), np.float32),
                weights=np.full(110, 0.1, np.float32),
            )
        }
        a = pseudo.PseudoWindows(songs, {"0004": np.full(110, 168)})
        b = pseudo.PseudoWindows(songs, {"0004": np.arange(110) % 170})
        self.assertEqual(a.windows, b.windows)
        self.assertEqual(a.windows, [("0004", 0), ("0004", 108)])
        x, y, w = b[1]
        self.assertEqual(x.shape, (24, 108))
        self.assertEqual(y[:2].tolist(), [108, 109])
        self.assertTrue((y[2:] == -100).all() and (w[2:] == 0).all())
        self.assertTrue((a[0][1] == -100).all())

    def test_pseudo_sampler_is_seed_plus_offset_with_replacement(self):
        sampler = pseudo.PseudoSampler(50, 20261119, 1, 8)
        rng = np.random.default_rng(20261120)
        for _ in range(3):
            self.assertEqual(sampler.draw(), rng.integers(50, size=8).tolist())

    def test_human_windows_match_s1_windows(self):
        songs = {
            "r": dict(
                x=np.random.default_rng(1).normal(size=(130, 24)).astype(np.float32),
                y=np.arange(130) % 169,
                times=np.arange(130) * 0.1,
                weights=np.full(130, 0.1, np.float32),
            )
        }
        targets = {"r": {t: np.zeros((130, 2), dtype=np.int64) for t in ("F", "E")}}
        reference, human = StudentWindows(songs, targets), pseudo.HumanWindows(songs)
        self.assertEqual(reference.windows, human.windows)
        for i in range(len(human)):
            for u, v in zip(reference[i][:3], human[i]):
                torch.testing.assert_close(u, v)


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.x = torch.randn(4, 24, 108)
        self.y = torch.randint(-1, 169, (4, 108))
        self.y[self.y < 0] = -100
        self.w = torch.rand(4, 108) / 10
        self.px = torch.randn(3, 24, 108)
        self.py = torch.randint(0, 170, (3, 108))
        self.py[:, ::5] = -100
        self.pw = torch.rand(3, 108) / 10
        self.model = nn.Conv1d(24, 170, 1)

    def test_weighted_ce_known_answer(self):
        logits = torch.zeros(1, 170, 2)
        logits[0, 3, 0] = 2.0
        total, mass = objective.weighted_ce(
            logits, torch.tensor([[3, -100]]), torch.tensor([[0.5, 0.25]])
        )
        expected = -(2.0 - np.log(np.exp(2.0) + 169)) * 0.5
        self.assertAlmostEqual(float(total), expected, places=5)
        self.assertAlmostEqual(mass, 0.5)

    def test_arm_a_equals_s1_human_update(self):
        a, b = deepcopy(self.model), deepcopy(self.model)
        oa, ob = torch.optim.SGD(a.parameters(), lr=0.1), torch.optim.SGD(b.parameters(), lr=0.1)
        empty = torch.full((4, 108, 2), -100, dtype=torch.long)
        objective.optimizer_step(a, oa, (self.x, self.y, self.w), None, "a", "cpu", 2, 0.3)
        s1.optimizer_step(b, ob, (self.x, self.y, self.w, empty, empty), "human", "cpu", 4)
        for u, v in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(u, v)

    def test_pseudo_arm_gradient_is_mixed_objective(self):
        a, b = deepcopy(self.model), deepcopy(self.model)
        oa, ob = torch.optim.SGD(a.parameters(), lr=0.1), torch.optim.SGD(b.parameters(), lr=0.1)
        result = objective.optimizer_step(
            a, oa, (self.x, self.y, self.w), (self.px, self.py, self.pw), "d", "cpu", 2, 0.3
        )
        labels = project_to_btc(self.y)
        lh = (
            F.cross_entropy(b(self.x), labels, ignore_index=-100, reduction="none") * self.w
        ).sum()
        lh = lh / (self.w * (labels != -100)).sum()
        lp = (
            F.cross_entropy(b(self.px), self.py, ignore_index=-100, reduction="none") * self.pw
        ).sum()
        lp = lp / (self.pw * (self.py != -100)).sum()
        ob.zero_grad()
        (0.7 * lh + 0.3 * lp).backward()
        ob.step()
        for u, v in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-7)
        self.assertAlmostEqual(result["pseudo_loss"], float(lp), places=4)

    def test_pseudo_x_frames_do_not_change_the_update(self):
        a, b = deepcopy(self.model), deepcopy(self.model)
        oa, ob = torch.optim.SGD(a.parameters(), lr=0.1), torch.optim.SGD(b.parameters(), lr=0.1)
        other = self.px.clone()
        other[:, :, ::5] = 100.0
        objective.optimizer_step(
            a, oa, (self.x, self.y, self.w), (self.px, self.py, self.pw), "b", "cpu", 4, 0.3
        )
        objective.optimizer_step(
            b, ob, (self.x, self.y, self.w), (other, self.py, self.pw), "b", "cpu", 4, 0.3
        )
        # A Conv1d(kernel 1) sees each frame independently, so masked frames contribute nothing.
        for u, v in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-7)

    def test_stream_contract(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        with self.assertRaises(ValueError):
            objective.optimizer_step(
                self.model, opt, (self.x, self.y, self.w), None, "b", "cpu", 2, 0.3
            )
        with self.assertRaises(ValueError):
            objective.optimizer_step(
                self.model,
                opt,
                (self.x, self.y, self.w),
                (self.px, self.py, self.pw),
                "a",
                "cpu",
                2,
                0.3,
            )

    def test_plan_is_locked(self):
        plan = objective.load_plan(PLAN)
        self.assertEqual(plan["pseudo"]["alpha"], 0.3)
        changed = json.loads(PLAN.read_text(encoding="utf-8"))
        changed["pseudo"]["alpha"] = 0.5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                objective.load_plan(path)


class DecodeTests(unittest.TestCase):
    def test_viterbi_decoder_matches_hmm_and_argmax_hook_is_identity(self):
        from acr.evaluation.btc import evaluate

        torch.manual_seed(0)
        logits = torch.randn(170, 40)
        path = s2a.viterbi_decoder(3.0)("r", logits)
        expected = hmm.viterbi_penalty(torch.log_softmax(logits.double(), 0).T.numpy(), [3.0])[0]
        self.assertEqual(path.dtype, torch.long)
        np.testing.assert_array_equal(path.numpy(), expected)

        model = nn.Conv1d(24, 170, 1)
        model.feature_size = 24
        times = np.arange(30) * 0.1
        songs = {
            "r": dict(
                x=np.random.default_rng(2).normal(size=(30, 24)).astype(np.float32),
                times=times,
                y=np.zeros(30, dtype=np.int64),
                coverage_end=3.0,
            )
        }
        refs = {"r": dict(duration=3.0, events=[dict(time=0.0, duration=3.0, value="C:maj")])}
        plain = evaluate(model, songs, refs, save_logits=False)
        hooked = evaluate(model, songs, refs, save_logits=False, decode=lambda _, z: z.argmax(0))
        self.assertEqual(plain["metrics"], hooked["metrics"])


def rows(values):
    """values[seed] = (a, b, c, d, a_hmm) Billboard Tetrads; BF1/G/S held equal."""
    result = {}
    for seed, (a, b, c, d, h) in values.items():
        result[seed] = {
            arm: dict(tetrads=t, boundary_f1=30.0, guitarset=60.0, swd=50.0)
            for arm, t in zip("abcd", (a, b, c, d))
        }
        result[seed]["a_hmm"] = h
    return result


class GateTests(unittest.TestCase):
    plan = objective.load_plan(PLAN)

    def test_pass_partial_fail_unclassified(self):
        g = lambda v: s2a.gate(rows(v), self.plan)["verdict"]
        seeds = (20261119, 20261120, 20261121)
        self.assertEqual(g({s: (46.6, 46.8, 46.8, 47.4, 46.9) for s in seeds}), "PASS")
        self.assertEqual(g({s: (46.6, 47.2, 46.8, 47.3, 46.9) for s in seeds}), "PARTIAL")
        self.assertEqual(g({s: (46.6, 46.9, 46.9, 47.0, 46.7) for s in seeds}), "FAIL")
        # d gains 0.6 over a but fails d-b, while neither b nor c gains 0.5: no rule applies.
        self.assertEqual(g({s: (46.6, 47.0, 46.6, 47.2, 46.6) for s in seeds}), "UNCLASSIFIED")

    def test_two_of_three_seed_rule(self):
        v = {
            20261119: (46.6, 46.6, 46.6, 48.6, 46.6),
            20261120: (46.6, 46.6, 46.6, 46.7, 46.6),
            20261121: (46.6, 46.6, 46.6, 46.7, 46.6),
        }
        result = s2a.gate(rows(v), self.plan)
        self.assertGreaterEqual(result["contrasts"]["d_minus_a"]["mean"], 0.5)
        self.assertEqual(result["contrasts"]["d_minus_a"]["seeds_meeting"], 1)
        self.assertFalse(result["contrasts"]["d_minus_a"]["holds"])
        self.assertNotEqual(result["verdict"], "PASS")

    def test_guards_hmm_missing_and_validity_flag(self):
        seeds = (20261119, 20261120, 20261121)
        r = rows({s: (46.6, 46.8, 46.8, 47.4, 46.9) for s in seeds})
        for s in seeds:
            r[s]["d"]["swd"] = 48.9
        self.assertNotEqual(s2a.gate(r, self.plan)["verdict"], "PASS")
        r = rows({s: (46.6, 46.8, 46.8, 47.4, None) for s in seeds})
        self.assertFalse(s2a.gate(r, self.plan)["a_hmm_available"])
        self.assertNotEqual(s2a.gate(r, self.plan)["verdict"], "PASS")
        r = rows({s: (45.0, 45.0, 45.0, 45.0, 45.0) for s in seeds})
        self.assertTrue(s2a.gate(r, self.plan)["s1_human_replication_flag"])
        self.assertFalse(s2a.gate(r, self.plan)["test_authorized"])

    def test_paired_bootstrap_known_answers(self):
        song = lambda c, e: dict(metrics=dict(tetrads=dict(correct_seconds=c, eligible_seconds=e)))
        spec = dict(seed=1, resamples=200, interval=[2.5, 97.5])
        first = {"x": song(5, 10), "y": song(2, 10)}
        self.assertEqual(s2a.paired_bootstrap(first, first, spec), [0.0, 0.0])
        shifted = {"x": song(6, 10), "y": song(3, 10)}
        low, high = s2a.paired_bootstrap(shifted, first, spec)
        self.assertAlmostEqual(low, 10.0)
        self.assertAlmostEqual(high, 10.0)


class BankTransportTests(unittest.TestCase):
    def make_bank(self, folder, smoke):
        identity = pseudo_targets.bank_identity(PLAN, smoke)
        (folder / "billboard").mkdir(parents=True)
        meta = dict(status="complete", identity=identity, artifact_sha256={}, records={})
        for rid in identity["roster"]:
            name = f"billboard/{rid}.npz"
            np.savez_compressed(folder / name, b=np.zeros(3, dtype=np.int64))
            meta["artifact_sha256"][name] = sha256_file(folder / name)
            meta["records"][rid] = {}
        write_json(folder / "metadata.json", meta)

    def test_package_install_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.make_bank(folder / "full", False)
            self.make_bank(folder / "smoke", True)
            pins = {
                m: sha256_file(folder / m / "metadata.json") for m in ("full", "smoke")
            }
            output = folder / "out" / (pseudo_targets.INPUT_NAME + ".zip")
            pseudo_targets.package(PLAN, folder / "full", folder / "smoke", output)
            with self.assertRaises(ValueError):
                pseudo_targets.package(PLAN, folder / "full", folder / "smoke", output)
            installed = pseudo_targets.install_bank(folder / "out", folder / "bank", PLAN, pins)
            self.assertEqual(
                pseudo_targets.validate_bank(installed / "smoke", PLAN, True)["status"], "complete"
            )
            expanded = folder / "kaggle" / pseudo_targets.INPUT_NAME
            with zipfile.ZipFile(output) as archive:
                archive.extractall(folder / "kaggle")
            again = pseudo_targets.install_bank(folder / "kaggle", folder / "bank2", PLAN, pins)
            self.assertTrue((again / "full/metadata.json").is_file() and expanded.is_dir())
            name = next((installed / "smoke/billboard").iterdir())
            name.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                pseudo_targets.validate_bank(installed / "smoke", PLAN, True)
            with self.assertRaises(ValueError):
                pseudo_targets.install_bank(
                    folder / "out", folder / "bank3", PLAN, dict(pins, full="0" * 64)
                )


if __name__ == "__main__":
    unittest.main()
