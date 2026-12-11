"""S2a result verifier: a real smoke matrix on synthetic inputs, packaged as an export, then
passing, tampered, incomplete, wrong-pin and gate-mismatch archives."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.experiments.s2a import run, verify
from acr.training.pseudo import ARMS, load_plan

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/student/s2a-pseudo-labels.json"
STEP = 0.2
CHORDS = ("C:maj", "A:min", "F:maj", "G:7", "E:min", "D:min7")
MODEL = dict(
    feature_size=24,
    timestep=108,
    num_chords=170,
    input_dropout=0.2,
    layer_dropout=0.2,
    attention_dropout=0.2,
    relu_dropout=0.2,
    num_layers=8,
    num_heads=4,
    hidden_size=128,
    total_key_depth=128,
    total_value_depth=128,
    filter_size=128,
    loss="ce",
    probs_out=True,
)


def song(rng, frames, with_labels=True):
    times = np.arange(frames) * STEP
    coverage = frames * STEP
    result = dict(
        x=rng.normal(size=(frames, 24)).astype(np.float32),
        times=times,
        weights=np.diff(np.r_[times, coverage]).astype(np.float32),
    )
    if with_labels:
        result.update(y=rng.integers(0, 21, size=frames) * 8 + 1, coverage_end=coverage)
    return result


def reference(rng, frames):
    duration = frames * STEP
    cuts = np.r_[0.0, np.sort(rng.choice(np.arange(1, frames), 3, replace=False)) * STEP, duration]
    events = [
        dict(time=float(a), duration=float(b - a), value=CHORDS[int(rng.integers(len(CHORDS)))])
        for a, b in zip(cuts[:-1], cuts[1:])
    ]
    return dict(duration=duration, events=events)


def synthetic(folder):
    """Synthetic load_inputs/load_bank results, fake cache snapshots and a smoke bank."""
    rng = np.random.default_rng(7)
    data = dict(train={}, validation={}, references={}, cache_metadata_sha256={})
    for corpus in chroma.CORPORA:
        data["train"][corpus] = {f"t{i}": song(rng, 50 + 7 * i) for i in range(2)}
        data["validation"][corpus] = {f"v{i}": song(rng, 40 + 9 * i) for i in range(2)}
        data["references"][corpus] = {
            rid: reference(rng, len(s["times"])) for rid, s in data["validation"][corpus].items()
        }
        cache = folder / "cache/smoke" / corpus
        cache.mkdir(parents=True)
        write_json(cache / "metadata.json", dict(identity=dict(corpus=corpus), artifact_sha256={}))
        write_json(cache / "references.json", data["references"][corpus])
        write_json(cache / "index.json", [])
        data["cache_metadata_sha256"][corpus] = sha256_file(cache / "metadata.json")
    normalization = dict(mean=0.0, std=1.0, fit_partition="train")
    data["normalization"] = normalization
    hidden = {f"h{i}": song(rng, 60 + 5 * i, with_labels=False) for i in range(2)}
    labels = {
        arm: {rid: rng.integers(0, 169, size=len(s["times"])) for rid, s in hidden.items()}
        for arm in ("b", "c", "d")
    }
    return data, hidden, labels, dict(normalization=normalization, model_config=MODEL)


def make_export(folder):
    """Run every smoke stage with the real S2a code on synthetic inputs; package the export."""
    data, hidden, labels, meta = synthetic(folder)
    experiment = folder / "s2a-pseudo-labels-v1"
    bank = experiment / "bank/smoke"
    bank.mkdir(parents=True)
    write_json(bank / "metadata.json", dict(meta, replay=dict(passed=None)))
    with (
        patch.object(run, "validate_bank", lambda b, p, s: read_json(Path(b) / "metadata.json")),
        patch.object(run, "load_inputs", lambda plan, normalization, smoke: data),
        patch.object(run, "load_bank", lambda b, m, arm, n: (hidden, labels.get(arm, {}))),
    ):
        plan = load_plan(PLAN)
        for seed in plan["seeds"]:
            for arm in ARMS:
                where = experiment / "smoke" / str(seed) / arm
                run.run(PLAN, bank, arm, seed, where / "profile", "cpu", True, "profile")
                run.run(
                    PLAN, bank, arm, seed, where / "train", "cpu", True, "train", where / "profile"
                )
                if arm in plan["hmm_controls"]:
                    run.decode_stage(
                        PLAN, bank, arm, seed, where / "train", where / "hmm", "cpu", True
                    )
        run.compare(experiment / "smoke", PLAN, bank, "cpu", True)
    results, weights = verify.smoke_export(
        experiment, folder / "export" / run.RESULTS_NAME, folder / "cache", PLAN
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    pins = dict(
        plan_sha256_lf=lf_sha256(PLAN),
        bank_metadata_sha256=sha256_file(bank / "metadata.json"),
        revision=revision,
        source_sha256_lf={
            p.as_posix(): lf_sha256(p) for p in sorted(Path("src/acr").rglob("*.py"))
        },
    )
    return data, results, weights, pins


def rewrite(source, destination, changes, manifest=True):
    """Copy a results ZIP replacing (bytes) or dropping (None) members; optionally re-hash."""
    with zipfile.ZipFile(source) as old:
        members = {n: old.read(n) for n in old.namelist()}
    root = verify.ROOT
    for name, content in changes.items():
        if content is None:
            members.pop(root + name)
        else:
            members[root + name] = content
    if manifest:
        listed = json.loads(members[root + "export_manifest.json"])
        for name, content in changes.items():
            if content is None:
                listed.pop(name)
            else:
                listed[name] = hashlib.sha256(content).hexdigest()
        members[root + "export_manifest.json"] = (json.dumps(listed, indent=2) + "\n").encode()
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as new:
        for name, content in members.items():
            new.writestr(name, content)
    return destination


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.data, cls.results, cls.weights, cls.pins = make_export(cls.folder)
        cls.count = 0

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, results=None, weights=None, pins=None):
        VerifierTests.count += 1
        output = self.folder / "receipts" / f"{self.count}.json"
        return verify.verify(
            results or self.results,
            weights or self.weights,
            output,
            smoke=True,
            plan_path=PLAN,
            pins=pins or self.pins,
            load=lambda plan, normalization, smoke: self.data,
            local_cache=self.folder / "cache",
        )

    def fresh(self, name):
        return self.folder / "variants" / name / run.RESULTS_NAME

    def member(self, name):
        with zipfile.ZipFile(self.results) as archive:
            return archive.read(verify.ROOT + name)

    def test_passing_archive(self):
        receipt = self.check()
        self.assertEqual(receipt["status"], "passed", receipt["failures"])
        rescoring = receipt["checks"]["rescoring"]
        self.assertEqual(rescoring["endpoints"], 3 * 4 * 3 + 3 * 2)
        self.assertLessEqual(max(rescoring["max_abs_difference_points"].values()), 1e-9)
        self.assertFalse(receipt["test"]["scored"])
        self.assertTrue(receipt["checks"]["gate"]["passed"])
        self.assertTrue(receipt["not_verified"])
        with self.assertRaises(FileExistsError):
            verify.verify(self.results, self.weights, self.folder / "receipts/1.json", smoke=True)

    def test_tampered_member_fails_manifest(self):
        name = "smoke/20261119/b/train/selected/billboard/per_song.json"
        path = self.fresh("tampered")
        path.parent.mkdir(parents=True)
        rewrite(self.results, path, {name: self.member(name) + b" "}, manifest=False)
        receipt = self.check(results=path)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn(name, receipt["checks"]["results_manifest"]["changed"])

    def test_missing_run_fails_completeness(self):
        with zipfile.ZipFile(self.results) as archive:
            names = [
                n.removeprefix(verify.ROOT)
                for n in archive.namelist()
                if n.startswith(verify.ROOT + "smoke/20261120/c/")
            ]
        path = self.fresh("missing")
        path.parent.mkdir(parents=True)
        rewrite(self.results, path, dict.fromkeys(names))
        receipt = self.check(results=path)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("completeness", receipt["failures"])
        self.assertIn(
            "missing stage smoke/20261120/c/train/", receipt["checks"]["completeness"]["problems"]
        )

    def test_extra_member_is_reported(self):
        path = self.fresh("extra")
        path.parent.mkdir(parents=True)
        rewrite(self.results, path, {"smoke/notes.txt": b"x"})
        receipt = self.check(results=path)
        self.assertEqual(receipt["checks"]["unexpected_members"]["members"], ["smoke/notes.txt"])
        self.assertEqual(receipt["status"], "failed")

    def test_wrong_bank_or_config_pin_fails(self):
        receipt = self.check(pins=dict(self.pins, bank_metadata_sha256="0" * 64))
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("bank_pin", receipt["failures"])
        receipt = self.check(pins=dict(self.pins, plan_sha256_lf="0" * 64))
        self.assertIn("config_pin", receipt["failures"])
        self.assertIn("identity_pins", receipt["failures"])
        receipt = self.check(pins=dict(self.pins, revision="0" * 40))
        self.assertIn("identity_pins", receipt["failures"])

    def test_gate_mismatch_fails(self):
        name = "smoke/comparison.json"
        comparison = json.loads(self.member(name))
        self.assertNotEqual(comparison["gate"]["verdict"], "PASS")
        comparison["gate"]["verdict"] = "PASS"
        comparison["gate"]["test_authorized"] = True
        path = self.fresh("gate")
        path.parent.mkdir(parents=True)
        rewrite(self.results, path, {name: (json.dumps(comparison, indent=2) + "\n").encode()})
        receipt = self.check(results=path)
        self.assertEqual(receipt["failures"], ["gate"])
        self.assertIn("verdict", receipt["checks"]["gate"]["rescored_recomputation_differences"])

    def test_altered_checkpoint_fails(self):
        path = self.folder / "variants/weights/" / (run.RESULTS_NAME[:-4] + "-checkpoints.zip")
        path.parent.mkdir(parents=True)
        with zipfile.ZipFile(self.weights) as old, zipfile.ZipFile(path, "x") as new:
            names = old.namelist()
            for name in names:
                new.writestr(name, old.read(names[0]))
        receipt = self.check(weights=path)
        self.assertIn("selected_checkpoints", receipt["failures"])

    def test_verifier_never_opens_test_or_label_archives(self):
        opened = []

        def audit(event, args):
            if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
                opened.append(str(args[0]))

        sys.addaudithook(audit)
        start = len(opened)
        receipt = self.check()
        seen = opened[start:]
        # Audit hooks cannot be removed; later opens elsewhere are ignored by slicing.
        self.assertEqual(receipt["status"], "passed", receipt["failures"])
        self.assertFalse(
            [p for p in seen if "full.tar.xz" in p or "data/raw" in p.replace("\\", "/")]
        )
        self.assertFalse([p for p in seen if "chordino" in p])
        text = (ROOT / "src/acr/experiments/s2a/verify.py").read_text(encoding="utf-8")
        for forbidden in ("read_events", "chroma.records", "full.tar.xz", "test_cache"):
            self.assertNotIn(forbidden, text)


class GateEquivalenceTests(unittest.TestCase):
    plan = load_plan(PLAN)

    def test_locked_gate_equals_the_run_gate_on_random_rows(self):
        rng = np.random.default_rng(3)
        for trial in range(300):
            rows = {}
            for seed in self.plan["seeds"]:
                base = 46 + rng.normal()
                rows[seed] = {
                    arm: dict(
                        tetrads=base + rng.choice([0.0, 0.2, 0.4, 0.6, 1.0]) * (arm != "a"),
                        boundary_f1=30 + rng.normal(),
                        guitarset=60 + rng.normal(scale=0.8),
                        swd=50 + rng.normal(scale=0.8),
                    )
                    for arm in ARMS
                }
                rows[seed]["a_hmm"] = None if trial % 7 == 0 else base + rng.normal(scale=0.3)
            mine, theirs = verify.locked_gate(rows, self.plan), run.gate(rows, self.plan)
            self.assertEqual(verify.gate_differences(mine, theirs, 1e-12), [], trial)

    def test_margins_come_from_the_config(self):
        plan = json.loads(json.dumps(self.plan))
        seeds = plan["seeds"]
        rows = {
            s: {
                **{a: dict(tetrads=46.0, boundary_f1=30, guitarset=60, swd=50) for a in "abc"},
                "d": dict(tetrads=46.45, boundary_f1=30, guitarset=60, swd=50),
                "a_hmm": 46.0,
            }
            for s in seeds
        }
        self.assertEqual(verify.locked_gate(rows, plan)["verdict"], "FAIL")
        plan["gate"]["d_minus_a"] = 0.4
        self.assertEqual(verify.locked_gate(rows, plan)["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
