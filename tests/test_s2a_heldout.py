"""S2a one-shot test scoring: preflight, exclusive ledger, access guard, validity, outcome rule,
frozen re-check and smoke, on synthetic fixtures; real-data checks only hash or use dev."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from acr.common.hashing import sha256_file, state_sha256
from acr.common.io import read_json, write_json
from acr.experiments.s2a import heldout, verify
from acr.experiments.t01 import guard
from acr.models.btc import BTCFrame
from acr.training.pseudo import ARMS, load_plan

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/student/s2a-test-scoring.json"
CHORDS = ("C:maj", "A:min", "F:maj", "G:7", "E:min", "D:min7", "C:maj7")
TINY = dict(
    feature_size=24,
    timestep=108,
    num_chords=170,
    input_dropout=0.2,
    layer_dropout=0.2,
    attention_dropout=0.2,
    relu_dropout=0.2,
    num_layers=1,
    num_heads=4,
    hidden_size=16,
    total_key_depth=16,
    total_value_depth=16,
    filter_size=16,
    loss="ce",
    probs_out=True,
)
REAL_DATA = (ROOT / "data/processed/whole-record-nnls1/full/billboard/metadata.json").is_file()
REAL_TEST_CACHE = (ROOT / "data/processed/t01-billboard-test-nnls1/metadata.json").is_file()


def write_cache(folder, ids, rng, pickled_labels):
    """NPZ (times, x, y) at the raw rate plus references.json; returns the references."""
    folder.mkdir(parents=True)
    references = {}
    for i, rid in enumerate(ids):
        frames = 2 * (40 + 9 * i)
        times = (np.arange(frames) * 0.125).astype(np.float32)
        x = rng.normal(size=(frames, 24)).astype(np.float32)
        # Object labels need pickle: any read of y with allow_pickle=False would raise.
        y = np.array([object()] * frames) if pickled_labels else np.zeros(frames, np.int64)
        np.savez_compressed(folder / (rid + ".npz"), times=times, x=x, y=y)
        duration = float(times[::2][-1]) + 0.0625
        cuts = np.r_[0.0, np.sort(rng.choice(np.arange(1, frames // 2), 3, replace=False)) * 0.25]
        cuts = np.r_[cuts, duration]
        events = [
            dict(time=float(a), duration=float(b - a), value=CHORDS[int(rng.integers(len(CHORDS)))])
            for a, b in zip(cuts[:-1], cuts[1:])
        ]
        references[rid] = dict(duration=duration, events=events)
    write_json(folder / "references.json", references)
    return references


class Fixture:
    """A synthetic config, test cache, dev cache, students and receipt rows in a temp folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        rng = np.random.default_rng(11)
        self.plan = load_plan(ROOT / "configs/student/s2a-pseudo-labels.json")
        spec = read_json(SPEC)
        self.test_ids = ["9001", "9002", "9003"]
        self.dev_ids = ["8001", "8002"]
        test_cache = self.folder / "test-cache"
        write_cache(test_cache, self.test_ids, rng, pickled_labels=True)
        write_json(test_cache / "members-read.json", [])
        write_json(test_cache / "metadata.json", dict(status="complete"))
        artifacts = {
            n: sha256_file(test_cache / n) for n in os.listdir(test_cache) if n != "metadata.json"
        }
        summary = self.folder / "t1-summary.json"
        write_json(
            summary, dict(test_cache=dict(path=test_cache.as_posix(), artifact_sha256=artifacts))
        )
        dev_cache = self.folder / "dev-cache"
        self.dev_references = write_cache(dev_cache, self.dev_ids, rng, pickled_labels=False)
        for name in ("full.tar.xz", "chordino.tar.xz"):
            (self.folder / name).write_bytes(b"forbidden")
        out = self.folder / "reports/test"
        spec["sources"].update(
            t1_summary=summary.as_posix(),
            test_cache=test_cache.as_posix(),
            test_cache_metadata_sha256=sha256_file(test_cache / "metadata.json"),
            dev_cache=dev_cache.as_posix(),
        )
        spec["forbidden_paths"] = [
            (self.folder / n).as_posix() for n in ("full.tar.xz", "chordino.tar.xz")
        ]
        spec["data"] = dict(test_recordings=3, dev_recordings=2)
        spec["test_guard"]["ledger"] = (out / "test-ledger.json").as_posix()
        spec["outputs"] = dict(
            analysis=(out / "analysis").as_posix(),
            setup_receipt=(out / "setup-verification.json").as_posix(),
        )
        torch.manual_seed(5)
        self.models, self.states = {}, {}
        for seed in spec["seeds"]:
            for arm in ARMS:
                model = BTCFrame(TINY).eval().requires_grad_(False)
                self.models[seed, arm] = model
                self.states[f"{seed}/{arm}"] = state_sha256(model.state_dict())
        self.lambdas = {
            f"{seed}/{arm}": spec["student_lambda"][arm][str(seed)]
            for seed in spec["seeds"]
            for arm in spec["hmm_arms"]
        }
        self.normalization = dict(mean=0.0, std=1.0, fit_partition="train")
        self.spec = spec
        self.receipt_rows, self.receipt_gate = self.receipt()
        spec["validity"]["expected_dev_verdict"] = self.receipt_gate["verdict"]
        self.spec_path = self.folder / "spec.json"
        write_json(self.spec_path, spec)
        self.loads = 0

    def frozen(self, rows=None):
        return dict(
            plan=self.plan,
            models=self.models,
            states=dict(self.states),
            lambdas=dict(self.lambdas),
            normalization=self.normalization,
            receipt_rows=rows or self.receipt_rows,
            receipt_gate=self.receipt_gate,
            consumed={},
        )

    def dev(self, spec, frozen, limit=None):
        ids = self.dev_ids[:limit] if limit else self.dev_ids
        references = {r: self.dev_references[r] for r in ids}
        cache = spec["sources"]["dev_cache"]
        return dict(
            cache=cache,
            ids=ids,
            songs=heldout.build_songs(cache, ids, references, frozen["normalization"]),
            references=references,
            cache_metadata_sha256=None,
        )

    def receipt(self):
        """Receipt rows as the S2a verifier recorded them: the dev rows of these students."""
        frozen = dict(models=self.models, lambdas=self.lambdas, normalization=self.normalization)
        dev = self.dev(self.spec, frozen)
        with patch.object(heldout, "log", lambda *a: None):
            systems, _, _ = heldout.score_split(
                frozen, dev["songs"], dev["references"], self.spec, "dev"
            )
        rows, gate_rows = {}, {}
        for seed in self.spec["seeds"]:
            for system in self.spec["systems"]:
                rows[heldout.receipt_key(seed, system)] = dict(rescored=systems[seed][system])
            for arm in ARMS:
                rows[f"{seed}/{arm}/selected/guitarset"] = dict(rescored=dict(tetrads=60.0))
                rows[f"{seed}/{arm}/selected/swd"] = dict(rescored=dict(tetrads=50.0))
            gate_rows[seed] = {
                arm: dict(
                    tetrads=systems[seed][arm]["tetrads"],
                    boundary_f1=systems[seed][arm]["boundary_f1"],
                    guitarset=60.0,
                    swd=50.0,
                )
                for arm in ARMS
            }
            gate_rows[seed]["a_hmm"] = systems[seed]["a_hmm"]["tetrads"]
        return rows, verify.locked_gate(gate_rows, self.plan)

    def run(self, mode="full", rows=None, clock=None, **kwargs):
        def loader(spec, checks):
            self.loads += 1
            checks.record("synthetic_pins", True)
            return self.frozen(rows)

        clean = heldout.frozen_code

        def frozen_code(path, spec):
            return dict(clean(path, spec), dirty=False)

        extra = dict(clock=clock) if clock else {}
        with (
            patch.object(heldout.holdout, "representatives", lambda split, part: self.test_ids),
            patch.object(heldout, "frozen_code", frozen_code),
            patch.object(heldout, "log", lambda *a: None),
        ):
            return heldout.main(
                self.spec_path,
                mode,
                frozen_loader=loader,
                dev_loader=self.dev,
                **extra,
                **kwargs,
            )

    @property
    def ledger(self):
        return Path(self.spec["test_guard"]["ledger"])

    @property
    def analysis(self):
        return Path(self.spec["outputs"]["analysis"])


class Orchestration(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.fixture = Fixture(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_full_run_writes_the_ledger_once_and_scores_the_roster(self):
        f = self.fixture
        summary = f.run()
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["validity"]["passed"])
        ledger = read_json(f.ledger)
        self.assertEqual(ledger["test_recordings"], f.test_ids)
        self.assertEqual(summary["test"]["recordings"], f.test_ids)
        self.assertEqual(ledger["frozen_parameters_sha256"], summary["frozen_parameters_sha256"])
        self.assertEqual(summary["test"]["frozen_recheck"], dict(passed=True, problems=[]))
        self.assertIn(
            summary["test"]["reading"]["outcome"], ("CONFIRMED", "NOT CONFIRMED", "REVERSED")
        )
        recordings = (f.analysis / "recordings.csv").read_text(encoding="utf-8")
        for rid in f.test_ids:
            self.assertEqual(recordings.count(f"billboard_test,20261119,a,{rid},"), 1)
        self.assertEqual(set(summary["test"]["bootstrap"]), {str(s) for s in f.spec["seeds"]})
        self.assertEqual(len(summary["test"]["bootstrap"]["20261119"]), 6)
        run = read_json(f.analysis / "run.json")
        self.assertEqual(
            set(run["artifact_sha256"]), {"summary.json", "main-table.csv", "recordings.csv"}
        )
        self.assertEqual(summary["access"]["read_before_ledger"], 0)
        self.assertGreater(summary["access"]["after_ledger"], 0)
        # (1)/(2) A second run refuses: the ledger exists (and the analysis folder too).
        with self.assertRaises(guard.TestAlreadyOpened):
            f.run()
        f.analysis.rename(f.analysis.with_name("moved"))
        with self.assertRaises(guard.TestAlreadyOpened):
            f.run()
        with self.assertRaises(guard.TestAlreadyOpened):
            guard.open_test(f.spec, {})

    def test_preflight_refuses_existing_analysis_or_receipt(self):
        f = self.fixture
        f.analysis.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            f.run()
        with self.assertRaises(FileExistsError):
            f.run("dry")
        self.assertEqual(f.loads, 0)
        f.analysis.rmdir()
        receipt = Path(f.spec["outputs"]["setup_receipt"])
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            f.run("dry")
        self.assertFalse(f.ledger.exists())

    def test_ledger_precedes_every_test_read_and_forbidden_archives_never_open(self):
        f = self.fixture
        events = []
        cache = heldout.AccessGuard.key(f.spec["sources"]["test_cache"]) + os.sep
        forbidden = {heldout.AccessGuard.key(p) for p in f.spec["forbidden_paths"]}
        ledger = heldout.AccessGuard.key(f.ledger)
        code = sha256_file.__code__

        def audit(event, args):
            if event != "open" or not args or not isinstance(args[0], (str, os.PathLike)):
                return
            key = os.path.normcase(os.path.abspath(os.fspath(args[0])))
            if key == ledger:
                events.append("ledger")
            elif key in forbidden:
                events.append("forbidden")
            elif key.startswith(cache):
                hashing = heldout._called_from(sys._getframe(1), code)
                events.append("hash" if hashing else "read:" + os.path.basename(key))

        sys.addaudithook(audit)
        start = len(events)
        f.run()
        seen = events[start:]
        # Audit hooks cannot be removed; this one only records while it is in scope.
        events = []
        self.assertNotIn("forbidden", seen)
        first_read = next(i for i, e in enumerate(seen) if e.startswith("read:"))
        self.assertLess(seen.index("ledger"), first_read)
        self.assertTrue(all(e == "hash" for e in seen[: seen.index("ledger")]))
        self.assertIn("read:references.json", seen)

    def test_guard_refuses_reads_before_the_ledger(self):
        f = self.fixture
        npz = Path(f.spec["sources"]["test_cache"]) / "9001.npz"
        with heldout.AccessGuard(f.spec["forbidden_paths"], f.spec["sources"]["test_cache"]) as g:
            self.assertEqual(sha256_file(npz), sha256_file(npz))
            with self.assertRaises(PermissionError):
                np.load(npz)
            with self.assertRaises(PermissionError):
                read_json(npz.with_name("references.json"))
            with self.assertRaises(PermissionError):
                Path(f.spec["forbidden_paths"][0]).read_bytes()
            g.ledger_written = True
            with np.load(npz, allow_pickle=False) as saved:
                self.assertEqual(saved["x"].shape[1], 24)
                with self.assertRaises(ValueError):
                    saved["y"]
            with self.assertRaises(PermissionError):
                Path(f.spec["forbidden_paths"][1]).read_bytes()
        self.assertEqual(g.counts["read_before_ledger"], 2)
        self.assertEqual(len(g.refused), 4)
        npz.read_bytes()  # outside the guard nothing is checked

    def test_validity_failure_writes_no_ledger(self):
        f = self.fixture
        rows = copy.deepcopy(f.receipt_rows)
        rows["20261120/b/selected/billboard"]["rescored"]["tetrads"] += 0.06
        summary = f.run(rows=rows)
        self.assertEqual(summary["status"], "INVALID")
        self.assertFalse(summary["validity"]["passed"])
        self.assertFalse(summary["validity"]["within_tolerance"])
        self.assertFalse(summary["test_opened"])
        self.assertFalse(f.ledger.exists())
        self.assertEqual(summary["access"]["after_ledger"], 0)

    def test_pin_mismatch_stops_before_validity_and_ledger(self):
        f = self.fixture
        npz = Path(f.spec["sources"]["test_cache"]) / "9002.npz"
        npz.write_bytes(npz.read_bytes() + b"\0")
        with self.assertRaises(heldout.Stop):
            f.run()
        self.assertFalse(f.ledger.exists())
        self.assertFalse(f.analysis.exists())
        receipt = f.run("dry")
        self.assertEqual(receipt["status"], "STOP")
        self.assertEqual(receipt["checks"]["test_cache_bytes"]["mismatches"], ["9002.npz"])
        self.assertFalse(f.ledger.exists())

    def test_budget_and_dirty_tree_stop_before_the_ledger(self):
        f = self.fixture
        ticks = iter([0.0] + [3 * 3600.0] * 100)
        summary = f.run(clock=lambda: next(ticks))
        self.assertEqual(summary["status"], "STOP_budget_exceeded")
        self.assertFalse(f.ledger.exists())
        f.analysis.rename(f.analysis.with_name("budget-analysis"))
        with patch.object(heldout, "frozen_code", lambda p, s: dict(dirty=True)):
            with self.assertRaises(heldout.Stop):
                heldout.main(f.spec_path, "full")
        self.assertFalse(f.ledger.exists())

    def test_stop_before_ledger_receipt(self):
        f = self.fixture
        receipt = f.run("dry")
        self.assertEqual(receipt["status"], "stopped_before_ledger")
        self.assertTrue(receipt["would_open_test"])
        self.assertFalse(receipt["ledger_exists"])
        self.assertFalse(receipt["test_opened"])
        self.assertEqual(receipt["access"]["read_before_ledger"], 0)
        self.assertEqual(receipt["access"]["after_ledger"], 0)
        self.assertGreater(receipt["access"]["hash_before_ledger"], 0)
        self.assertFalse(f.ledger.exists())
        self.assertFalse(f.analysis.exists())
        self.assertTrue(Path(f.spec["outputs"]["setup_receipt"]).is_file())

    def test_smoke_with_dev_stand_ins_never_writes_the_ledger(self):
        f = self.fixture
        output = f.folder / "smoke"
        summary = f.run("smoke", output=output, smoke_songs=1)
        self.assertEqual(summary["status"], "smoke")
        self.assertFalse(f.ledger.exists())
        self.assertFalse(summary["test_opened"])
        self.assertEqual(summary["smoke_stand_in"]["recordings"], f.dev_ids[:1])
        self.assertEqual(summary["smoke_stand_in"]["frozen_recheck"], [])
        self.assertEqual(summary["access"]["after_ledger"], 0)
        self.assertEqual(summary["access"]["read_before_ledger"], 0)
        with self.assertRaises(FileExistsError):
            f.run("smoke", output=f.analysis.parent / "analysis", smoke_songs=1)


class FrozenRecheck(unittest.TestCase):
    def test_recheck_detects_changed_weights_lambda_or_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Fixture(folder)
            frozen = f.frozen()
            parameters = heldout.frozen_parameters(frozen, f.spec, f.test_ids)
            digest = guard.parameters_sha256(parameters)
            self.assertEqual(heldout.recheck(frozen, parameters, digest), [])
            changed = copy.deepcopy(parameters)
            changed["student_lambda"]["20261119/a"] += 1e-9
            self.assertIn("frozen parameter hash changed", heldout.recheck(frozen, changed, digest))
            with torch.no_grad():
                next(f.models[20261121, "c"].parameters()).add_(1e-3)
            self.assertEqual(
                heldout.recheck(frozen, parameters, digest),
                ["20261121/c: student weights changed"],
            )


class OutcomeRule(unittest.TestCase):
    rule = read_json(SPEC)["test_rule"]

    def rows(self, primary, other=(0.0, 0.0, 0.0)):
        result = {}
        for name in ("b_minus_a", *self.rule["replication"], *self.rule["disagreement"]):
            values = list(primary if name == "b_minus_a" else other)
            result[name] = dict(per_seed=values, mean=sum(values) / len(values))
        return result

    def test_margins_are_read_from_the_config(self):
        self.assertEqual(self.rule["primary"], "b_minus_a")
        self.assertEqual(self.rule["margin"], 0.3)
        self.assertEqual(self.rule["minimum_seeds"], 2)

    def test_boundaries(self):
        outcome = lambda values: heldout.test_outcome(self.rows(values), self.rule)["outcome"]
        self.assertEqual(outcome([0.3, 0.3, 0.3]), "CONFIRMED")  # exactly the margin
        self.assertEqual(outcome([0.3, 0.3, 0.6]), "CONFIRMED")
        self.assertEqual(outcome([0.29, 0.29, 0.62]), "NOT CONFIRMED")  # mean 0.4, one seed
        self.assertEqual(outcome([0.9, 0.0, 0.0]), "NOT CONFIRMED")  # mean 0.3, 1 seed
        self.assertEqual(outcome([0.3, 0.3, -0.3]), "NOT CONFIRMED")  # 2 seeds, mean 0.1
        self.assertEqual(outcome([0.1, 0.1, 0.1]), "NOT CONFIRMED")
        self.assertEqual(outcome([0.0, 0.0, 0.0]), "REVERSED")
        self.assertEqual(outcome([0.5, -0.5, 0.0]), "REVERSED")
        self.assertEqual(outcome([-0.1, -0.2, 0.0]), "REVERSED")

    def test_changed_margin_changes_the_reading(self):
        rule = dict(self.rule, margin=0.5)
        self.assertEqual(
            heldout.test_outcome(self.rows([0.4, 0.4, 0.4]), rule)["outcome"], "NOT CONFIRMED"
        )
        rule = dict(self.rule, minimum_seeds=1)
        self.assertEqual(
            heldout.test_outcome(self.rows([0.9, 0.0, 0.0]), rule)["outcome"], "CONFIRMED"
        )

    def test_secondary_labels(self):
        reading = heldout.test_outcome(self.rows([0.0] * 3, [0.3, 0.3, 0.0]), self.rule)
        for name in self.rule["replication"]:
            self.assertEqual(reading["secondary"][name]["label"], "does not replicate")
        reading = heldout.test_outcome(self.rows([0.0] * 3, [0.3, 0.3, 0.3]), self.rule)
        self.assertEqual(reading["secondary"]["d_minus_a"]["label"], "replicates")
        self.assertTrue(reading["secondary"]["d_minus_b"]["label"].startswith("reaches the margin"))
        self.assertIn("stays rejected", reading["secondary"]["d_minus_c"]["label"])


class Scoring(unittest.TestCase):
    def test_lab_path_tetrads_equal_the_evaluator_and_sevenths_are_scored(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Fixture(folder)
            dev = f.dev(f.spec, f.frozen())
            model = f.models[20261119, "a"]
            row, per_song, recordings = heldout.score_system(model, dev["songs"], dev["references"])
            for item in recordings:
                self.assertEqual(
                    item["tetrads"], per_song[item["recording"]]["metrics"]["tetrads"]["score"]
                )
                self.assertIsNotNone(item["sevenths"])
            self.assertEqual(
                set(row),
                {
                    *heldout.METRICS,
                    "sevenths",
                    "boundary_f1",
                    "boundary_f1_0.1",
                    "boundary_f1_0.2",
                    "boundary_f1_0.5",
                    "over",
                    "under",
                    "seg",
                    "changes_per_song",
                },
            )
            self.assertEqual(row["boundary_f1"], row["boundary_f1_0.2"])
            self.assertEqual(row["seg"], min(row["over"], row["under"]))

    def test_known_answer_sevenths_on_a_constant_prediction(self):
        """Constant C:maj prediction (BTC id 1) on C:maj then C:maj7: known pooled scores."""

        def constant(model, x):
            logits = torch.full((170, len(x)), -10.0)
            logits[1] = 10.0
            return logits

        song = dict(
            x=np.zeros((20, 24), np.float32),
            times=np.arange(20, dtype=np.float32) * 0.5,
            y=np.full(20, heldout.LABELS_NOT_LOADED),
            coverage_end=10.0,
        )
        events = [
            dict(time=0.0, duration=5.0, value="C:maj"),
            dict(time=5.0, duration=5.0, value="C:maj7"),
        ]
        reference = dict(duration=10.0, events=events)
        with patch("acr.evaluation.btc.predict_frames", constant):
            row, _, recordings = heldout.score_system(
                torch.nn.Identity(), {"s": song}, {"s": reference}
            )
        # C:maj vs C:maj7: correct under root/majmin, wrong under sevenths/tetrads.
        self.assertAlmostEqual(row["root"], 100.0)
        self.assertAlmostEqual(row["majmin"], 100.0)
        self.assertAlmostEqual(row["sevenths"], 50.0)
        self.assertAlmostEqual(row["tetrads"], 50.0)
        self.assertAlmostEqual(recordings[0]["sevenths"], 0.5)
        self.assertEqual(row["changes_per_song"], 0)


class LockedConfig(unittest.TestCase):
    spec = heldout.load_spec(SPEC)

    def test_identity_and_lock(self):
        self.assertEqual(self.spec["protocol"], "s2a-billboard-test-once-v1")
        self.assertEqual(self.spec["locked"]["by"], "PhatLavar")
        self.assertEqual(self.spec["locked"]["date"], "2026-12-12")
        self.assertTrue(self.spec["locked"]["protocol_note_sha256"].startswith("8f9eb0d1"))
        self.assertEqual(self.spec["budget"]["max_cpu_hours"], 2)
        self.assertEqual(self.spec["validity"]["max_abs_points"], 0.05)
        self.assertEqual(self.spec["validity"]["endpoints"], 18)
        self.assertEqual(
            self.spec["test_guard"]["ledger"],
            "reports/student/s2a-pseudo-labels/test/test-ledger.json",
        )

    def test_lambdas_equal_the_receipt(self):
        receipt = read_json(ROOT / self.spec["sources"]["result_verification"])
        students = receipt["checks"]["student_hmm_lambda"]["students"]
        for arm in self.spec["hmm_arms"]:
            for seed in self.spec["seeds"]:
                self.assertEqual(
                    self.spec["student_lambda"][arm][str(seed)],
                    students[f"{seed}/{arm}"]["penalty"],
                )

    def test_scored_ids_are_the_111_split_representatives_and_the_t1_pins(self):
        from acr.data.billboard import holdout

        previous = os.getcwd()
        os.chdir(ROOT)
        try:
            ids = holdout.representatives(self.spec["sources"]["billboard_split"], "test")
            pins = read_json(self.spec["sources"]["t1_summary"])["test_cache"]["artifact_sha256"]
        finally:
            os.chdir(previous)
        self.assertEqual(len(ids), 111)
        self.assertEqual(ids, sorted(n[:-4] for n in pins if n.endswith(".npz")))

    @unittest.skipUnless(REAL_TEST_CACHE, "T1 test cache not present")
    def test_real_test_cache_bytes_match_the_pins_by_hashing_only(self):
        previous = os.getcwd()
        os.chdir(ROOT)
        try:
            checks = verify.Checks()
            with heldout.AccessGuard(
                self.spec["forbidden_paths"], self.spec["sources"]["test_cache"]
            ) as g:
                ids = heldout.check_test_cache(self.spec, checks)
        finally:
            os.chdir(previous)
        self.assertEqual(len(ids), 111)
        self.assertEqual(g.counts["read_before_ledger"], 0)
        self.assertEqual(g.counts["hash_before_ledger"], 114)


@unittest.skipUnless(REAL_DATA, "local whole-record Billboard cache not present")
class DevSongConstruction(unittest.TestCase):
    def test_build_songs_equals_load_inputs_on_dev_songs(self):
        from acr.data.student import load_inputs

        spec = heldout.load_spec(SPEC)
        previous = os.getcwd()
        os.chdir(ROOT)
        try:
            normalization = dict(spec["normalization"], train_ids=heldout.gs_train_ids())
            data = load_inputs(
                dict(billboard_plan="configs/baselines/billboard-mixture.json"),
                normalization,
                False,
            )
            ids = sorted(data["validation"]["billboard"])[:3]
            songs = heldout.build_songs(
                spec["sources"]["dev_cache"], ids, data["references"]["billboard"], normalization
            )
        finally:
            os.chdir(previous)
        for rid in ids:
            expected = data["validation"]["billboard"][rid]
            for key in ("x", "times", "weights"):
                np.testing.assert_array_equal(songs[rid][key], expected[key])
                self.assertEqual(songs[rid][key].dtype, expected[key].dtype)
            self.assertEqual(songs[rid]["coverage_end"], expected["coverage_end"])
            self.assertTrue((songs[rid]["y"] == heldout.LABELS_NOT_LOADED).all())


if __name__ == "__main__":
    unittest.main()
