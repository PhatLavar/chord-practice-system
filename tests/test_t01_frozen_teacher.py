"""Known-answer checks for T1 (calibration, gate outcomes, test guard, cache builder, scoring).

Synthetic arrays and archives only; no project data and no Billboard test label is read.
"""

import io
import json
import math
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import mir_eval
import numpy as np

from acr.decoding import hmm
from acr.experiments.step0.run import bootstrap as step0_bootstrap
from acr.experiments.t01 import guard, rules
from acr.experiments.t01.scoring import Scorer, cluster_bootstrap, evaluate, support
from acr.verification.gates import unit_totals

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/teachers/t01-frozen-teacher-baseline.json").read_text("utf-8"))
SELECTION = PLAN["selection"]
STEP = 1 / 4096


def log_rows(rows):
    return np.log(np.asarray(rows, dtype=np.float64))


def real_change(frames=50, confidence=0.99):
    """Confident A -> B change: one reference change, kept by every decoder setting tested."""
    rows = [[confidence, 1 - confidence]] * frames + [[1 - confidence, confidence]] * frames
    return log_rows(rows), np.r_[np.zeros(frames), np.ones(frames)].astype(np.int64)


def center_weight(sigma, truncate=4.0):
    """Closed-form centre tap of scipy's normalized truncated Gaussian kernel."""
    radius = int(truncate * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1)
    return 1.0 / np.exp(-0.5 * (offsets / sigma) ** 2).sum()


class Calibration(unittest.TestCase):
    def test_lambda_known_answer_matches_blip_cost_within_one_bisection_step(self):
        # One-frame blip: Viterbi keeps it iff its gain g exceeds 2 * lambda (ties stay).
        target_lambda = PLAN["validity"]["lambda_step0"]
        q = 1 / (1 + math.exp(2 * target_lambda))
        blip = log_rows([[0.9, 0.1]] * 5 + [[q, 1 - q]] + [[0.9, 0.1]] * 5)
        train = [(blip, np.zeros(11, dtype=np.int64)), real_change()]
        result = rules.calibrate(train, "viterbi", SELECTION["lambda_grid"], SELECTION)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["changes"], 1)
        self.assertEqual(result["target"], 1)
        self.assertGreaterEqual(result["penalty"], target_lambda - 1e-9)
        self.assertLessEqual(result["penalty"] - target_lambda, STEP)
        self.assertEqual(sum(row["stage"] == "bisection" for row in result["trace"]), 12)
        check = rules.validity(1.0, 49.8, 50.1, result["penalty"], PLAN["validity"])
        self.assertTrue(check["checks"]["lambda_count"])

    def test_sigma_known_answer_matches_closed_form_kernel(self):
        # Background p(B) = 0.3, one blip p(B) = 0.9: smoothed centre 0.3 + 0.6 * w0(sigma).
        # The blip disappears once w0(sigma) <= 1/3 (argmax ties go to A, index 0).
        frames = 301
        rows = np.tile([0.7, 0.3], (frames, 1))
        rows[150] = [0.1, 0.9]
        train = [(log_rows(rows), np.zeros(frames, dtype=np.int64)), real_change(150)]
        low, high = 1.0, 2.0
        self.assertGreater(center_weight(low), 1 / 3)
        self.assertLessEqual(center_weight(high), 1 / 3)
        for _ in range(60):
            middle = (low + high) / 2
            if center_weight(middle) <= 1 / 3:
                high = middle
            else:
                low = middle
        expected = high
        result = rules.calibrate(train, "smooth", SELECTION["sigma_grid_frames"], SELECTION)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["changes"], 1)
        self.assertGreaterEqual(result["penalty"], expected - 1e-9)
        self.assertLessEqual(result["penalty"] - expected, STEP)

    def test_reference_changes_counts_cached_frame_labels(self):
        train = [(None, np.array([0, 0, 1, 1, -100, -100, 2])), (None, np.array([5]))]
        self.assertEqual(rules.reference_changes(train), 3)

    def test_unmatched_calibration_is_reported_not_extended(self):
        # Reference has 3 changes but every decoder setting gives 1: no sigma can match.
        log_probs, _ = real_change()
        y = np.r_[np.zeros(25), np.ones(25), np.zeros(25), np.ones(25)].astype(np.int64)
        result = rules.calibrate([(log_probs, y)], "smooth", [0, 1, 2], SELECTION)
        self.assertNotEqual(result["status"], "matched")
        self.assertIsNone(result["penalty"])


def delta(**values):
    base = dict(
        g1_tetrads=0.0,
        g2_boundary_f1=5.0,
        g2_boundary_f1_ci_lower=1.0,
        g2_seg=0.0,
        g3_boundary_f1=0.0,
        g3_tetrads=0.0,
    )
    base.update(values)
    return base


class Outcomes(unittest.TestCase):
    gate = PLAN["gate"]

    def verdict(self, valid=True, **values):
        return rules.outcome(valid, delta(**values), self.gate)

    def test_all_six_outcomes(self):
        self.assertEqual(self.verdict(valid=False)["verdict"], "INVALID")
        self.assertEqual(self.verdict(g1_tetrads=-0.51)["verdict"], "FAIL-REC")
        self.assertEqual(self.verdict(g2_boundary_f1=2.99)["verdict"], "FAIL-SEG")
        self.assertEqual(self.verdict(g2_boundary_f1_ci_lower=0.0)["verdict"], "FAIL-SEG")
        self.assertEqual(self.verdict(g2_seg=-1.01)["verdict"], "FAIL-SEG")
        self.assertEqual(self.verdict(g3_boundary_f1=1.0)["verdict"], "KEEP-HMM")
        self.assertEqual(self.verdict(g3_boundary_f1=0.99)["verdict"], "KEEP-SMOOTH")
        self.assertEqual(self.verdict(g3_boundary_f1=-0.99)["verdict"], "KEEP-SMOOTH")
        self.assertEqual(self.verdict(g3_boundary_f1=-1.0)["verdict"], "SMOOTH-BETTER")
        self.assertEqual(
            self.verdict(g3_boundary_f1=2.0, g3_tetrads=-0.51)["verdict"], "SMOOTH-BETTER"
        )

    def test_margins_are_inclusive_as_written(self):
        passed = self.verdict(g1_tetrads=-0.5, g2_boundary_f1=3.0, g2_seg=-1.0)
        self.assertTrue(passed["G1"])
        self.assertTrue(passed["G2"])
        self.assertEqual(passed["verdict"], "KEEP-SMOOTH")

    def test_fail_rec_takes_precedence_over_segmentation(self):
        result = self.verdict(g1_tetrads=-1.0, g2_boundary_f1=0.0)
        self.assertEqual(result["matching"], ["FAIL-REC"])

    def test_exact_tetrads_boundary_overlap_is_recorded(self):
        result = self.verdict(g3_boundary_f1=1.5, g3_tetrads=-0.5)
        self.assertEqual(result["verdict"], "KEEP-HMM")
        self.assertEqual(result["matching"], ["KEEP-HMM", "SMOOTH-BETTER"])

    def test_validity_thresholds(self):
        spec = PLAN["validity"]
        good = rules.validity(0.999, 49.85, 50.19, 3.034423828125 + STEP, spec)
        self.assertTrue(good["passed"])
        for args in (
            (0.9989, 49.8, 50.14, 3.0344),
            (1.0, 49.86, 50.14, 3.0344),
            (1.0, 49.8, 50.20, 3.0344),
            (1.0, 49.8, 50.14, 3.0344 + 2 * STEP),
            (1.0, 49.8, 50.14, None),
        ):
            self.assertFalse(rules.validity(*args, spec)["passed"], args)

    def test_deltas_use_h1_minus_comparator(self):
        views = dict(
            A0=dict(tetrads=50.0, boundary_f1=40.0, seg=70.0),
            S1=dict(tetrads=50.5, boundary_f1=50.0, seg=75.0),
            H1=dict(tetrads=50.2, boundary_f1=52.0, seg=78.0),
        )
        result = rules.deltas(views, [1.5, 20.0])
        self.assertAlmostEqual(result["g1_tetrads"], 0.2)
        self.assertAlmostEqual(result["g2_boundary_f1"], 12.0)
        self.assertEqual(result["g2_boundary_f1_ci_lower"], 1.5)
        self.assertAlmostEqual(result["g2_seg"], 8.0)
        self.assertAlmostEqual(result["g3_boundary_f1"], 2.0)
        self.assertAlmostEqual(result["g3_tetrads"], -0.3)


class TestGuard(unittest.TestCase):
    def plan(self, folder):
        plan = json.loads(json.dumps(PLAN))
        plan["test_guard"]["ledger"] = str(Path(folder) / "ledger.json")
        plan["data"]["billboard"]["test_cache"] = str(Path(folder) / "test-cache")
        return plan

    def test_preflight_refuses_any_trace_of_an_earlier_opening(self):
        with tempfile.TemporaryDirectory() as folder:
            plan, output = self.plan(folder), Path(folder) / "out"
            guard.preflight(plan, output)
            output.mkdir()
            with self.assertRaises(FileExistsError):
                guard.preflight(plan, output)
            output.rmdir()
            (Path(folder) / "test-cache").mkdir()
            with self.assertRaises(guard.TestAlreadyOpened):
                guard.preflight(plan, output)
            (Path(folder) / "test-cache").rmdir()
            guard.open_test(plan, dict(protocol="x"))
            with self.assertRaises(guard.TestAlreadyOpened):
                guard.preflight(plan, output)

    def test_ledger_is_created_exactly_once(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
            ledger = guard.open_test(plan, dict(first=True))
            with self.assertRaises(guard.TestAlreadyOpened):
                guard.open_test(plan, dict(first=False))
            self.assertEqual(json.loads(ledger.read_text("utf-8")), dict(first=True))

    def test_only_a_valid_full_run_within_budget_opens_the_test(self):
        def status(**changes):
            values = dict(
                smoke=False,
                validity_only=False,
                unmatched=False,
                valid=True,
                elapsed_seconds=0.0,
                cap_hours=4,
            )
            values.update(changes)
            return guard.before_test(**values)

        self.assertEqual(status(), "open_test")
        self.assertEqual(status(smoke=True), "smoke")
        self.assertEqual(status(smoke=True, valid=False), "smoke")
        self.assertEqual(status(validity_only=True), "validity_only_passed")
        self.assertEqual(status(valid=False), "INVALID")
        self.assertEqual(status(validity_only=True, valid=False), "INVALID")
        self.assertEqual(status(unmatched=True), "STOP_calibration_unmatched")
        self.assertEqual(status(elapsed_seconds=4 * 3600 + 1), "STOP_budget_exceeded")

    def test_parameter_hash_detects_any_change(self):
        frozen = dict(parameters=dict(billboard={"lambda": 3.0, "sigma": 1.5}))
        before = guard.parameters_sha256(frozen)
        frozen["parameters"]["billboard"]["sigma"] = 1.5000001
        self.assertNotEqual(before, guard.parameters_sha256(frozen))


def add(archive, name, text):
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def chroma_csv(frames, seed):
    rng = np.random.default_rng(seed)
    hop = 2048 / 44100
    lines = []
    for i in range(frames):
        values = ",".join(f"{v:.6f}" for v in rng.random(24))
        lines.append(f'"x",{i * hop!r},{values}')
    return "\n".join(lines) + "\n"


class HoldoutCache(unittest.TestCase):
    """Synthetic archives: test ids are built, other ids' labels are never extracted."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.previous = os.getcwd()
        root = Path(self.folder.name)
        (root / "data/raw").mkdir(parents=True)
        self.labels = {
            "0001": "0.0 1.0 N\n1.0 3.0 C:maj\n3.0 4.2 G:7\n",
            "0002": "0.0 2.5 A:min\n2.5 3.0 N\n",
            "0003": "0.0 1.5 D:maj\n",
        }
        with tarfile.open(root / "data/raw/full.tar.xz", "w:xz") as archive:
            for rid, text in self.labels.items():
                add(archive, f"McGill-Billboard/{rid}/full.lab", text)
        with tarfile.open(root / "data/raw/billboard-2.0-chordino.tar.xz", "w:xz") as archive:
            for i, rid in enumerate(self.labels):
                add(archive, f"McGill-Billboard/{rid}/bothchroma.csv", chroma_csv(120, i))
        os.chdir(root)

    def tearDown(self):
        os.chdir(self.previous)
        self.folder.cleanup()

    def test_builds_roster_with_the_pinned_recipe_and_logs_only_roster_labels(self):
        from acr.data import chroma
        from acr.data.billboard import holdout

        extracted = []
        original = tarfile.TarFile.extractfile

        def record(archive, member):
            extracted.append(member.name if hasattr(member, "name") else member)
            return original(archive, member)

        with mock.patch.object(tarfile.TarFile, "extractfile", record):
            meta = holdout.build(["0001", "0003"], "cache", "unit test", log=lambda *a: None)
        labels_read = [name for name in extracted if name.endswith("full.lab")]
        self.assertEqual(
            sorted(labels_read),
            ["McGill-Billboard/0001/full.lab", "McGill-Billboard/0003/full.lab"],
        )
        self.assertEqual(
            json.loads(Path("cache/members-read.json").read_text("utf-8")),
            [
                dict(recording="0001", label_member="McGill-Billboard/0001/full.lab"),
                dict(recording="0003", label_member="McGill-Billboard/0003/full.lab"),
            ],
        )
        self.assertEqual(meta["roster"], ["0001", "0003"])
        expected = {
            rid: (reference, source)
            for rid, reference, source, _ in chroma.records("billboard", {"0001": 0, "0003": 0})
        }
        references = json.loads(Path("cache/references.json").read_text("utf-8"))
        for rid, (reference, (times, x)) in expected.items():
            with np.load(Path("cache") / (rid + ".npz")) as arrays:
                np.testing.assert_array_equal(arrays["times"], times)
                np.testing.assert_array_equal(arrays["x"], x)
                np.testing.assert_array_equal(
                    arrays["y"], chroma.frame_labels(times, reference["events"])
                )
                # Trimmed at the annotation end: 4.2 s for 0001, 1.5 s for 0003.
                self.assertLess(arrays["times"][-1], reference["duration"])
            self.assertEqual(references[rid], json.loads(json.dumps(reference)))
        self.assertEqual(references["0001"]["duration"], 4.2)

    def test_refuses_to_overwrite_and_detects_tampering(self):
        from acr.data.billboard import holdout

        holdout.build(["0002"], "cache", "unit test", log=lambda *a: None)
        with self.assertRaises(FileExistsError):
            holdout.build(["0002"], "cache", "unit test", log=lambda *a: None)
        Path("cache/extra.txt").write_text("x")
        with self.assertRaises(ValueError):
            holdout.load("cache")

    def test_missing_members_reads_names_only(self):
        from acr.data.billboard import holdout

        with mock.patch.object(tarfile.TarFile, "extractfile", side_effect=AssertionError):
            missing = holdout.missing_members(["0001", "0004"])
        self.assertEqual(missing, dict(labels=["0004"], features=["0004"]))

    def test_representatives_of_the_real_manifest(self):
        from acr.data.billboard import holdout

        os.chdir(self.previous)
        test = holdout.representatives("splits/billboard-v1.csv", "test")
        self.assertEqual(len(test), 111)
        self.assertEqual(len(holdout.representatives("splits/billboard-v1.csv", "validation")), 110)


def reference(events, duration):
    return dict(
        duration=duration,
        events=[dict(time=a, duration=b - a, value=v) for a, b, v in events],
    )


class Scoring(unittest.TestCase):
    references = {
        "train": reference([(0.0, 2.0, "C:maj"), (2.0, 4.0, "G:7")], 4.0),
        "s1": reference([(0.0, 2.0, "C:maj7"), (2.0, 4.0, "G:7")], 4.0),
        "s2": reference([(0.0, 1.0, "A:min"), (1.0, 3.0, "E:7")], 3.5),
    }

    def scorer(self):
        _, counts = support(self.references, ["train"], ["s1", "s2"], 0.01)
        return Scorer(self.references, counts, [0.1, 0.2, 0.5])

    def test_sevenths_and_tetrads_known_answer(self):
        rows, pooled = evaluate(
            self.scorer(),
            {
                "s1": (np.array([[0.0, 2.0], [2.0, 4.0]]), ["C:maj7", "G:maj"]),
                "s2": (np.array([[0.0, 1.1], [1.1, 3.5]]), ["A:min", "E:7"]),
            },
        )
        # s1: 2 of 4 s correct; s2: 1.0 + 1.9 of 3.0 eligible s (X tail 3.0-3.5 excluded).
        self.assertAlmostEqual(rows[0]["tetrads_correct"], 2.0)
        self.assertAlmostEqual(rows[1]["tetrads_correct"], 2.9)
        self.assertAlmostEqual(rows[1]["tetrads_eligible"], 3.0)
        self.assertAlmostEqual(pooled["tetrads"], 100 * 4.9 / 7.0)
        self.assertAlmostEqual(pooled["sevenths"], 100 * 4.9 / 7.0)
        self.assertEqual(rows[0]["reference_internal_boundaries"], 1)
        self.assertEqual(rows[1]["reference_internal_boundaries"], 2)
        self.assertEqual(rows[1]["internal_boundaries"], 1)
        self.assertEqual(rows[1]["boundary_0.2_matched"], 1)
        self.assertEqual(pooled["boundary_0.2"]["songs_with_mir_eval_count_mismatch"], 0)

    def test_boundary_counts_equal_mir_eval_match_events(self):
        from acr.evaluation.metrics import match_boundaries

        rng = np.random.default_rng(3)
        for _ in range(300):
            ref = np.sort(rng.uniform(0, 20, rng.integers(1, 15)))
            est = np.sort(rng.uniform(0, 20, rng.integers(1, 15)))
            for tolerance in (0.1, 0.2, 0.5, 2.0):
                self.assertEqual(
                    match_boundaries(ref, est, tolerance)["matched"],
                    len(mir_eval.util.match_events(ref, est, tolerance)),
                )


class Bootstrap(unittest.TestCase):
    def rows(self, seed, count=9):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(count):
            reference_b = int(rng.integers(5, 20))
            predicted_b = int(rng.integers(5, 30))
            rows.append(
                dict(
                    recording=f"{i:04d}",
                    duration=100.0,
                    tetrads_correct=float(rng.uniform(20, 80)),
                    tetrads_eligible=95.0,
                    **{
                        "boundary_0.2_matched": int(rng.integers(0, min(reference_b, predicted_b))),
                        "boundary_0.2_reference": reference_b,
                        "boundary_0.2_predicted": predicted_b,
                    },
                    over_weighted=float(rng.uniform(50, 100)),
                    under_weighted=float(rng.uniform(50, 100)),
                )
            )
        return rows

    def test_singleton_units_reproduce_the_step0_recording_bootstrap(self):
        per_song = {"A0": self.rows(1), "H1": self.rows(2), "S1": self.rows(3)}
        spec = dict(resamples=500, seed=20261119, interval=[2.5, 97.5])
        units = {row["recording"]: row["recording"] for row in per_song["A0"]}
        ours = cluster_bootstrap(per_song, units, [("H1", "A0")], spec, 0.2)
        theirs = step0_bootstrap(per_song, [("H1", "A0")], dict(bootstrap=spec), 0.2)
        for key in ("tetrads", "boundary_f1", "over", "under", "seg"):
            np.testing.assert_allclose(ours["paired"]["H1-A0"][key], theirs["H1-A0"][key])

    def test_identical_arms_have_zero_width_paired_interval(self):
        rows = self.rows(4)
        per_song = {"A0": rows, "H1": rows}
        units = {row["recording"]: str(int(row["recording"]) // 3) for row in rows}
        result = cluster_bootstrap(
            per_song, units, [("H1", "A0")], dict(resamples=200, seed=1, interval=[2.5, 97.5]), 0.2
        )
        self.assertEqual(result["units"], 3)
        self.assertEqual(result["paired"]["H1-A0"]["tetrads"], [0.0, 0.0])

    def test_unit_totals_sum_members(self):
        names, totals = unit_totals([[1, 2], [3, 4], [5, 6]], ["b", "a", "b"])
        self.assertEqual(names, ["a", "b"])
        np.testing.assert_array_equal(totals, [[3, 4], [6, 8]])

    def test_units_follow_the_manifests(self):
        guitar = rules.units("guitarset", ["05_BN1-129-Eb_comp", "05_BN1-129-Eb_solo"])
        self.assertEqual(set(guitar.values()), {"05_BN1-129-Eb"})
        swd = rules.units(
            "swd",
            ["Schubert_D911-01_HU33", "Schubert_D911-01_SC06"],
            ROOT / "splits/swd-composition-v1.csv",
        )
        self.assertEqual(set(swd.values()), {"D911-01"})
        with self.assertRaises(ValueError):
            rules.units("guitarset", ["05_BN1-129-Eb_duet"])


class Timelines(unittest.TestCase):
    def test_first_and_median_with_ties_to_the_lower_id(self):
        deltas = {"0300": 1.0, "0100": 0.5, "0200": 0.5, "0400": -2.0, "0500": None}
        result = rules.timeline_songs(sorted(deltas), deltas)
        self.assertEqual(result["first"], "0100")
        # Ranked: (-2.0, 0400), (0.5, 0100), (0.5, 0200), (1.0, 0300): lower middle -> 0100.
        self.assertEqual(result["median"], "0100")
        self.assertEqual(result["excluded_without_eligible_seconds"], ["0500"])

    def test_odd_count_median(self):
        deltas = {"0001": 3.0, "0002": -1.0, "0003": 0.0}
        self.assertEqual(rules.timeline_songs(sorted(deltas), deltas)["median"], "0003")


class Config(unittest.TestCase):
    def test_locked_choices(self):
        self.assertEqual(PLAN["locked"]["by"], "PhatLavar")
        self.assertEqual(PLAN["locked"]["date"], "2026-12-11")
        self.assertEqual(sorted(PLAN["locked"]["decisions"]), [f"D{i}" for i in range(1, 9)])
        self.assertEqual(PLAN["validity"]["lambda_max_abs_difference"], STEP)
        self.assertEqual(PLAN["selection"]["lambda_grid"], PLAN["selection"]["sigma_grid_frames"])
        self.assertNotIn("H3", PLAN["arms"])
        step0 = json.loads(
            (ROOT / "reports/baselines/step0-f-hmm-control/analysis/summary.json").read_text()
        )
        self.assertEqual(PLAN["validity"]["a0_tetrads_step0"], step0["systems"]["A0"]["tetrads"])
        self.assertEqual(PLAN["validity"]["h1_tetrads_step0"], step0["systems"]["H1"]["tetrads"])
        self.assertEqual(
            PLAN["validity"]["lambda_step0"], step0["calibration"]["lambda_count"]["penalty"]
        )


if __name__ == "__main__":
    unittest.main()
