"""Known-answer checks for the Step 0 F + HMM control; synthetic arrays only, no artifacts."""

from itertools import product
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_f_hmm_control import SongScorer, analyze, bootstrap, gate, merged
from acr.decoding import hmm
from acr.evaluation.metrics import frame_agreement, frame_timeline

PLAN = json.loads((ROOT / "configs/baselines/step0-f-hmm-control.json").read_text("utf-8"))
MARGINS = PLAN["gate"]
C_MAJ, D_MAJ, N = 1, 29, 169


def brute_force(log_probs, penalty):
    frames, states = log_probs.shape
    return max(
        hmm.path_score(log_probs, path, penalty) for path in product(range(states), repeat=frames)
    )


def posteriors(path, states=170, confidence=0.9):
    """Log posteriors peaked on `path` with a uniform remainder."""
    rest = (1 - confidence) / (states - 1)
    result = np.full((len(path), states), math.log(rest))
    result[np.arange(len(path)), path] = math.log(confidence)
    return result


class Viterbi(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            log_probs = np.log(rng.dirichlet(np.ones(3), size=5))
            penalties = [0.0, 0.3, 1.0, 5.0]
            paths = hmm.viterbi_penalty(log_probs, penalties)
            for penalty, path in zip(penalties, paths):
                self.assertAlmostEqual(
                    hmm.path_score(log_probs, path, penalty), brute_force(log_probs, penalty)
                )

    def test_zero_penalty_is_argmax(self):
        log_probs = np.log(np.random.default_rng(1).dirichlet(np.ones(6), size=40))
        np.testing.assert_array_equal(hmm.viterbi_penalty(log_probs, [0])[0], log_probs.argmax(1))

    def test_blip_removed_only_above_its_cost(self):
        # One-frame blip of state 1 inside state 0: switching twice costs 2*lambda.
        log_probs = np.log(np.array([[0.9, 0.1], [0.9, 0.1], [0.2, 0.8], [0.9, 0.1]]))
        gain = math.log(0.8) - math.log(0.2)
        low, high = hmm.viterbi_penalty(log_probs, [gain / 2 - 0.01, gain / 2 + 0.01])
        np.testing.assert_array_equal(low, [0, 0, 1, 0])
        np.testing.assert_array_equal(high, [0, 0, 0, 0])

    def test_huge_penalty_is_constant_best_state(self):
        log_probs = np.log(np.random.default_rng(2).dirichlet(np.ones(4), size=30))
        path = hmm.viterbi_penalty(log_probs, [1e6])[0]
        self.assertEqual(hmm.count_changes(path), 0)
        self.assertEqual(path[0], log_probs.sum(0).argmax())

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            hmm.viterbi_penalty(np.zeros((0, 3)), [1])
        with self.assertRaises(ValueError):
            hmm.viterbi_penalty(np.zeros((3, 3)), [-1])


class Counting(unittest.TestCase):
    def test_changes_and_rate(self):
        self.assertEqual(hmm.count_changes([1, 1, 2, 2, -100, 1]), 3)
        self.assertEqual(hmm.count_changes([4]), 0)
        self.assertAlmostEqual(hmm.self_transition_rate([[1, 1, 2], [3, 3, 3, 3]]), 4 / 5)

    def test_stat_penalty(self):
        self.assertAlmostEqual(hmm.stat_penalty(0.9, 170), math.log(0.9 * 169 / 0.1))
        self.assertAlmostEqual(hmm.stat_penalty(1 / 170, 170), 0.0)
        with self.assertRaises(ValueError):
            hmm.stat_penalty(1.0)


class Calibration(unittest.TestCase):
    def count(self, values):
        return [round(1000 / (1 + v)) for v in values]

    def test_smallest_penalty_in_band(self):
        result = hmm.calibrate(self.count, 200, PLAN["selection"]["lambda_grid"], 12, 0.01)
        self.assertEqual(result["status"], "matched")
        self.assertTrue(hmm.within(result["changes"], 200, 0.01))
        # Bracket [3, 4] bisected 12 times: the answer is within 1/4096 of the true edge.
        edge = 1000 / 202.5 - 1
        self.assertGreaterEqual(result["penalty"], edge)
        self.assertLess(result["penalty"] - edge, 1 / 4096 + 1e-12)
        self.assertEqual(sum(r["stage"] == "bisection" for r in result["trace"]), 12)

    def test_grid_start_and_unreached(self):
        self.assertEqual(hmm.calibrate(self.count, 1000, [0, 1], 12, 0.01)["penalty"], 0.0)
        self.assertEqual(hmm.calibrate(self.count, 10, [0, 1, 2], 12, 0.01)["status"], "unreached")

    def test_band_skipped_is_reported(self):
        step = lambda values: [500 if v < 1 else 100 for v in values]
        result = hmm.calibrate(step, 200, [0, 2], 12, 0.01)
        self.assertEqual(result["status"], "skipped_band")
        self.assertIsNone(result["penalty"])


class Timeline(unittest.TestCase):
    def test_x_tail_and_agreement(self):
        intervals, labels = frame_timeline([0.0, 1.0, 2.0], 2.5, ["N", "C:maj", "C:maj"], 3.0)
        np.testing.assert_allclose(intervals, [[0, 1], [1, 2], [2, 2.5], [2.5, 3]])
        self.assertEqual(labels[-1], "X")
        self.assertEqual(
            frame_agreement([1, 2, 3], [1, 0, 3], [0.0, 1.0, 2.0], 2.5), (1.5, 2.5)
        )
        with self.assertRaises(ValueError):
            frame_timeline([0.0, 1.0], 3.5, ["N", "N"], 3.0)


class Gate(unittest.TestCase):
    a0 = dict(tetrads=50.0, boundary_f1=40.0, over=76.0, under=85.0)

    def test_refuted(self):
        h1 = dict(tetrads=49.5, boundary_f1=40.0, over=80.0, under=84.0)
        e = dict(tetrads=25.0, boundary_f1=41.0, over=82.0, under=60.0)
        result = gate(h1, self.a0, e, MARGINS)
        self.assertEqual(result["verdict"], "REFUTED")
        self.assertAlmostEqual(result["delta_seg"], 80.0 - 60.0)

    def test_coherence_advantage_blocks_refutation(self):
        h1 = dict(tetrads=50.0, boundary_f1=45.0, over=80.0, under=84.0)
        e = dict(tetrads=25.0, boundary_f1=5.0, over=82.5, under=82.0)
        result = gate(h1, self.a0, e, MARGINS)
        self.assertTrue(result["coherence_advantage"])
        self.assertEqual(result["verdict"], "NOT_REFUTED")

    def test_boundary_f1_loss_and_invalid(self):
        h1 = dict(tetrads=50.0, boundary_f1=38.9, over=80.0, under=84.0)
        e = dict(tetrads=25.0, boundary_f1=40.0, over=70.0, under=60.0)
        self.assertEqual(gate(h1, self.a0, e, MARGINS)["verdict"], "NOT_REFUTED")
        h1["tetrads"] = 49.49
        self.assertEqual(gate(h1, self.a0, e, MARGINS)["verdict"], "INVALID")

    def test_locked_values(self):
        self.assertEqual(
            {k: MARGINS[k] for k in ("tetrads", "boundary_f1", "seg")},
            dict(tetrads=-0.5, boundary_f1=-1.0, seg=-1.0),
        )
        self.assertEqual((MARGINS["coherence_over"], MARGINS["coherence_under"]), (2.0, 2.0))
        self.assertEqual(MARGINS["replay_min_frame_agreement"], 0.999)
        self.assertEqual(
            PLAN["selection"]["lambda_grid"], [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
        )
        self.assertEqual(PLAN["selection"]["bisection_steps"], 12)
        self.assertEqual(
            (PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]), (10000, 20261119)
        )


def reference(labels, hop=0.1):
    """Reference events from per-frame labels, merging holds."""
    events, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            events.append(dict(time=start * hop, duration=(i - start) * hop, value=labels[start]))
            start = i
    return dict(duration=len(labels) * hop, events=events)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        truth = [C_MAJ] * 20 + [D_MAJ] * 20 + [N] * 10
        names = {C_MAJ: "C:maj", D_MAJ: "D:maj", N: "N"}

        def noisy(path):
            observed = np.array(path)
            flips = rng.random(len(path)) < 0.15
            observed[flips] = rng.choice([C_MAJ, D_MAJ, N], size=flips.sum())
            return posteriors(observed)

        self.train = [(noisy(truth), np.array(truth)) for _ in range(4)]
        self.references = {
            rid: reference([names[t] for t in truth]) for rid in ("t1", "t2", "d1", "d2", "d3")
        }
        self.roles = dict(t1="train", t2="train", d1="validation", d2="validation", d3="validation")
        self.dev = {}
        for rid in ("d1", "d2", "d3"):
            self.dev[rid] = dict(
                log_probs=noisy(truth), times=np.arange(50) * 0.1, coverage=4.95, duration=5.0
            )
        e_steady = (
            np.array([[0, 2.0], [2.0, 4.0], [4.0, 5.0]]),
            ["C:maj", "D:maj", "N"],
        )
        e_coarse = (np.array([[0, 4.0], [4.0, 5.0]]), ["C:maj", "N"])
        self.comparators = dict(
            E13={rid: e_coarse for rid in self.dev}, B21B={rid: e_steady for rid in self.dev}
        )
        self.scorer = SongScorer(self.references, self.roles, PLAN)

    def run_analysis(self, recorded_ids):
        # Recorded Tetrads equal to the A0 rescore makes the replay Tetrads check exact.
        rows = [
            self.scorer(rid, *merged(song, song["log_probs"].argmax(1)))[0]
            for rid, song in sorted(self.dev.items())
        ]
        tetrads = (
            100 * sum(r["tetrads_correct"] for r in rows) / sum(r["tetrads_eligible"] for r in rows)
        )
        plan = dict(PLAN, bootstrap=dict(PLAN["bootstrap"], resamples=200))
        return analyze(
            plan,
            self.train,
            self.dev,
            self.comparators,
            self.scorer,
            dict(ids=recorded_ids, tetrads=tetrads),
            log=lambda *a: None,
        )

    def test_complete_run(self):
        ids = {rid: d["log_probs"].argmax(1) for rid, d in self.dev.items()}
        summary, per_song = self.run_analysis(ids)
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["replay"]["passed"])
        self.assertEqual(summary["replay"]["frame_agreement"], 1.0)
        calibration = summary["calibration"]
        self.assertEqual(calibration["train_reference_changes"], 4 * 2)
        self.assertEqual(calibration["lambda_count"]["status"], "matched")
        self.assertAlmostEqual(calibration["train_self_transition_rate"], 1 - 8 / (4 * 49))
        # Smoothing the noisy dev posteriors cannot lose to argmax here.
        self.assertGreaterEqual(
            summary["systems"]["H1"]["tetrads"], summary["systems"]["A0"]["tetrads"]
        )
        self.assertLess(
            summary["systems"]["H1"]["changes_per_song"],
            summary["systems"]["A0"]["changes_per_song"],
        )
        # D2 targets are the comparators' own predicted dev boundaries (no labels).
        self.assertEqual(summary["d2_calibration"]["E13"]["target"], 3)
        self.assertEqual(summary["d2_calibration"]["B21B"]["target"], 6)
        for name in ("E13", "B21B"):
            status = summary["d2_calibration"][name]["status"]
            self.assertIn(status, ("matched", "unreached", "skipped_band"))
            self.assertEqual("D2-" + name in summary["systems"], status == "matched")
        self.assertIn("H1", summary["gates"]["B21B"])
        self.assertIn("H1-B21B", summary["bootstrap"])
        self.assertEqual(len(per_song["H1"]), 3)
        self.assertNotIn("D1@0", summary["bootstrap"])

    def test_replay_failure_stops(self):
        ids = {rid: np.full(50, 7) for rid in self.dev}
        summary, _ = self.run_analysis(ids)
        self.assertEqual(summary["status"], "STOP_replay_invalid")
        self.assertNotIn("H1", summary["systems"])


class Bootstrap(unittest.TestCase):
    def test_identical_systems_have_zero_interval(self):
        row = dict(
            recording="a",
            tetrads_correct=1.0,
            tetrads_eligible=2.0,
            **{"boundary_0.2_matched": 1, "boundary_0.2_reference": 2, "boundary_0.2_predicted": 2},
            over_weighted=1.0,
            under_weighted=1.0,
            duration=2.0,
        )
        rows = [dict(row, recording=r) for r in "abc"]
        plan = dict(PLAN, bootstrap=dict(PLAN["bootstrap"], resamples=50))
        result = bootstrap(dict(X=rows, Y=rows), [("X", "Y")], plan, 0.2)
        self.assertEqual(result["X-Y"]["tetrads"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
