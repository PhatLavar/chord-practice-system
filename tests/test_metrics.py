"""Known answers for the single timeline scorer acr.evaluation.metrics."""

import unittest

import numpy as np

from acr.evaluation import metrics


class TimelineTests(unittest.TestCase):
    def test_timeline_fills_gaps_and_clips(self):
        events = [dict(time=1.0, duration=1.0), dict(time=2.0, duration=1.0)]
        intervals, labels = metrics.timeline(events, 3.5, ["C:maj", "G:maj"], "X")
        self.assertEqual(intervals, [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 3.5]])
        self.assertEqual(labels, ["X", "C:maj", "G:maj", "X"])
        clipped, _ = metrics.timeline([dict(time=0.0, duration=3.5 + 1e-6)], 3.5, ["N"], "X")
        self.assertEqual(clipped, [[0.0, 3.5]])
        with self.assertRaises(ValueError):
            metrics.timeline([dict(time=0.0, duration=5.0)], 3.0, ["C:maj"], "X")

    def test_continuous_merges_and_pins_the_domain(self):
        intervals, labels = metrics.continuous(
            [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], ["N", "N", "C:maj"], 3.0
        )
        np.testing.assert_array_equal(intervals, [[0.0, 2.0], [2.0, 3.0]])
        self.assertEqual(labels, ["N", "C:maj"])
        with self.assertRaises(ValueError):
            metrics.continuous([[0.0, 1.0]], ["N"], 2.0)
        with self.assertRaises(ValueError):
            metrics.validate([[0.0, 1.0], [1.5, 2.0]], ["N", "N"])

    def test_reference_timeline_and_read_lab(self):
        reference = dict(duration=3.0, events=[dict(time=0.5, duration=1.0, value="A:min")])
        intervals, labels = metrics.reference_timeline(reference)
        np.testing.assert_array_equal(intervals, [[0.0, 0.5], [0.5, 1.5], [1.5, 3.0]])
        self.assertEqual(labels, ["X", "A:min", "X"])
        lab_intervals, lab_labels = metrics.read_lab(b"0 1 C:maj\n\n1 2.5 N\n")
        np.testing.assert_array_equal(lab_intervals, [[0.0, 1.0], [1.0, 2.5]])
        self.assertEqual(lab_labels, ["C:maj", "N"])

    def test_frame_timeline_and_agreement(self):
        intervals, labels = metrics.frame_timeline([0.0, 1.0, 2.0], 2.5, ["N", "C", "C"], 3.0)
        np.testing.assert_array_equal(intervals, [[0, 1], [1, 2], [2, 2.5], [2.5, 3]])
        self.assertEqual(labels, ["N", "C", "C", "X"])
        self.assertEqual(metrics.frame_agreement([1, 2, 3], [1, 0, 3], [0, 1, 2], 2.5), (1.5, 2.5))


class ScoreTests(unittest.TestCase):
    def test_score_pools_seconds_and_excludes_x(self):
        reference = [[0.0, 2.0], [2.0, 3.0], [3.0, 4.0]]
        estimate = [[0.0, 1.0], [1.0, 4.0]]
        result = metrics.score(reference, ["C:maj", "G:7", "X"], estimate, ["C:maj", "G:maj"])
        tetrads = result["metrics"]["tetrads"]
        self.assertAlmostEqual(tetrads["eligible_seconds"], 3.0)
        self.assertAlmostEqual(tetrads["correct_seconds"], 1.0)
        self.assertAlmostEqual(tetrads["excluded_seconds"], 1.0)
        self.assertAlmostEqual(result["metrics"]["root"]["correct_seconds"], 2.0)
        self.assertAlmostEqual(result["metrics"]["majmin"]["correct_seconds"], 2.0)

    def test_quality_tetrads(self):
        totals = metrics.add_quality_tetrads(
            {},
            lambda symbol: symbol.split(":")[-1],
            np.array([[0.0, 2.0], [2.0, 3.0]]),
            ["C:maj", "G:7"],
            np.array([[0.0, 3.0]]),
            ["C:maj"],
        )
        self.assertEqual(
            totals,
            {
                "maj": dict(reference_seconds=2.0, eligible_seconds=2.0, correct_seconds=2.0),
                "7": dict(reference_seconds=1.0, eligible_seconds=1.0, correct_seconds=0.0),
            },
        )


class BoundaryTests(unittest.TestCase):
    def test_greedy_matching_known_answers(self):
        counts = metrics.match_boundaries([1.0, 1.1], [1.05], 0.1)
        self.assertEqual((counts["matched"], counts["missed"], counts["extra"]), (1, 1, 0))
        self.assertAlmostEqual(counts["absolute_error_seconds"], 0.05)
        self.assertEqual(metrics.match_boundaries([], [], 0.1)["matched"], 0)
        rates = metrics.boundary_rates(metrics.match_boundaries([1.0], [0.95, 1.05], 0.1))
        self.assertEqual((rates["precision"], rates["recall"]), (0.5, 1.0))
        self.assertAlmostEqual(rates["f1"], 2 / 3)
        empty = metrics.boundary_rates(metrics.match_boundaries([], [], 0.1))
        self.assertIsNone(empty["f1"])
        self.assertIsNone(metrics.boundary_f1(dict(reference=0, predicted=0, matched=0)))
        self.assertEqual(metrics.boundary_f1(dict(reference=2, predicted=2, matched=1)), 0.5)

    def test_matchers_agree_on_counts(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            reference = np.sort(rng.uniform(0, 20, rng.integers(0, 15)))
            prediction = np.sort(rng.uniform(0, 20, rng.integers(0, 15)))
            for tolerance in (0.1, 0.5, 2.0):
                self.assertEqual(
                    metrics.match_boundaries(reference, prediction, tolerance)["matched"],
                    metrics.mir_eval_matches(reference, prediction, tolerance),
                )

    def test_segmentation_is_duration_weighted(self):
        reference = np.array([[0.0, 2.0], [2.0, 4.0]])
        seconds = metrics.segmentation_seconds(reference, reference, 4.0)
        self.assertEqual(list(seconds), ["over", "under"])
        self.assertAlmostEqual(seconds["over"], 4.0)
        self.assertAlmostEqual(seconds["under"], 4.0)
        merged = metrics.segmentation_seconds(reference, np.array([[0.0, 4.0]]), 4.0)
        self.assertAlmostEqual(merged["over"], 4.0)
        self.assertAlmostEqual(merged["under"], 2.0)
        self.assertEqual(metrics.seg(80.0, 70.0), 70.0)


if __name__ == "__main__":
    unittest.main()
