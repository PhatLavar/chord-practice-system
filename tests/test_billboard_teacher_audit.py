"""Known-answer checks for per-quality denominators and boundary timing; no artifacts."""

from collections import defaultdict
import unittest

import numpy as np

from acr.evaluation.agreement import decisions, scoring_slices
from acr.evaluation.quality import quality_rows
from acr.evaluation.metrics import boundary_rates, match_boundaries, reference_timeline


class BillboardTeacherAudit(unittest.TestCase):
    def setUp(self):
        self.reference = dict(
            duration=5,
            events=[
                dict(time=i, duration=1, value=label)
                for i, label in enumerate(["C:maj", "C:7", "N", "C:9", "X"])
            ],
        )
        intervals = [[i, i + 1] for i in range(5)]
        self.decision = decisions(
            intervals,
            ["D:maj", "C:maj", "C:maj", "C:7", "C:maj"],
            intervals,
            ["C:maj", "C:7", "N", "X", "X"],
            5,
        )
        self.sliced = scoring_slices(self.decision, self.reference)

    def test_quality_precision_counts_wrong_root_and_n_but_excludes_oov_x(self):
        support = defaultdict(int, maj=1)
        rows = {r["quality"]: r for r in quality_rows("test", "F", self.sliced, support)}
        self.assertEqual(rows["maj"]["predicted_seconds"], 4)
        self.assertEqual(rows["maj"]["scored_prediction_seconds"], 3)
        self.assertEqual(rows["maj"]["unscorable_prediction_seconds"], 1)
        self.assertEqual(rows["maj"]["complete_precision"], 0)
        self.assertAlmostEqual(rows["maj"]["quality_type_precision"], 1 / 3)
        self.assertIsNone(rows["7"]["complete_precision"])
        self.assertEqual(rows["7"]["unscorable_prediction_seconds"], 1)
        self.assertIsNone(rows["N"]["complete_precision"])

    def test_boundary_matching_is_one_to_one_and_empty_denominators_are_null(self):
        counts = match_boundaries([1.0], [0.95, 1.05], 0.1)
        row = boundary_rates(counts)
        self.assertEqual(row["matched"], 1)
        self.assertEqual(row["precision"], 0.5)
        self.assertEqual(row["recall"], 1)
        self.assertAlmostEqual(row["f1"], 2 / 3)
        empty = boundary_rates(match_boundaries([], [], 0.1))
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["f1"])

    def test_reference_gaps_are_x_and_adjacent_identical_holds_merge(self):
        intervals, labels = reference_timeline(
            dict(
                duration=4,
                events=[
                    dict(time=1, duration=1, value="C:maj"),
                    dict(time=2, duration=1, value="C:maj"),
                ],
            )
        )
        np.testing.assert_array_equal(intervals, [[0, 1], [1, 3], [3, 4]])
        self.assertEqual(labels, ["X", "C:maj", "X"])


if __name__ == "__main__":
    unittest.main()
