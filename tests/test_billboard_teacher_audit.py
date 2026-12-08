"""Known-answer checks for B13 audit denominators and timing; no training artifacts."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_billboard_teachers import (
    agreement_totals,
    boundary_rates,
    cell_row,
    quality_rows,
    reference_timeline,
)
from analyze_eos_errors import match_boundaries
from acr.evaluation.agreement import decisions, scoring_slices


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

    def test_complementarity_uses_all_eligible_seconds_and_rare_scope(self):
        metrics, cells = defaultdict(Counter), defaultdict(Counter)
        agreement_totals(self.sliced, {"maj": "common", "7": "rare"}, metrics, cells)
        row = cell_row("test", "ALL", "root", cells[("ALL", "root")])
        self.assertEqual(row["eligible_seconds"], 3)
        self.assertEqual(row["both_correct_seconds"], 1)
        self.assertEqual(row["F_only_correct_seconds"], 1)
        self.assertEqual(row["E_only_correct_seconds"], 1)
        self.assertEqual(row["both_wrong_seconds"], 0)
        self.assertEqual(row["oracle_union_accuracy"], 1)
        self.assertEqual(cells[("RARE", "root")]["eligible_seconds"], 1)
        # F's root prediction on known N is an error, not an unscored observation.
        self.assertEqual(metrics[("ALL", "root", "F_only")]["scored_selected_seconds"], 4)
        self.assertEqual(metrics[("ALL", "root", "F_only")]["correct_seconds"], 2)
        for field, value in metrics[("ALL", "complete", "whole_agreement")].items():
            self.assertEqual(value, metrics[("ALL", "complete", "component_agreement")][field])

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
