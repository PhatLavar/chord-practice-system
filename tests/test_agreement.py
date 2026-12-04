"""Partial agreement uses predictions only and preserves duration/missing-label semantics."""

import unittest

import numpy as np

from acr.evaluation.agreement import (
    components,
    decisions,
    scoring_slices,
    tally,
    rates,
    complementarity,
    quality_support,
)


class ComponentAgreement(unittest.TestCase):
    def test_partial_agreement_does_not_invent_complete_chords(self):
        result = decisions(
            [[0, 1], [1, 2], [2, 3], [3, 4]],
            ["C:maj", "C:maj7", "X", "N"],
            [[0, 1], [1, 2], [2, 3], [3, 4]],
            ["C:min", "C:maj", "X", "N"],
            4,
        )
        partial, whole = result["masks"]["component_agreement"], result["masks"]["whole_agreement"]
        np.testing.assert_array_equal(partial[0], [True, True, False, True, False])
        np.testing.assert_array_equal(partial[1], [True, True, True, False, False])
        self.assertFalse(partial[2].any())
        np.testing.assert_array_equal(partial[3], [True, False, False, False, True])
        np.testing.assert_array_equal(partial[:, 4], whole[:, 4])
        self.assertTrue(np.all(partial | ~whole))

    def test_selection_independent_of_reference_and_predictions_align_without_gold(self):
        result = decisions(
            [[0, 1], [1, 3]], ["C:maj", "D:min"], [[0, 2], [2, 3]], ["C:maj", "D:min"], 3
        )
        np.testing.assert_array_equal(result["intervals"], [[0, 1], [1, 2], [2, 3]])
        snapshot = {k: v.copy() for k, v in result["masks"].items()}
        for events in (
            [dict(time=0, duration=3, value="C:maj")],
            [dict(time=0, duration=0.25, value="N"), dict(time=0.25, duration=2.75, value="X")],
        ):
            sliced = scoring_slices(result, dict(events=events, duration=3))
            self.assertAlmostEqual(sliced["seconds"].sum(), 3)
            for policy in snapshot:
                np.testing.assert_array_equal(snapshot[policy], result["masks"][policy])
        with self.assertRaisesRegex(ValueError, "complete recording"):
            decisions([[1, 3]], ["C:maj"], [[0, 3]], ["C:maj"], 3)

    def test_operational_precision_counts_n_errors_and_exposes_unknown_selection(self):
        target = np.array([-100, -100, 0])
        stats = tally(
            target,
            np.array([0, 0, 0]),
            np.ones(3, dtype=bool),
            np.array([1.0, 2.0, 3.0]),
            np.array([True, False, False]),
        )
        self.assertEqual(stats["selected_known_absence_seconds"], 1)
        self.assertEqual(stats["selected_unscorable_seconds"], 2)
        self.assertEqual(rates(stats)["precision"], 0.75)
        self.assertEqual(rates(stats)["coverage"], 1)
        self.assertEqual(rates(stats)["audio_coverage"], 1)
        empty = tally(
            np.array([0]), np.array([0]), np.array([False]), np.array([1.0]), np.array([False])
        )
        self.assertIsNone(rates(empty)["precision"])
        self.assertEqual(rates(empty)["coverage"], 0)

    def test_oov_retains_root_gate_without_fabricating_triad_or_extension(self):
        truth, quality = components(["C:9", "N", "X"])
        np.testing.assert_array_equal(truth[0], [0, 0, -100, -100, -100])
        self.assertEqual(quality[0], "OOV")
        with self.assertRaisesRegex(ValueError, "outside"):
            components(["C:9"], prediction=True)

    def test_complementarity_is_duration_weighted_and_includes_abstention_errors(self):
        stats = complementarity(
            np.array([0, 0, 0, 0]),
            np.array([0, 0, 1, -100]),
            np.array([0, 1, 0, -100]),
            np.array([1.0, 2.0, 3.0, 4.0]),
        )
        self.assertEqual(stats["eligible_seconds"], 10)
        self.assertEqual(stats["both_correct_seconds"], 1)
        self.assertEqual(stats["F_only_correct_seconds"], 2)
        self.assertEqual(stats["E_only_correct_seconds"], 3)
        self.assertEqual(stats["both_wrong_seconds"], 4)

    def test_rarity_uses_training_only_and_support_includes_unannotated_x(self):
        refs = dict(
            train=dict(
                duration=101,
                events=[
                    dict(time=0, duration=99, value="C:maj"),
                    dict(time=99, duration=0.5, value="C:min6"),
                ],
            ),
            val=dict(duration=100, events=[dict(time=0, duration=100, value="C:min6")]),
        )
        rarity, rows = quality_support(refs, dict(train="train", val="validation"), 0.01)
        self.assertEqual(rarity["min6"], "rare")
        self.assertEqual(rarity["dim7"], "unseen")
        self.assertEqual(rarity["maj"], "common")
        self.assertEqual(
            next(r["seconds"] for r in rows if r["partition"] == "train" and r["quality"] == "X"),
            1.5,
        )
