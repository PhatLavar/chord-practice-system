"""Known-answer checks for prediction-only quotas, duration scores and grouped inference."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from acr.evaluation.agreement import FIELDS, HEADS, components, decisions
from acr.evaluation.selector import (
    COMPONENTS,
    DurationScorer,
    agreement_mask,
    duration_by_label,
    matched_mask,
    merge_selected,
    paired_bootstrap,
    qualify,
)
from acr.vocabulary import QUALITIES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qualify_e_selector import PLAN, load_plan, run


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.intervals = np.array([[0, 1.5], [1.5, 3], [3, 4], [4, 5]])
        self.labels = ["C:maj", "C:7", "N", "X"]
        self.decision = decisions(
            self.intervals,
            self.labels,
            [[0, 0.4], [0.4, 1.8], [1.8, 3], [3, 5]],
            ["C:min", "D:min", "C:maj", "N"],
            5,
        )
        self.rarity = {q: "common" for q in QUALITIES}

    def test_real_mask_and_null_match_full_symbols_even_for_same_root(self):
        real = agreement_mask(self.decision, "root")
        quota = duration_by_label(self.intervals, self.labels, real)
        self.assertAlmostEqual(quota["C:maj"], 0.4)
        self.assertAlmostEqual(quota["C:7"], 1.2)
        self.assertEqual(set(quota), {"C:maj", "C:7"})
        for seed in range(31):
            selected = matched_mask(self.intervals, self.labels, "root", quota, seed, "s")
            actual = duration_by_label(self.intervals, self.labels, selected)
            for label, value in quota.items():
                self.assertAlmostEqual(actual[label], value)
            self.assertTrue(np.all(selected[:, 1] <= 3))

    def test_seeded_masks_are_reproducible_and_do_not_receive_reference(self):
        quota = {"C:maj": 0.4}
        original = matched_mask(self.intervals, self.labels, "root", quota, 3, "s")
        again = matched_mask(self.intervals, self.labels, "root", quota, 3, "s")
        np.testing.assert_array_equal(original, again)
        variants = [
            matched_mask(self.intervals, self.labels, "root", quota, seed, "s").tolist()
            for seed in range(20)
        ]
        self.assertGreater(len({str(v) for v in variants}), 1)
        for function in (matched_mask, agreement_mask, duration_by_label):
            self.assertNotIn("reference", inspect.signature(function).parameters)
        before = agreement_mask(self.decision, "root").copy()
        for value in ("X", "D:9", "N"):
            ref = dict(duration=5, events=[dict(time=0, duration=5, value=value)])
            DurationScorer(self.decision, ref, "root", self.rarity).score(original)
        np.testing.assert_array_equal(before, agreement_mask(self.decision, "root"))
        np.testing.assert_array_equal(original, again)

    def test_empty_full_impossible_and_absent_component_quotas(self):
        self.assertEqual(
            matched_mask(self.intervals, self.labels, "root", {}, 1, "s").shape, (0, 2)
        )
        full = matched_mask(self.intervals, self.labels, "root", {"C:maj": 1.5, "C:7": 1.5}, 1, "s")
        np.testing.assert_array_equal(full, [[0, 3]])
        for quota in ({"C:maj": 2}, {"N": 1}, {"X": 1}, {"C:maj": -0.1}):
            with self.assertRaises(ValueError):
                matched_mask(self.intervals, self.labels, "root", quota, 1, "s")

    def test_fractional_quota_does_not_emit_zero_length_float_residuals(self):
        intervals = np.array([[0.0, 0.3], [0.3, 20.7]])
        labels = ["C:maj", "C:7"]
        for seed in range(31):
            selected = matched_mask(intervals, labels, "root", {"C:7": 20.4}, seed, "s")
            self.assertTrue(np.all(selected[:, 1] > selected[:, 0]))
            self.assertAlmostEqual(float(np.diff(selected, axis=1).sum()), 20.4)

    def test_interval_integral_retains_n_errors_x_and_partial_oov(self):
        decision = decisions([[0, 5]], ["C:maj"], [[0, 5]], ["C:maj"], 5)
        reference = dict(
            duration=5,
            events=[
                dict(time=i, duration=1, value=s)
                for i, s in enumerate(["C:maj", "N", "C:9", "X", "D:min"])
            ],
        )
        expected = {"root": (3, 2, 4), "triad": (2, 1, 3)}
        for component, (eligible, correct, scored) in expected.items():
            scorer = DurationScorer(decision, reference, component, self.rarity)
            row = scorer.score([[0, 5]])["ALL"]
            self.assertAlmostEqual(row["eligible_seconds"], eligible)
            self.assertAlmostEqual(row["correct_seconds"], correct)
            self.assertAlmostEqual(row["scored_selected_seconds"], scored)
            self.assertAlmostEqual(row["precision"], correct / scored)
            self.assertAlmostEqual(row["correct_coverage"], correct / eligible)
            self.assertEqual(row["selected_known_absence_seconds"], 1)
            empty = scorer.score([])["ALL"]
            self.assertIsNone(empty["precision"])
            self.assertEqual(empty["correct_seconds"], 0)
            self.assertEqual(empty["eligible_seconds"], eligible)
        partial = DurationScorer(decision, reference, "root", self.rarity).score([[0.5, 2.5]])[
            "ALL"
        ]
        self.assertAlmostEqual(partial["correct_seconds"], 1)
        self.assertAlmostEqual(partial["correct_coverage"], 1 / 3)
        self.assertAlmostEqual(partial["precision"], 0.5)

    def test_integral_matches_direct_intersections_on_irregular_intervals(self):
        labels = ["C:maj", "D:min", "N", "C:9", "X"]
        ends = [0, 0.37, 1.13, 2.71, 3.09, 5]
        reference = dict(
            duration=5,
            events=[
                dict(time=a, duration=b - a, value=s)
                for a, b, s in zip(ends[:-1], ends[1:], labels)
            ],
        )
        truth, quality = components(labels)
        rng = np.random.default_rng(1)
        for component in COMPONENTS:
            j = HEADS.index(component)
            scorer = DurationScorer(self.decision, reference, component, self.rarity)
            f, _ = components(self.labels)
            for _ in range(10):
                points = np.sort(rng.uniform(0, 5, 4))
                selected = points.reshape(2, 2)
                direct = dict.fromkeys(FIELDS[2:], 0.0)
                for a, b in selected:
                    for (fa, fb), pred in zip(self.intervals, f[:, j]):
                        for ta, tb, target, q in zip(ends[:-1], ends[1:], truth[:, j], quality):
                            seconds = max(0, min(b, fb, tb) - max(a, fa, ta))
                            eligible, absent = target >= 0, q == "N"
                            flags = [
                                True,
                                eligible,
                                absent,
                                not eligible and not absent,
                                eligible or absent,
                                eligible and pred == target,
                            ]
                            for key, flag in zip(FIELDS[2:], flags):
                                direct[key] += seconds * flag
                actual = scorer.score(selected)["ALL"]
                for key, expected in direct.items():
                    self.assertAlmostEqual(actual[key], expected)

    def test_masks_cannot_overlap_or_extend_scoring_domain(self):
        with self.assertRaises(ValueError):
            merge_selected([[0, 2], [1, 3]])
        ref = dict(duration=5, events=[dict(time=0, duration=5, value="C:maj")])
        scorer = DurationScorer(self.decision, ref, "root", self.rarity)
        with self.assertRaises(ValueError):
            scorer.score([[0, 5.1]])

    def test_group_bootstrap_uses_pooled_ratios_and_preserves_pair(self):
        groups = [[[2, 1, 10], [4, 2, 10]], [[20, 10, 100], [40, 20, 100]]]
        result = paired_bootstrap(groups)
        self.assertAlmostEqual(result["lower"], 15)
        self.assertAlmostEqual(result["upper"], 15)
        self.assertEqual(result, paired_bootstrap(groups))
        with self.assertRaises(ValueError):
            paired_bootstrap([groups[0]])

    def test_gate_requires_incremental_value_and_handles_missing_precision(self):
        screen = load_plan(PLAN)["screen"]
        real = {c: dict(correct_coverage=0.32, precision=0.8) for c in COMPONENTS}
        nulls = {c: [dict(correct_coverage=0.3, precision=0.78)] * 31 for c in COMPONENTS}
        interval = dict(lower=0.5, upper=3)
        self.assertTrue(qualify(real, nulls, interval, screen)["screen_pass"])
        self.assertFalse(qualify(real, nulls, dict(lower=-0.1, upper=3), screen)["screen_pass"])
        real["triad"]["precision"] = None
        self.assertEqual(qualify(real, nulls, interval, screen)["status"], "inconclusive")

    def test_protocol_rejects_changed_gate_and_preserves_existing_outputs(self):
        plan = load_plan(PLAN)
        with tempfile.TemporaryDirectory(prefix="selector-", dir=Path.cwd()) as folder:
            path = Path(folder) / "plan.json"
            changed = deepcopy(plan)
            changed["screen"]["mean_useful_mass_gain_points"] = 0
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_plan(path)
            with self.assertRaises(FileExistsError):
                run(output=Path(folder), mask_path=Path(folder) / "masks.npz")


if __name__ == "__main__":
    unittest.main()
