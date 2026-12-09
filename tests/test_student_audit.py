"""Known-answer checks for student audit geometry and fixed admission decisions."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_student import boundary_counts, decision, event_alignment, frame_truth
from acr.data.event_tokens import encode_events
from acr.training.student import load_plan


class StudentAuditTests(unittest.TestCase):
    def test_frame_truth_preserves_human_unknown_n_and_half_open_endpoints(self):
        reference = dict(
            events=[
                dict(time=0.0, duration=0.5, value="C:maj"),
                dict(time=0.5, duration=0.5, value="N"),
                dict(time=1.0, duration=0.5, value="X"),
            ]
        )
        actual = frame_truth(np.array([0.0, 0.49, 0.5, 0.99, 1.0, 1.5]), reference)
        np.testing.assert_array_equal(actual, [1, 1, 0, 0, -100, -100])

    def test_event_reconstruction_uses_prediction_cuts_and_keeps_unknown_tails(self):
        crops = [
            dict(
                start=0.0,
                duration=1.2,
                observed_duration=1.0,
                tokens=encode_events([(0.0, 1), (0.5, 15)], 1.0, vocabulary_size=289),
                forced_stop=False,
            ),
            dict(start=1.2, duration=0.3, observed_duration=0.0, tokens=[], forced_stop=False),
        ]
        actual = event_alignment(crops, np.array([0.0, 0.49, 0.5, 0.99, 1.0, 1.2, 1.5]))
        np.testing.assert_array_equal(actual, [1, 1, 15, 15, -100, -100, -100])

    def test_boundary_matching_is_one_to_one_and_excludes_recording_edges(self):
        reference = np.array([[0, 1], [1, 2], [2, 3]], dtype=float)
        prediction = np.array([[0, 0.95], [0.95, 1.05], [1.05, 3]], dtype=float)
        np.testing.assert_array_equal(boundary_counts(reference, prediction), [2, 2, 1])

    def test_admission_requires_gain_against_each_control_and_preserves_timing(self):
        def row(score, timing):
            return dict(
                selected={
                    c: dict(metrics=dict(tetrads=dict(score=score)), boundary=dict(f1=timing))
                    for c in ("guitarset", "swd", "billboard")
                }
            )

        results = {c: row(0.4, 0.4) for c in ("human", "F", "E")}
        results["FE"] = row(0.42, 0.4)
        screen = load_plan()["screen"]
        self.assertTrue(all(v["screen_pass"] for v in decision(results, screen).values()))
        bad = deepcopy(results)
        bad["F"] = row(0.43, 0.4)
        self.assertFalse(decision(bad, screen)["F"]["screen_pass"])
        bad = deepcopy(results)
        bad["FE"]["selected"]["billboard"]["boundary"]["f1"] = 0.39
        self.assertFalse(any(v["screen_pass"] for v in decision(bad, screen).values()))


if __name__ == "__main__":
    unittest.main()
