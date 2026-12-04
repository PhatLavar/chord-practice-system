"""Unknown collapse diagnostics keep missing/OOV/N labels and conditional probes distinct."""

from collections import Counter, defaultdict
import unittest

import torch

from acr.data.event_tokens import encode_events
from acr.evaluation.ted_unknown import (
    add_token,
    free_summary,
    phase,
    reference_slices,
    target_summary,
)


def crop(chords, duration=4):
    return dict(
        recording="sample",
        crop=0,
        start=0,
        duration=duration,
        partition="validation",
        forced_stop=False,
        tokens=encode_events(chords, duration, vocabulary_size=289),
    )


class TedUnknownDiagnosis(unittest.TestCase):
    def test_annotation_oov_unknown_silence_and_missing_are_separate(self):
        reference = dict(
            events=[
                dict(time=0, duration=1, value="C:maj"),
                dict(time=1, duration=1, value="D:9"),
                dict(time=2, duration=1, value="X"),
                dict(time=3, duration=0.5, value="N"),
            ]
        )
        result = reference_slices(reference, 0, 4)
        self.assertEqual(
            [group for _, _, group in result],
            [
                "supported_chord",
                "oov_known_root",
                "annotation_X",
                "no_chord_N",
                "missing_annotation",
            ],
        )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            reference_slices(
                dict(
                    events=[
                        dict(time=0, duration=2, value="C:maj"),
                        dict(time=1, duration=2, value="D:min"),
                    ]
                ),
                0,
                4,
            )

    def test_final_x_hold_is_scored_against_later_known_chord(self):
        prediction = crop([(0, -100)])
        target = crop([(0, -100), (1, 1)])
        reference = dict(
            events=[dict(time=0, duration=1, value="X"), dict(time=1, duration=3, value="C:maj")]
        )
        summary, _ = free_summary([prediction], {"sample": reference}, [target])
        self.assertEqual(summary["counts"]["final_X_hold_seconds"], 4)
        self.assertEqual(summary["counts"]["target_onset_after_last_prediction"], 1)
        self.assertEqual(summary["raw_reference_seconds"]["supported_chord"]["X"], 3)
        self.assertEqual(summary["raw_reference_seconds"]["annotation_X"]["X"], 1)

    def test_target_exclusions_and_no_chord_are_not_unknown(self):
        rows = [crop([(0, -100)]), crop([(0, 0)]), dict(tokens=None)]
        result = target_summary(rows)
        self.assertEqual(result["excluded_target_crops"], 1)
        self.assertEqual(result["all_unknown_crops"], 1)
        self.assertEqual(result["unknown_events"], 1)
        self.assertEqual(result["no_chord_events"], 1)

    def test_initial_root_has_no_previous_chord_and_special_root_is_counted(self):
        tokens = crop([(0, 1), (1, 15)])["tokens"]
        groups, extras = defaultdict(Counter), defaultdict(Counter)
        logits = torch.zeros(289)
        logits[269] = 10
        predicted = add_token(groups, extras, logits, tokens, 1, 4)
        self.assertEqual(tokens[:2], [286, 0])
        self.assertEqual(predicted, 269)
        self.assertEqual(extras["first_known_root"]["predicted_special_root"], 1)
        self.assertEqual(extras["first_known_root"]["correct"], 0)

    def test_quality_uses_gold_root_so_x_is_impossible_for_known_root(self):
        tokens = crop([(0, 1)])["tokens"]
        groups, extras = defaultdict(Counter), defaultdict(Counter)
        logits = torch.zeros(289)
        logits[285] = 100
        logits[270] = 2
        self.assertEqual(add_token(groups, extras, logits, tokens, 2, 4), 270)

    def test_eos_and_initial_time_do_not_inflate_continuation_metric(self):
        tokens = crop([(0, 1), (1, 15)])["tokens"]
        groups, extras = defaultdict(Counter), defaultdict(Counter)
        logits = torch.zeros(289)
        logits[287] = 1
        for position in (0, 3, len(tokens) - 2):
            add_token(groups, extras, logits, tokens, position, 4)
        self.assertEqual(extras["continuation"]["tokens"], 1)
        self.assertEqual(extras["continuation"]["premature_eos_top1"], 1)
        self.assertEqual(extras["continuation"]["continuation_mass_exceeds_eos"], 1)
        self.assertEqual(phase(len(tokens) - 2, 287), "eos")


if __name__ == "__main__":
    unittest.main()
