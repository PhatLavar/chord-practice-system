import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mir_eval

from acr.data.event_tokens import decode_events, encode_events
from acr.data.guitarset.event_crops import (
    SAMPLE_RATE,
    audit,
    canonical_intervals,
    crop_events,
    inspect_crop,
    quantization_disagreement,
)


def event(start, duration, value="C:maj"):
    return dict(time=start, duration=duration, value=value)


class EventCropAdmission(unittest.TestCase):
    def test_real_gaps_are_unknown_and_only_sample_scale_seams_are_snapped(self):
        intervals, corrections = canonical_intervals(
            [event(0, 0.5), event(0.5 + 0.5 / SAMPLE_RATE, 0.25)], 1.0
        )
        self.assertEqual(len(corrections), 1)
        self.assertEqual(intervals[1]["start"], 0.5)
        self.assertEqual(intervals[-1]["quality"], "gap")
        self.assertEqual(intervals[-1]["label"], -100)
        self.assertNotIn(0, [interval["label"] for interval in intervals])
        tail, corrections = canonical_intervals([event(0, 1 - 0.5 / SAMPLE_RATE)], 1.0)
        self.assertEqual(tail[-1]["end"], 1.0)
        self.assertEqual(len(corrections), 1)

    def test_invalid_annotations_are_rejected(self):
        for events in (
            [],
            [event(-0.1, 0.5)],
            [event(0, 0)],
            [event(0, float("nan"))],
            [event(0, 1.1)],
            [event(0, 0.6), event(0.4, 0.3)],
            [event(0, 0.5, "invalid chord")],
        ):
            with self.assertRaises((ValueError, mir_eval.chord.InvalidChordException)):
                canonical_intervals(events, 1.0)

    def test_crop_carries_initial_chord_merges_equal_ids_and_retains_unknown(self):
        intervals, _ = canonical_intervals(
            [event(0, 0.4), event(0.4, 0.2), event(0.6, 0.2, "C:9"), event(0.8, 0.2, "X")],
            1.0,
        )
        result = crop_events(intervals, 0.2, 1.0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], (0.0, 1))
        self.assertAlmostEqual(result[1][0], 0.4)
        self.assertEqual(result[1][1], -100)
        row = inspect_crop(intervals, 0.2, 1.0)
        self.assertFalse(row["accepted_288"])
        self.assertTrue(row["accepted_289"])
        self.assertEqual(row["reasons_288"], ["unknown_target"])
        with self.assertRaises(ValueError):
            crop_events(intervals, 0, 1.1)

    def test_grid_endpoint_collision_and_length_failures_are_independent_of_unknown(self):
        intervals, _ = canonical_intervals([event(0, 0.04, "X"), event(0.04, 0.96)], 1)
        row = inspect_crop(intervals, 0, 1)
        self.assertEqual(row["reasons_288"], ["unknown_target", "time_grid_collision_or_endpoint"])
        self.assertEqual(row["reasons_289"], ["time_grid_collision_or_endpoint"])
        intervals, _ = canonical_intervals([event(0, 0.98), event(0.98, 0.02, "N")], 1)
        self.assertFalse(inspect_crop(intervals, 0, 1)["accepted_289"])
        intervals, _ = canonical_intervals(
            [event(i * 0.1, 0.1, "C:maj" if i % 2 else "D:min") for i in range(200)], 20
        )
        self.assertEqual(inspect_crop(intervals, 0, 20)["reasons_289"], ["decoder_length"])

    def test_quantization_disagreement_is_a_duration_not_token_accuracy(self):
        events = [(0.0, 1), (0.34, 15)]
        decoded = decode_events(encode_events(events, 1), 1)
        self.assertAlmostEqual(quantization_disagreement(events, decoded, 1), 0.04)

    def test_unpinned_sources_fail_before_annotation_or_audio_read(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "annotation.zip").write_bytes(b"not the source")
            manifest = raw / "inventory.json"
            manifest.write_text(json.dumps(dict(source_sha256={"annotation.zip": "wrong"})))
            with patch("acr.data.guitarset.event_crops.INVENTORY", manifest):
                with self.assertRaisesRegex(ValueError, "Unpinned GuitarSet"):
                    audit(raw)


if __name__ == "__main__":
    unittest.main()
