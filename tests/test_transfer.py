"""Guards against target-statistic leakage and validation crop filtering in B2."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from acr.experiments.baselines.transfer import normalize_for_source, run, validation_audio


class FrozenTransfer(unittest.TestCase):
    def test_source_statistics_only_and_raw_features_unchanged(self):
        raw = np.array([[2.0, 6.0], [10.0, 14.0]], dtype=np.float32)
        original = raw.copy()
        songs = {"target": dict(x=raw, times=np.array([0.0, 1.0]), y=np.array([1, 2]))}
        source = dict(mean=2.0, std=4.0, fit_partition="train")
        actual = normalize_for_source(songs, source)
        np.testing.assert_array_equal(actual["target"]["x"], [[0.0, 1.0], [2.0, 3.0]])
        np.testing.assert_array_equal(raw, original)
        self.assertFalse(np.shares_memory(actual["target"]["x"], raw))
        self.assertIs(actual["target"]["y"], songs["target"]["y"])
        for invalid in (
            dict(source, fit_partition="validation"),
            dict(source, std=0.0),
            dict(source, mean=float("nan")),
        ):
            with self.assertRaisesRegex(ValueError, "source normalization"):
                normalize_for_source(songs, invalid)

    def test_unencodable_validation_audio_retained_without_token_context(self):
        rows = [
            dict(recording="val", partition="validation", feature=i, tokens=[1, 2])
            for i in range(66)
        ]
        rows[0]["tokens"] = None
        rows.append(dict(recording="train", partition="train", feature=None, tokens=None))
        with patch("acr.experiments.baselines.transfer.roles", return_value={"val": "validation"}):
            selected, refs = validation_audio(rows, {"val": {"duration": 10}}, "swd")
            self.assertEqual(len(selected), 66)
            self.assertEqual(selected[0]["feature"], 0)
            self.assertTrue(all("tokens" not in row for row in selected))
            self.assertEqual(set(refs), {"val"})
            self.assertIsNone(rows[0]["tokens"])
            with self.assertRaisesRegex(ValueError, "roster changed"):
                validation_audio(rows[1:], refs, "swd")
            rows[0]["feature"] = None
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                validation_audio(rows, refs, "swd")

    def test_no_overwrite_or_partial_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            marker = output / "existing-result.json"
            marker.write_text("preserve")
            with self.assertRaises(FileExistsError):
                run(Path("absent-plan.json"), output)
            self.assertEqual(marker.read_text(), "preserve")
