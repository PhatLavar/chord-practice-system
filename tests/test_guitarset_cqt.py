import json
from pathlib import Path
import unittest

import numpy as np

try:
    from acr.data.guitarset.cqt import extract, frame_labels, normalization, selected_records
    from acr.evaluation.metrics import timeline
except ModuleNotFoundError as error:
    if error.name not in {"librosa", "soundfile", "mir_eval"}:
        raise
    extract = None


@unittest.skipIf(extract is None, "Install requirements-audio.txt")
class GuitarSetCQT(unittest.TestCase):
    def test_player_split(self):
        import csv

        manifest = Path("splits/guitarset-player-v1.csv")
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["id"] for r in rows}), 360)
        expected = {"train": {"00", "01", "02", "03"}, "validation": {"05"}, "test": {"04"}}
        for part, players in expected.items():
            subset = [r for r in rows if r["partition"] == part]
            self.assertEqual({r["player"] for r in subset}, players)
            self.assertEqual({r["progression"] for r in subset}, {"0", "1", "2"})
        self.assertEqual(sum(r["partition"] == "excluded" for r in rows), 2)
        selected = selected_records(0, False, manifest)
        self.assertEqual(len(selected), 300)
        self.assertFalse(any(rid.startswith("04_") for rid in selected))
        self.assertNotEqual(selected, selected_records(0))

    def test_tone_and_frame_clock(self):
        cfg = json.loads(Path("configs/p2/p2-guitarset-cqt.json").read_text())
        sr = 44100
        t = np.arange(3 * sr) / sr
        x, times, duration = extract(np.sin(2 * np.pi * 440 * t).astype(np.float32), sr, cfg)
        self.assertEqual(x.shape[1], 144)
        self.assertLessEqual(abs(int(x.mean(0).argmax()) - 90), 1)
        self.assertAlmostEqual(times[1] - times[0], 2048 / 22050)
        self.assertLess(times[-1], duration)

    def test_boundaries_and_oov_mask(self):
        y = frame_labels(
            np.array([0, 0.5, 1, 1.5, 2]),
            [dict(time=0, duration=1, value="C:maj"), dict(time=1, duration=1, value="C:(1,5)")],
        )
        self.assertTrue((y[:2] > 0).all())
        self.assertTrue((y[2:] == -100).all())

    def test_normalization_train_only(self):
        songs = {
            "a": {"x": np.array([[1.0, 2.0], [3.0, 4.0]])},
            "b": {"x": np.array([[100.0, 200.0]])},
        }
        roles = {"a": "train", "b": "validation"}
        first = normalization(songs, roles)
        songs["b"]["x"] *= 100
        self.assertEqual(first, normalization(songs, roles))
        self.assertEqual(first["mean"], 2.5)

    def test_no_test_recordings_selected(self):
        import csv

        with open("reports/p2/guitarset-labels/folds.csv") as f:
            rows = list(csv.DictReader(f))
        test = {r["id"] for r in rows if r["fold"] == "0" and r["partition"] == "test"}
        self.assertFalse(test & selected_records(0).keys())
        self.assertEqual(len(selected_records(0, True)), 4)

    def test_explicit_unknown_gaps(self):
        intervals, labels = timeline([dict(time=1, duration=1)], 3, ["C:maj"], "X")
        self.assertEqual(intervals, [[0.0, 1.0], [1.0, 2.0], [2.0, 3]])
        self.assertEqual(labels, ["X", "C:maj", "X"])
        intervals, _ = timeline([dict(time=0, duration=1.00001)], 1, ["C:maj"], "X")
        self.assertEqual(intervals, [[0.0, 1]])
        with self.assertRaises(ValueError):
            timeline([dict(time=0, duration=1.01)], 1, ["C:maj"], "X")
        intervals, labels = timeline([dict(time=0, duration=1)], 1.00000000001, ["C:maj"], "X")
        for a, b in intervals:
            self.assertGreater(float(f"{b:.17g}"), float(f"{a:.17g}"))
