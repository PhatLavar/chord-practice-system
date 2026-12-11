from pathlib import Path
import tempfile
import unittest

from acr.data.guitarset.labels import map_symbol
from acr.data.swd import (
    ARCHIVE,
    canonical_events,
    composition_folds,
    inventory,
    local_intervals,
    normalize_symbol,
)


class SWDInventory(unittest.TestCase):
    def test_folds_keep_both_performances_and_ignore_input_order(self):
        recordings = [
            f"Schubert_D911-{i:02}_{performance}"
            for i in range(1, 25)
            for performance in ("HU33", "SC06")
        ]
        rows = composition_folds(recordings)
        self.assertEqual(rows, composition_folds(list(reversed(recordings))))
        self.assertEqual(len(rows), 240)
        for fold in range(5):
            selected = [r for r in rows if r["fold"] == fold]
            for composition in {r["composition"] for r in selected}:
                group = [r for r in selected if r["composition"] == composition]
                self.assertEqual(len(group), 2)
                self.assertEqual(len({r["partition"] for r in group}), 1)
        validation = [r for r in rows if r["fold"] == 0 and r["partition"] == "validation"]
        self.assertEqual(len(validation), 10)

    def test_gaps_are_unknown_bounded_final_clip_keeps_original(self):
        source = [dict(start="0.1", end="1.02", extended="B:dim7/C")]
        events, changes = canonical_events(source, 1.0)
        self.assertEqual(source[0]["end"], "1.02")
        self.assertEqual(events[0]["value"], "X")
        self.assertEqual(events[1]["value"], "B:dim7/b2")
        self.assertAlmostEqual(sum(e["duration"] for e in events), 1.0)
        self.assertAlmostEqual(changes[0]["seconds"], 0.02)
        for rows in (
            [dict(start=0, end=1.031, extended="C")],
            [dict(start=0, end=0.8, extended="C"), dict(start=0.7, end=1, extended="G")],
            [dict(start=-0.1, end=1, extended="C")],
        ):
            with self.assertRaises(ValueError):
                canonical_events(rows, 1.0)

    def test_sample_duration_avoids_long_recording_cancellation(self):
        from acr.data.guitarset.event_crops import inspect_crop

        start = 3 * 564480 / 22050
        end = 4 * 564480 / 22050
        self.assertGreater(end - start, 25.6)
        intervals = local_intervals([dict(time=0.0, duration=200.0, value="C:maj")], start)
        self.assertTrue(inspect_crop(intervals, 0.0, 564480 / 22050)["accepted_289"])
        collision = local_intervals(
            [
                dict(time=0.0, duration=0.01, value="C:maj"),
                dict(time=0.01, duration=25.59, value="G:maj"),
            ],
            0,
        )
        self.assertFalse(inspect_crop(collision, 0.0, 25.6)["accepted_289"])

    def test_native_cache_preserves_invalid_target_audio_and_rejects_tampering(self):
        import json
        import numpy as np
        from unittest.mock import patch
        from acr.data.guitarset.cqt import digest
        from acr.data.swd_cache import load_cache

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            np.save(cache / "features.npy", np.zeros((1, 257, 144), dtype=np.float32))
            (cache / "index.json").write_text(
                json.dumps(
                    [dict(recording="heldout", partition="validation", feature=0, tokens=None)]
                )
            )
            (cache / "references.json").write_text("{}")
            meta = dict(
                status="complete",
                identity=dict(smoke=False),
                recordings=dict(heldout="validation"),
                artifact_sha256={p.name: digest(p) for p in cache.iterdir()},
            )

            def save_meta():
                (cache / "metadata.json").write_text(json.dumps(meta))

            save_meta()
            with (
                patch(
                    "acr.data.swd_cache.cache_identity",
                    side_effect=lambda cfg, family, smoke: dict(smoke=smoke),
                ),
                patch("acr.data.swd_cache.selected_roles", return_value=dict(heldout="validation")),
            ):
                features, rows, _, _ = load_cache(cache, {})
                self.assertEqual(rows[0]["feature"], 0)
                self.assertIsNone(rows[0]["tokens"])
                features._mmap.close()
                with self.assertRaisesRegex(ValueError, "mode mismatch"):
                    load_cache(cache, {}, smoke=True)
                meta["recordings"]["heldout"] = "train"
                save_meta()
                with self.assertRaisesRegex(ValueError, "partition IDs"):
                    load_cache(cache, {})
                meta["recordings"]["heldout"] = "validation"
                save_meta()
                (cache / "index.json").write_text("[]")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    load_cache(cache, {})

    def test_absolute_bass_conversion_preserves_extended_degrees(self):
        self.assertEqual(normalize_symbol("B:dim7/C"), "B:dim7/b2")
        self.assertEqual(normalize_symbol("F:(b3,5,b7)/G#"), "F:(b3,5,b7)/b3")
        self.assertEqual(normalize_symbol("A#/D"), "A#/3")
        self.assertEqual(normalize_symbol("N"), "N")
        self.assertEqual(normalize_symbol("G"), "G")
        self.assertGreaterEqual(map_symbol(normalize_symbol("B:dim7/C"))["complete"], 1)
        self.assertEqual(map_symbol(normalize_symbol("A#:(3,b7)"))["quality"], "OOV")
        with self.assertRaises(ValueError):
            normalize_symbol("C:maj/3")

    def test_wrong_release_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / ARCHIVE).write_bytes(b"wrong release")
            output = raw / "out"
            with self.assertRaisesRegex(ValueError, "Unpinned SWD"):
                inventory(raw, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
