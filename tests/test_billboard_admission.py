"""Admission must preserve feature gaps, target vocabulary and frozen group roles."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from acr.data import nnls
from acr.data.billboard.admission import inspect_recording, roles, rollon_transform


class BillboardAdmissionTests(unittest.TestCase):
    def test_full_recording_has_native_F_hop_and_unrepaired_E_feature_tail(self):
        times = np.arange(1100) * nnls.STEP / nnls.RATE
        x = np.ones((len(times), 24), dtype=np.float32)
        # Two 25.6 s crops; annotation ends beyond feature coverage.
        record, crops = inspect_recording(times, x, [(0, 26, "C:maj"), (26, 51.2, "D:min")])
        self.assertEqual(record["F_frames"], 550)
        self.assertEqual(record["F_scored_frames"], 550)
        self.assertEqual(crops[0]["valid_input_frames"], 257)
        self.assertEqual(crops[0]["padded_input_frames"], 0)
        self.assertTrue(crops[0]["accepted_E"])
        self.assertFalse(crops[1]["feature_coverage"])
        self.assertFalse(crops[1]["accepted_E"])
        self.assertEqual(record["E_accepted"], 1)

    def test_OOV_and_gaps_are_not_N_and_short_crop_is_zero_pad_only(self):
        times = np.arange(22) * nnls.STEP / nnls.RATE
        record, crops = inspect_recording(
            times, np.ones((22, 24)), [(0, 0.2, "N"), (0.3, 0.7, "C:9"), (0.7, 1.0, "C:maj")]
        )
        self.assertGreater(record["frame_counts"]["N"], 0)
        self.assertGreater(record["frame_counts"]["X_or_OOV_or_gap"], 0)
        self.assertEqual(crops[0]["valid_input_frames"], 10)
        self.assertEqual(crops[0]["padded_input_frames"], 247)
        self.assertTrue(crops[0]["accepted_E"])
        self.assertGreater(record["E_retained_quality_seconds"]["OOV"], 0)
        self.assertGreater(record["E_retained_quality_seconds"]["gap"], 0)

    def test_grid_collision_excludes_crop_without_rewriting_label_or_onset(self):
        times = np.arange(23) * nnls.STEP / nnls.RATE
        events = [(0, 0.03, "C:maj"), (0.03, 1.0, "D:min")]
        original = list(events)
        record, crops = inspect_recording(times, np.ones((23, 24)), events)
        self.assertFalse(crops[0]["accepted_289"])
        self.assertTrue(crops[0]["feature_coverage"])
        self.assertFalse(crops[0]["accepted_E"])
        self.assertEqual(events, original)

    def test_role_manifest_reuses_representatives_and_rejects_split_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roles.csv"

            def write(second):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        ["id", "group", "representative", "partition", "artist", "title"]
                    )
                    writer.writerows(
                        [
                            ["0001", "0001", "0001", "train_labeled", "A", "Song"],
                            ["0002", "0001", "0001", second, "A", "Song"],
                        ]
                    )

            write("train_labeled")
            _, selected = roles(path)
            self.assertEqual(set(selected), {"0001"})
            write("validation")
            with self.assertRaisesRegex(ValueError, "crosses"):
                roles(path)

    def test_rollon_recipe_changes_only_its_binding_and_keeps_original_text(self):
        # Portable fixture; tests do not require installed plugin binaries or Linux.
        values = dict(chromanormalize=0, rollon=0, s=0.7, tuningmode=0, useNNLS=1, whitening=1)
        template = "\n".join(
            'vamp:parameter_binding [ vamp:parameter [ vamp:identifier "'
            + k
            + '" ] ; vamp:value "'
            + str(v)
            + '"^^xsd:float ; ]'
            for k, v in values.items()
        )
        changed = rollon_transform(template)
        self.assertEqual(
            changed, template.replace('"rollon" ] ; vamp:value "0"', '"rollon" ] ; vamp:value "1"')
        )
        self.assertIn('"rollon" ] ; vamp:value "0"', template)
        with self.assertRaises(ValueError):
            rollon_transform(template.replace('"whitening"', '"unexpected"'))


if __name__ == "__main__":
    unittest.main()
