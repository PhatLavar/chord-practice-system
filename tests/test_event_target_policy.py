import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

import mir_eval

from acr.data.event_target_policy import exact_then_base, paired_intervals, paired_rows
from acr.data.guitarset.labels import map_symbol
from acr.data.teacher_recipes import tokens_for_crop
from acr.vocabulary import chord_label
from acr.experiments.baselines import target_policy


class EventTargetPolicyTests(unittest.TestCase):
    def test_export_keeps_selected_weights_separate_and_manifest_verifiable(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            directory = Path(temporary)
            root = directory / "experiment"
            cache = directory / "cache"
            cache.mkdir()
            for name in ("metadata.json", "index.json", "references.json", "audio.json"):
                (cache / name).write_text("{}")
            root.mkdir()
            (root / "full-common-prefix.json").write_text('{"paired": true}')
            for policy in ("strict", "backoff"):
                train = root / "full" / policy / "train"
                train.mkdir(parents=True)
                (train / "best.pt").write_bytes(b"selected")
                (train / "last.pt").write_bytes(b"terminal")
                (train / "metrics.json").write_text("{}")
            with patch.object(
                target_policy, "compare", return_value={"fixture": True}
            ), patch.object(
                target_policy.data, "cache_path", return_value=cache.relative_to(Path.cwd())
            ):
                archives = target_policy.export(
                    root, target_policy.data.PLAN, directory / "results.zip"
                )
            with zipfile.ZipFile(archives[0]) as archive:
                self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
                self.assertIn("experiment/full-common-prefix.json", archive.namelist())
                manifest = json.loads(archive.read("experiment/export_manifest.json"))
                for name, sha in manifest.items():
                    self.assertEqual(
                        hashlib.sha256(archive.read("experiment/" + name)).hexdigest(), sha
                    )
            with zipfile.ZipFile(archives[1]) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "experiment/full/strict/train/best.pt",
                        "experiment/full/backoff/train/best.pt",
                    },
                )

    def test_preserves_supported_and_backoffs_unknown(self):
        for symbol in ("C:(3,5)", "C:maj(*3,2)", "D:min7", "N", "X"):
            self.assertEqual(exact_then_base(symbol), map_symbol(symbol)["complete"])
        self.assertEqual(chord_label(exact_then_base("C:7(*5)")), "C:7")
        self.assertEqual(exact_then_base("C:5"), -100)
        with self.assertRaises(mir_eval.chord.InvalidChordException):
            exact_then_base("invalid chord")

    def test_preserves_gaps_and_geometry(self):
        events = [
            dict(time=0, duration=1, value="C:7(*5)"),
            dict(time=2, duration=1, value="C:(3,5)"),
        ]
        strict, candidate, _ = paired_intervals(events, 3)
        self.assertEqual(
            [(r["start"], r["end"]) for r in strict], [(r["start"], r["end"]) for r in candidate]
        )
        self.assertEqual(strict[1]["label"], -100)
        self.assertEqual(candidate[1]["label"], -100)
        self.assertEqual(chord_label(candidate[0]["label"]), "C:7")
        self.assertEqual(candidate[2]["label"], strict[2]["label"])

    def test_common_roster_masks_unencodable_candidate_but_keeps_validation(self):
        events = [
            dict(time=0, duration=0.02, value="C:7(*5)"),
            dict(time=0.02, duration=0.98, value="D:7(*5)"),
        ]
        strict, _, _ = paired_intervals(events, 1)
        row = dict(
            recording="sample",
            crop=0,
            start=0,
            duration=1,
            view="control",
            partition="validation",
            tokens=tokens_for_crop(strict, 0, 1),
        )
        self.assertIsNotNone(row["tokens"])
        data = paired_rows([row], {"sample": dict(events=events, duration=1)})
        self.assertIsNone(data["strict"]["validation"][0]["tokens"])
        self.assertIsNone(data["backoff"]["validation"][0]["tokens"])
        row["partition"] = "train"
        data = paired_rows([row], {"sample": dict(events=events, duration=1)})
        self.assertEqual(data["strict"]["train"], [])
        self.assertEqual(data["backoff"]["train"], [])


if __name__ == "__main__":
    unittest.main()
