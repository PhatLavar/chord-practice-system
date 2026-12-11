"""Known-answer checks for the generic verification helpers; synthetic files only."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from acr.common.hashing import sha256_bytes, sha256_file
from acr.verification.archives import passed_records, pinned_archive, selected_checkpoint
from acr.verification.gates import bootstrap_weights, paired_intervals, percentile_interval
from acr.verification.identity import (
    byte_mismatches,
    equal_except,
    identity_matches,
    lf_matches,
    sealed,
)


def result_zip(path, members):
    manifest = {name: sha256_bytes(content) for name, content in members.items()}
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr("root/" + name, content)
        archive.writestr("root/export_manifest.json", json.dumps(manifest))
    return path


class ArchiveChecks(unittest.TestCase):
    def test_records_need_their_own_accepted_status(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.json", Path(folder) / "b.json"
            a.write_text(json.dumps(dict(status="passed")))
            b.write_text(json.dumps(dict(status="passed verification")))
            records = passed_records([(a, "passed"), (b, "passed verification")])
            self.assertEqual([r["status"] for r in records], ["passed", "passed verification"])
            with self.assertRaisesRegex(ValueError, "not passed"):
                passed_records([(a, "passed"), (b, "passed")])

    def test_pinned_archive_and_selected_checkpoint(self):
        run = json.dumps(dict(status="complete")).encode()
        metrics = json.dumps(dict(selected_state_sha256="s", selected_update=7)).encode()
        with tempfile.TemporaryDirectory() as folder:
            path = result_zip(
                Path(folder) / "r.zip", {"x/run.json": run, "x/metrics.json": metrics}
            )
            with self.assertRaisesRegex(ValueError, "verification record"):
                pinned_archive(path, "root/", dict(results_sha256="0" * 64))
            archive = pinned_archive(path, "root/", dict(results_sha256=sha256_file(path)))
            pin = dict(state_sha256="s", update=7)
            self.assertEqual(selected_checkpoint(archive, "x/", pin, "F")["selected_update"], 7)
            self.assertEqual(set(archive.consumed), {"x/run.json", "x/metrics.json"})
            legacy = dict(state_sha256="s", selected_update=7)
            self.assertEqual(selected_checkpoint(archive, "x/", legacy, "E")["selected_update"], 7)
            with self.assertRaisesRegex(ValueError, "differs from verification: E"):
                selected_checkpoint(archive, "x/", dict(state_sha256="s", update=8), "E")
            archive.zip.close()


class IdentityChecks(unittest.TestCase):
    def test_identity_and_artifact_comparisons(self):
        self.assertEqual(
            identity_matches(dict(a=1, b=2, c=3), dict(a=1, b=0, c=9), ("a", "b")),
            dict(a=True, b=False),
        )
        self.assertTrue(equal_except(dict(a=1, t="x"), dict(a=1, t="y"), ("t",)))
        self.assertFalse(equal_except(dict(a=1, t="x"), dict(a=2, t="x"), ("t",)))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "a.json").write_bytes(b"{}\r\n")
            (folder / "b.npz").write_bytes(b"data")
            lf = sha256_bytes(b"{}\n")
            pins = {"a.json": lf, "b.npz": sha256_bytes(b"data")}
            self.assertEqual(lf_matches(folder, ["a.json"], pins), {"a.json": True})
            self.assertEqual(byte_mismatches(folder, ["a.json", "b.npz"], pins), ["a.json"])
            self.assertFalse(sealed(folder, pins))
            pins["a.json"] = sha256_file(folder / "a.json")
            self.assertTrue(sealed(folder, pins))


class GateChecks(unittest.TestCase):
    def test_bootstrap_weights_count_every_draw(self):
        weights = bootstrap_weights(4, 50, 20261119)
        self.assertEqual(weights.shape, (50, 4))
        self.assertTrue(np.all(weights.sum(1) == 4))
        rng = np.random.default_rng(20261119)
        first = np.bincount(rng.integers(0, 4, size=(50, 4))[0], minlength=4)
        np.testing.assert_array_equal(weights[0], first)
        np.testing.assert_array_equal(weights, bootstrap_weights(4, 50, 20261119))

    def test_paired_intervals_known_answer(self):
        self.assertEqual(percentile_interval(np.arange(101.0), (2.5, 97.5)), [2.5, 97.5])
        views = dict(H=dict(x=np.array([1.0, 2.0, 3.0])), A=dict(x=np.array([1.0, 1.0, 1.0])))
        self.assertEqual(
            paired_intervals(views, [("H", "A")], (0, 100)), {"H-A": {"x": [0.0, 2.0]}}
        )


if __name__ == "__main__":
    unittest.main()
