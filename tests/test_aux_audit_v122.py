"""Known-answer tests for the AAM A4 correction (aux-audit-v1.2.2), on synthetic MIDI."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from acr.common.hashing import lf_sha256
from acr.data.auxaudit.labels import content_summary
from acr.experiments.auxaudit import aam_content as ac
from acr.experiments.auxaudit import run as driver
from acr.experiments.auxaudit.aam import AAM, a4_status
from acr.experiments.auxaudit.common import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v1.2.2.json"
ROLES = dict(Piano="chords", Cello="chords", Violin="melody", Drums="drums")


def midi(pitches):
    """One-track file: the pitches sound together for 4 s (96 ticks per beat, 0.5 s beats)."""
    track = b"".join(bytes([0, 0x90, p, 100]) for p in pitches)
    offs = b"".join(bytes([0, 0x80, p, 0]) for p in pitches[1:])
    track += bytes([0x86, 0x00, 0x80, pitches[0], 0]) + offs + bytes([0, 0xFF, 0x2F, 0])
    head = b"MThd" + bytes([0, 0, 0, 6, 0, 0, 0, 1, 0, 96])
    return head + b"MTrk" + len(track).to_bytes(4, "big") + track


def reader(folder, songs):
    """AAM reader without the dataset: songs = {id: {instrument: pitches}}, all labelled C:maj."""
    cfg = load(CONFIG)["v11"]
    ds = AAM.__new__(AAM)
    ds.t, ds.spec, ds.roles = cfg["thresholds"], cfg["datasets"]["aam"], ROLES
    ds.segments = {sid: [("Cmaj", "C:maj", 0.0, 4.0)] for sid in songs}
    ds.midis = {}
    for sid, parts in songs.items():
        for name, pitches in parts.items():
            path = Path(folder) / f"{sid}_{name}.mid"
            path.write_bytes(midi(pitches))
            ds.midis.setdefault(sid, {})[name] = path
    return ds


def serial(tasks, workers):
    return [ac.measure(task) for task in tasks]


CHORD = [60, 64, 67]
PARTS = dict(Piano=CHORD, Violin=[70], Drums=[37])
DEMO = CHORD + [70, 37]


class ContentTests(unittest.TestCase):
    def test_demo_no_longer_changes_any_variant(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ac, "measure_all", serial):
            clean = reader(folder, {"0001": PARTS, "0002": PARTS})
            demo = reader(folder, {"0001": PARTS, "0002": dict(PARTS, Demo=DEMO)})
            a, b = ac.content(clean, 1), ac.content(demo, 1)
            old = demo.a4()
        self.assertEqual((a["demo_files_skipped"], b["demo_files_skipped"]), (0, 1))
        self.assertEqual(b["songs_affected"], 1)
        for name in (
            "status",
            "gating_melody_and_drums_excluded",
            "reported_melody_included",
            "diagnostic_any_overlap_not_gating",
        ):
            self.assertEqual(a[name], b[name], name)
        gating = b["gating_melody_and_drums_excluded"]
        self.assertEqual((b["status"], b["mask"]), ("pass", None))
        self.assertEqual(gating["class_seconds"]["exact"], 8.0)
        self.assertEqual(gating["hidden_extension_rate"], 0.0)
        # Melody (Bb) is a hidden b7 when the melody is included; drums never count.
        self.assertEqual(b["reported_melody_included"]["hidden_extension_rate"], 1.0)
        overlap = b["diagnostic_any_overlap_not_gating"]
        self.assertIsNone(overlap["hidden_extension_rate"])
        self.assertEqual(overlap["hidden_extension_note"], "not measured")
        # The v1 method still behaves as v1 did: the Demo mixdown leaks into the gate.
        self.assertEqual(old["status"], "mask")
        self.assertEqual(old["gating_melody_and_drums_excluded"]["hidden_extension_rate"], 0.5)
        self.assertEqual(old["diagnostic_any_overlap_not_gating"]["hidden_extension_rate"], 0.0)

    def test_unlisted_track_stops_before_measuring(self):
        with tempfile.TemporaryDirectory() as folder:
            ds = reader(folder, {"0001": PARTS, "0002": dict(PARTS, Theremin=[60])})
            with mock.patch.object(ac, "measure_all", side_effect=AssertionError("measured")):
                with self.assertRaisesRegex(ValueError, "Theremin"):
                    ac.content(ds, 1)

    def test_process_pool_gives_the_serial_result(self):
        with tempfile.TemporaryDirectory() as folder:
            songs = {f"{i:04d}": dict(PARTS, Piano=[60 + i, 64, 67]) for i in range(12)}
            ds = reader(folder, songs)
            with contextlib.redirect_stdout(io.StringIO()):
                pooled = ac.content(ds, 2)
            with mock.patch.object(ac, "measure_all", serial):
                self.assertEqual(pooled, ac.content(ds, 1))


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load(CONFIG)

    def outcome(self, kept, hidden):
        summary = dict(exact_plus_superset_fraction=kept, hidden_extension_rate=hidden)
        status, mask = a4_status(summary, self.cfg["v11"]["thresholds"])
        checks = ac.combine(self.cfg, dict(status=status, mask=mask))
        return checks, checks["mechanical_decision"].split(" (")[0]

    def test_three_branches_and_exact_thresholds(self):
        cases = [
            (0.7999999, 0.0, "REJECT"),
            (0.7999999, 0.5, "REJECT"),
            (0.80, 0.05, "ADMIT-WITH-MASK"),
            (0.80, 0.0499999, "ADMIT"),
            (1.0, 0.05, "ADMIT-WITH-MASK"),
            (1.0, 0.0, "ADMIT"),
        ]
        for kept, hidden, expected in cases:
            checks, decision = self.outcome(kept, hidden)
            self.assertEqual(decision, expected, (kept, hidden))
            self.assertEqual(checks["stopped_at"], "A4" if expected == "REJECT" else None)
            self.assertEqual(len(checks["masks_triggered"]), expected == "ADMIT-WITH-MASK")

    def test_threshold_values_reached_from_seconds(self):
        # 80 of 100 s kept and 5 of 100 s hidden: both sit exactly on their threshold.
        rows = [("C:maj", 5.0, "exact", True), ("C:maj", 75.0, "exact", False)]
        rows.append(("C:maj", 20.0, "missing", False))
        self.assertEqual(a4_status(content_summary(rows), self.cfg["v11"]["thresholds"])[0], "mask")

    def test_other_checks_are_carried_by_hash(self):
        checks, _ = self.outcome(1.0, 0.0)
        self.assertEqual(list(checks["carried_over"]), list(ac.CARRIED))
        self.assertNotIn("A4", checks["carried_over"])
        self.assertTrue(all(c["status"] == "pass" for c in checks["carried_over"].values()))
        self.assertEqual(checks["label_use"], "full maj/min labels")


class GuardTests(unittest.TestCase):
    def test_config_restates_the_v1_thresholds(self):
        cfg = load(CONFIG)
        thresholds, declared = cfg["v11"]["thresholds"], cfg["a4"]
        self.assertEqual(
            (declared["min_exact_plus_superset"], declared["mask_rate"], declared["grid_seconds"]),
            (
                thresholds["A4_min_exact_plus_superset"],
                thresholds["A4_hidden_extension_mask_rate"],
                ac.RESOLUTION,
            ),
        )
        self.assertEqual(declared["sounding_fraction"], thresholds["A4_sounding_fraction"])
        self.assertEqual(declared["skipped_track"], ac.MIXDOWN)
        self.assertEqual(len(cfg["locked"]["protocol_notes"]), 5)

    def test_run_writes_only_its_own_files_once(self):
        cfg = copy.deepcopy(load(CONFIG))
        old = [*cfg["receipts"].values(), cfg["source_checks"], cfg["superseded_A4"]]
        with tempfile.TemporaryDirectory() as folder:
            cfg["layout"]["reports"] = str(Path(folder) / "out")
            cfg["expected_songs"] = 1
            ds = reader(folder, {"0001": dict(PARTS, Demo=DEMO)})
            with (
                mock.patch.object(ac, "require_tagged_checkout", return_value="commit"),
                mock.patch.object(ac, "verify_pins"),
                mock.patch.object(ac, "AAM", return_value=ds),
                mock.patch.object(ac, "measure_all", serial),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                checks = ac.run(cfg)
                self.assertTrue(checks["mechanical_decision"].startswith("ADMIT ("))
                names = sorted(p.name for p in (Path(folder) / "out").iterdir())
                self.assertEqual(names, ["checks.json", "content.json"])
                with self.assertRaises(FileExistsError):
                    ac.run(cfg)
        for pin in old:
            self.assertEqual(lf_sha256(ROOT / pin["path"]), pin["sha256_lf"], pin["path"])

    def test_untagged_checkout_is_refused_before_reading_data(self):
        cfg = copy.deepcopy(load(CONFIG))
        with tempfile.TemporaryDirectory() as folder:
            cfg["layout"]["reports"] = folder
            cfg["tag"] = "exp/no-such-tag"
            with mock.patch.object(ac, "AAM", side_effect=AssertionError("read")):
                with self.assertRaisesRegex(ValueError, "is not the commit"):
                    ac.run(cfg)

    def test_changed_receipt_is_refused(self):
        pin = dict(path=str(CONFIG), sha256_lf="0" * 64)
        cfg = dict(locked=dict(protocol_notes=[]), receipts=dict(A0=pin))
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            ac.verify_pins(dict(cfg, source_checks=pin, superseded_A4=pin))

    def test_stage_and_config_must_match(self):
        folder = ROOT / "configs/auxaudit"
        cases = [("aux-audit-v1.json", "aam-content"), ("aux-audit-v1.2.1.json", "aam-content")]
        cases += [(CONFIG.name, "audit"), (CONFIG.name, "pitch")]
        fake = types.SimpleNamespace(run=mock.Mock(side_effect=AssertionError("ran")))
        for name, stage in cases:
            argv = ["run", "--config", str(folder / name), "--stage", stage]
            with (
                mock.patch("sys.argv", argv),
                mock.patch.dict("sys.modules", {"acr.experiments.auxaudit.aam_content": fake}),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                driver.main()


if __name__ == "__main__":
    unittest.main()
