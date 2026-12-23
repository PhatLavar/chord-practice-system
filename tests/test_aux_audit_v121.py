"""Known-answer tests for the AUX-AUDIT-v1.2.1 note-range rules R1-R6 (no audio)."""

from itertools import product
from pathlib import Path
import unittest

import numpy as np

from acr.data.auxaudit import pitch
from acr.data.auxaudit.labels import chord_set
from acr.experiments.auxaudit import note_range as nr
from acr.experiments.auxaudit import pitch_check as pc
from acr.experiments.auxaudit.common import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v1.2.1.json"
V12 = ROOT / "configs/auxaudit/aux-audit-v1.2.json"


def unit(key, label="C:maj", low=48, high=60, clip_high=None, audio=None, start=0.0, **extra):
    file = key.split("#")[0]
    kind = "progression" if "#" in key else "chord-clip"
    s = pc.segment(key, file, kind, label, label, start, start + 2.0, **extra)
    s.update(low=low, high=high, clip_high=clip_high or high, audio=audio or file)
    s["mode"] = extra.get("mode", "maj-chord")
    return s


class RangeRuleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load(CONFIG)
        self.limits = self.cfg["range"]

    def rules(self, segments):
        kept, excluded = nr.exclude(segments, self.limits)
        return [s["key"] for s in kept], {s["key"]: s["rules"] for s in excluded}

    def test_only_notes_sounding_in_the_span_count(self):
        notes = [(0.0, 2.0, 60), (2.0, 4.0, 118), (3.5, 4.0, 40)]
        first = nr.segment_notes(notes, 0.0, 2.0)
        self.assertEqual((first["low"], first["high"], first["clip_high"]), (60, 60, 118))
        self.assertEqual(nr.segment_notes(notes, 0.0, 2.5)["high"], 118)
        with self.assertRaises(ValueError):
            nr.segment_notes(notes, 5.0, 6.0)

    def test_r1_boundary_is_116(self):
        kept, excluded = self.rules([unit("a", high=116), unit("b", high=117)])
        self.assertEqual((kept, excluded), (["a"], {"b": ["R1"]}))

    def test_r2_drops_the_whole_clip_above_127_only(self):
        segments = [
            unit("p#0", high=100, clip_high=128),
            unit("p#1", high=128, start=2.0),
            unit("q#0", high=100, clip_high=127),
            unit("q#1", high=127, start=2.0),
        ]
        kept, excluded = self.rules(segments)
        self.assertEqual(kept, ["q#0"])
        self.assertEqual(excluded, {"p#0": ["R2"], "p#1": ["R1", "R2"], "q#1": ["R1"]})

    def test_r3_excludes_byte_identical_twins_in_either_order(self):
        segments = [
            unit("twin-first", audio="x", high=110),
            unit("source", audio="x", high=118),
            unit("other-set", "A:min", audio="x", high=110),
            unit("other-span", audio="x", high=110, start=2.0),
            unit("other-audio", audio="y", high=110),
        ]
        kept, excluded = self.rules(segments)
        self.assertEqual(kept, ["other-set", "other-span", "other-audio"])
        self.assertEqual(excluded, {"twin-first": ["R3"], "source": ["R1"]})
        _, rows = nr.exclude(segments, self.limits)
        self.assertEqual(nr.excluded_rows(rows)[0]["twin"], "source")

    def test_r4_rows_name_key_highest_note_and_rule(self):
        _, excluded = nr.exclude([unit("p#0", high=130)], self.limits)
        row = nr.excluded_rows(excluded)[0]
        self.assertEqual((row["key"], row["highest_note"], row["rule"]), ("p#0", 130, "R1+R2"))

    def test_scored_range_check_replaces_the_w2_stop(self):
        nr.require_within([unit("a", low=21, high=116)])
        for bad in (unit("b", low=20), unit("c", high=117)):
            with self.assertRaises(ValueError):
                nr.require_within([bad])

    def test_r5_keeps_files_whose_every_scored_segment_is_within_26_110(self):
        pool = {
            "edge": [unit("edge#0", low=26, high=110)],
            "low": [unit("low#0", low=25)],
            "high": [unit("high#0"), unit("high#1", high=111)],
        }
        self.assertEqual(list(nr.k1_eligible(pool, self.limits)), ["edge"])

    def test_account_attributes_each_segment_once(self):
        segments = [
            unit("p#0", high=128),
            unit("p#1", clip_high=128, start=2.0),
            unit("a", audio="x", high=118),
            unit("b", audio="x"),
            unit("c"),
        ]
        kept, excluded = nr.exclude(segments, self.limits)
        result = nr.account(segments, kept, excluded)
        added = {rule: value["segments"] for rule, value in result["added_by_rule"].items()}
        matched = {rule: value["segments"] for rule, value in result["matched_by_rule"].items()}
        self.assertEqual(added, dict(R1=2, R2=1, R3=1))
        self.assertEqual(matched, dict(R1=2, R2=2, R3=1))
        self.assertEqual(result["excluded"]["segments"] + result["remaining"]["segments"], 5)
        self.assertAlmostEqual(result["remaining_hours"], 2 / 3600, places=6)

    def test_pessimistic_share_counts_excluded_twins_once(self):
        excluded = [unit("a", audio="x"), unit("b", audio="x"), unit("c")]
        result = nr.pessimistic_p1(dict(segments=8, wins=8), excluded)
        self.assertEqual((result["segments"], result["win_share"]), (10, 0.8))
        self.assertFalse(result["gated"])


class EffectTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load(CONFIG)

    def test_p2_loses_a_clip_left_with_one_chord_but_p1_keeps_the_chord(self):
        segments = [
            unit("p#0"),
            unit("p#1", high=118, start=2.0),
            unit("q#0"),
            unit("q#1", start=2.0),
            unit("c", root="C", inversion=0),
        ]
        kept, _, account, pools = pc.apply_range(self.cfg, segments, [("chord", 48, 60)])
        self.assertIn("p#0", [s["key"] for s in kept])
        self.assertEqual((account["p2_pool_before"], account["p2_pool_after"]), (2, 1))
        self.assertEqual(account["p2_clips_lost_by_remaining_scored_chords"], {"1": 1})
        self.assertEqual(list(pools["jazznet"]), ["q"])
        self.assertEqual(list(pools["jazznet-chord-clips"]), ["c"])

    def test_emptied_p3_group_is_always_inconclusive(self):
        segments = [unit("a", root="C", inversion=0), unit("b", root="D", inversion=1, high=118)]
        expected = list(pc.p3_groups(segments))
        kept, _ = nr.exclude(segments, self.cfg["range"])
        for s in kept:
            s["vector"] = np.eye(12)[sorted(chord_set("C:maj"))].mean(axis=0)
        result = pc.p3(kept, expected)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_groups"], ["mode maj-chord inversion 1", "root D"])
        for flags in product((True, False), repeat=4):
            self.assertEqual(pc.a8_outcome(*flags, groups_complete=False), "inconclusive")

    def test_stop_conditions(self):
        good = self.cfg["expected_range_account"]
        pc.require_range_stops(self.cfg, good)
        for change in (
            dict(remaining_hours=0.99),
            dict(p3_groups_before=53),
            dict(k1_pool_sizes={"jazznet": 199, "jazznet-chord-clips": 500}),
            dict(k1_pool_sizes={"jazznet": 500, "jazznet-chord-clips": 199}),
        ):
            with self.assertRaises(ValueError):
                pc.require_range_stops(self.cfg, dict(good, **change))

    def test_r6_lists_the_twins_of_a_flagged_file(self):
        segments = [unit("a", audio="x"), unit("b", audio="x"), unit("c", audio="y")]
        self.assertEqual(pc.twins(["a"], segments), ["a", "b"])
        self.assertEqual(pc.twins([], segments), [])


class IdentityTests(unittest.TestCase):
    def test_v12_config_is_refused_by_every_pitch_stage(self):
        old = load(V12)
        for stage in (pc.run, pc.smoke, pc.count):
            with self.assertRaisesRegex(ValueError, "stopped before its gate"):
                stage(old)

    def test_config_keeps_every_v12_rule(self):
        cfg, old = load(CONFIG), load(V12)
        for name in ("gates", "controls", "seed", "expected_counts", "guitarset", "receipts"):
            self.assertEqual(cfg[name], old[name], name)
        for name, value in old["measurement"].items():
            if name != "note":
                self.assertEqual(cfg["measurement"][name], value, name)
        self.assertEqual(cfg["range"]["R1_highest_note"], pitch.MIDI_RANGE[1])
        self.assertEqual(cfg["tag"], "exp/aux-audit-v1.2.1")
        self.assertEqual(cfg["layout"]["reports_root"], "reports/aux-audit-v1.2.1")
        hashes = [note["sha256"][:8] for note in cfg["locked"]["protocol_notes"]]
        self.assertEqual(hashes, ["6383ee3a", "8c71538e", "b2ce59ee", "5b495405"])

    def test_k1_note_range_stays_inside_the_feature_after_every_shift(self):
        low, high = load(CONFIG)["range"]["K1_note_range"]
        self.assertEqual((low + min(pc.K1_SHIFTS), high + max(pc.K1_SHIFTS)), pitch.MIDI_RANGE)


if __name__ == "__main__":
    unittest.main()
