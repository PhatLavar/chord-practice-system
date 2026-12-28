"""F-RWC-v1: locked numbers, streams, equal count, every verdict row, notes, limits, notebook."""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.evaluation.metrics import frame_timeline
from acr.experiments.f_aux import check, export, run
from acr.experiments.f_aux.protocol import (
    PLAN,
    PLAN_AAM,
    PLAN_LEN,
    PLAN_LEN_V2,
    PLAN_RWC,
    PLAN_V2,
    extra_source,
    load_plan,
)
from acr.experiments.f_aux.score import corpus_scores
from acr.experiments.f_rwc import equal_count, score
from acr.vocabulary import chord_label

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20310110, 20310120, 20310130, 20310140, 20310150, 20310160]
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
NOTE = "174996f3d409db700cc0dce09d0d9033fd79274b331471de81baa690ca6221a7"
# Hashes of all draws, saved by F-AAM-v1's returned Kaggle runs.
OLD_DRAWS = {
    (20300110, "C0"): "5baddaf3f24869e427063a1fa43f1a09dc84077e07ee172e4ff304293dade811",
    (20300110, "C1"): "3e83d43de7e6038d807abbd745531cf1015b9212428e8089ca334ffce5ea0505",
    (20300110, "A"): "96f9f56c0f70c56c892862e7a689cd55c74c1c9d70218922428674ad4d3a2d6e",
    (20300160, "C0"): "af984b8d17ac24b9b57355eb7e4c3b1f91d7ebf482aad88883b5a84e3b6c0d73",
    (20300160, "C1"): "13373008fafad63b8935e0b35edd3e716f80a2cc3c3e79724e7953ad4ce49c1a",
    (20300160, "A"): "ef53971bda9dc2561e1528ad416666baa8201a92a0d6758c566f412b5d3f5981",
}
RETURNED = ROOT / "runs/f-aam-v1-returned/f-aam-v1-results/full"
DEV_CHROMA = ROOT / "data/processed/whole-record-nnls1/full/billboard"


class Config(unittest.TestCase):
    def test_locked_choices(self):
        plan = load_plan(PLAN_RWC)
        self.assertEqual(plan["locked"]["protocol_notes"][0]["sha256"], NOTE)
        self.assertEqual((plan["seeds"], plan["order"]), (SEEDS, ["C0", "C1", "R"]))
        self.assertEqual(plan["tag"], "exp/f-rwc-v1")
        self.assertEqual(len(plan["rwc"]["chroma"]["files"]), 93)
        self.assertFalse(set(plan["rwc"]["chroma"]["files"]) & set(plan["rwc"]["absent"]))
        self.assertEqual(len(plan["rwc"]["excerpts"]["files"]), 10)
        for text in (plan["rights"]["text"], plan["rwc"]["attribution"]):
            self.assertIn("Cho and Bello 2011 from rwc-annotations, CC BY-NC 4.0", text)
        self.assertIn("every student of such a model, is non-commercial", plan["rights"]["text"])
        rule = plan["decision"]
        self.assertEqual((rule["effect"], rule["candidate_seed"]), (2.0, 20310110))

    def test_same_design_as_f_aam(self):
        plan, old = load_plan(PLAN_RWC), load_plan(PLAN_AAM)
        for key in ("training", "normalization", "protected", "tools", "model_config", "caps"):
            self.assertEqual(plan[key], old[key], key)
        for arm, other in (("C0", "C0"), ("C1", "C1"), ("R", "A")):
            self.assertEqual(
                run.settings_for(plan, False, arm), run.settings_for(old, False, other)
            )
        self.assertEqual(plan["decision"]["bootstrap"], old["decision"]["bootstrap"])
        self.assertEqual(plan["decision"]["if_not_adopted"], old["decision"]["if_not_adopted"])

    def test_seeds_share_no_generator(self):
        def used(seeds):
            return {s + offset + i for s in seeds for offset in (0, 1000, 2000) for i in range(3)}

        plans = (PLAN, PLAN_V2, PLAN_LEN, PLAN_LEN_V2, PLAN_AAM)
        self.assertEqual(len(used(SEEDS)), 54)
        self.assertFalse(used(SEEDS) & used([s for p in plans for s in load_plan(p)["seeds"]]))

    def test_locked_numbers_are_enforced(self):
        plan = load_plan(PLAN_RWC)
        cases = [("training", "updates"), ("extra", "source"), ("rights", "arms")]
        cases += [("decision", key) for key in plan["decision"] if key != "primary"]
        free = {"audit_config", "audit", "annotations", "chroma", "labels", "excerpts"}
        cases += [("rwc", key) for key in set(plan["rwc"]) - free - {"attribution"}]
        for section, key in cases:
            changed = copy.deepcopy(plan)
            changed[section][key] = 9.0
            self.refused(changed, key)
        for key in ("seeds", "order", "restart", "caps", "parity"):
            self.refused(dict(plan, **{key: dict(x=1)}), key)

    def refused(self, changed, key):
        with tempfile.TemporaryDirectory() as folder, self.subTest(key=key):
            path = Path(folder) / "plan.json"
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, f"F-RWC-v1.*{key}"):
                load_plan(path)

    def test_the_extra_source_is_a_setting(self):
        found = {p: extra_source(load_plan(p)) for p in (PLAN, PLAN_V2, PLAN_LEN, PLAN_LEN_V2)}
        self.assertEqual(set(found.values()), {None})
        old = dict(arm="A", name="aam", rng_seed_offset=2000)
        self.assertEqual(extra_source(load_plan(PLAN_AAM)), old)
        self.assertEqual(
            extra_source(load_plan(PLAN_RWC)), dict(arm="R", name="rwc", rng_seed_offset=2000)
        )

    def test_the_song_cache_must_be_the_earlier_one(self):
        """The changed hash stops F-RWC-v1; F-AAM-v1 only reported it."""
        x = np.random.default_rng(0).random((9, 24)).astype(np.float32)
        songs = {c: dict(a=dict(x=x)) for c in chroma.CORPORA}
        for path, status in ((PLAN_RWC, "stop"), (PLAN_AAM, "pass")):
            plan = load_plan(path)
            hashes = dict(plan["earlier_song_cache"]["metadata_sha256"])
            for changed, expected in (({}, "pass"), (dict(swd="other"), status)):
                data = dict(train=songs, validation=songs, cache_metadata_sha256=hashes | changed)
                with (
                    mock.patch.object(check, "check_tools"),
                    mock.patch.object(check, "read_json"),
                    mock.patch.object(check, "load_songs", return_value=(data, {})),
                ):
                    self.assertEqual(check.song_check(plan)["status"], expected)


class Streams(unittest.TestCase):
    songs = {c: range(n) for c, n in SONG_WINDOWS.items()}

    def test_f_aam_v1_draws_are_unchanged(self):
        plan = load_plan(PLAN_AAM)
        settings, clips = run.settings_for(plan, False), dict(aam=range(13542))
        for (seed, arm), expected in OLD_DRAWS.items():
            with self.subTest(seed=seed, arm=arm):
                found = run.planned_streams(plan, arm, seed, self.songs, clips, settings)
                self.assertEqual(found["songs"], OLD_DRAWS[seed, "C0"])
                self.assertEqual(found["extra"], None if arm == "C0" else expected)

    def test_c0_and_c1_draw_as_in_f_aam_v1(self):
        old, new = load_plan(PLAN_AAM), load_plan(PLAN_RWC)
        clips = dict(aam=range(13542), rwc=range(2297))
        settings = run.settings_for(new, False)
        for arm in ("C0", "C1"):
            found = [
                run.planned_streams(p, arm, 20300110, self.songs, clips, settings)
                for p in (old, new)
            ]
            self.assertEqual(found[0], found[1])

    def test_rwc_windows(self):
        plan, clips = load_plan(PLAN_RWC), dict(rwc=range(2297))
        sampler = run.extra_sampler(plan, "R", SEEDS[0], self.songs, clips)
        draws = [item for _ in range(8000) for item in sampler.draw(4)]
        self.assertEqual({c for c, _ in draws}, {"rwc"})
        expected = np.random.default_rng(SEEDS[0] + 2000).integers(2297, size=4)
        self.assertEqual([i for _, i in draws[:4]], expected.tolist())
        self.assertAlmostEqual(len(draws) / 2297, 13.9, 1)  # the note's 14 passes


# Equal count on outputs with a known answer --------------------------------------------------

STEP = 0.5
NAMES = equal_count.SYMBOLS


def output(label):
    return NAMES.index(label)


def song(frames):
    """frames: [(best seventh, best other, margin)] -> (`split`, intervals with a tail of 1 s)."""
    first, second, margin = zip(*frames)
    outputs = dict(
        seventh=np.array([output(v) for v in first]),
        other=np.array([output(v) for v in second]),
        margin=np.array(margin, dtype=np.float64),
    )
    times = np.arange(len(frames)) * STEP
    intervals, _ = frame_timeline(
        times, len(frames) * STEP, ["N"] * len(frames), len(frames) * STEP + 1
    )
    return outputs, np.asarray(intervals)


def reference(labels):
    events = [dict(time=i * STEP, duration=STEP, value=v) for i, v in enumerate(labels)]
    return dict(events=events, duration=len(labels) * STEP + 1)


# Nine seconds of timeline in both songs together, 14 frames of 0.5 s and two tails of 1 s.
ONE = song([("C:7", "C:maj", m) for m in (-3.0, -1.0, 0.5, 1.0, 2.0, 4.0, 5.0)])
TWO = song([("A:min7", "A:min", m) for m in (-2.0, 0.25, 1.5, 3.0, 6.0, 7.0, 8.0)])
OUTPUTS, INTERVALS = dict(a=ONE[0], b=TWO[0]), dict(a=ONE[1], b=TWO[1])
FRAME = 100 * STEP / 9


class EqualCount(unittest.TestCase):
    def test_the_36_outputs(self):
        self.assertEqual(int(equal_count.IS_SEVENTH.sum()), 36)
        kinds = {NAMES[i].partition(":")[2] for i in np.flatnonzero(equal_count.IS_SEVENTH)}
        self.assertEqual(kinds, {"7", "min7", "maj7"})

    def test_split_is_the_argmax(self):
        """Adding c to the 36 outputs and taking the largest one gives the same answers."""
        logits = np.random.default_rng(3).normal(size=(500, 170)).astype(np.float32)
        parts = dict(x=equal_count.split(logits))
        self.assertTrue(np.array_equal(equal_count.answers(parts)["x"], logits.argmax(1)))
        for constant in (-0.7, 0.4, 2.0):
            moved = logits.astype(np.float64) + constant * equal_count.IS_SEVENTH
            found = equal_count.answers(parts, constant)["x"]
            self.assertTrue(np.array_equal(found, moved.argmax(1)), constant)

    def test_positive_and_negative_constant(self):
        now = equal_count.seventh_time(equal_count.answers(OUTPUTS), INTERVALS)
        self.assertAlmostEqual(now, 3 * FRAME)  # margins below 0; the tails count in the total
        for frames, low, high in ((5, 0.5, 1.0), (2, -2.0, -1.0), (3, -1.0, 0.25)):
            found = equal_count.find_constant(OUTPUTS, INTERVALS, frames * FRAME)
            with self.subTest(frames=frames):
                self.assertAlmostEqual(found["constant"], (low + high) / 2)
                self.assertAlmostEqual(found["seventh_time"], frames * FRAME)
                self.assertAlmostEqual(found["gap"], 0)
        for target, frames in ((0.0, 0), (100.0, 14), (4.4 * FRAME, 4)):
            found = equal_count.find_constant(OUTPUTS, INTERVALS, target)
            self.assertAlmostEqual(found["seventh_time"], frames * FRAME)

    def test_equal_margins_move_together(self):
        outputs, intervals = song([("C:7", "C:maj", m) for m in (1.0, 1.0, 1.0, 2.0)])
        found = equal_count.find_constant(dict(a=outputs), dict(a=intervals), 100 * 1 / 3)
        self.assertAlmostEqual(found["seventh_time"], 50.0)  # 3 of 4 frames, not 2
        self.assertAlmostEqual(found["gap"], 50 - 100 / 3)

    def test_bad_numbers_are_invalid(self):
        broken = dict(OUTPUTS, a=dict(ONE[0], margin=np.full(7, np.nan)))
        with self.assertRaises(equal_count.Invalid):
            equal_count.find_constant(broken, INTERVALS, 10.0)
        with self.assertRaises(equal_count.Invalid):
            equal_count.find_constant(OUTPUTS, INTERVALS, float("nan"))

    def test_scores(self):
        """Song a is C:7 throughout, song b is A:min; five frames of sevenths time."""
        references = dict(a=reference(["C:7"] * 7), b=reference(["A:min"] * 7))
        expected = {0.0: (2, 6, 7), 0.75: (3, 5, 7), -10.0: (0, 7, 7)}
        for constant, (sevenths, minor, _) in expected.items():
            ids = equal_count.answers(OUTPUTS, constant)
            songs = equal_count.scores_of(ids, INTERVALS, references)
            found = equal_count.pooled(songs)
            with self.subTest(constant=constant):
                self.assertAlmostEqual(found["sevenths"], 100 * sevenths / 7)
                self.assertAlmostEqual(found["recall"]["min"], 100 * minor / 7)
                self.assertAlmostEqual(found["tetrads"], 100 * (sevenths + minor) / 14)
                self.assertAlmostEqual(found["minor_chord"], 100.0)  # A:min7 is right here too
                confusion = found["same_root_confusions"]
                self.assertAlmostEqual(confusion["min written as min7"], 100 * (7 - minor) / 7)
                self.assertAlmostEqual(confusion["7 written as maj"], 100 * (7 - sevenths) / 7)
                self.assertIsNone(confusion["maj written as 7"])

    def test_minor_chord_needs_the_right_root(self):
        outputs, intervals = song(
            [("A:min7", "C:maj", -1), ("D:min7", "A:min", -1), ("C:7", "A:min", 1)]
        )
        refs = dict(a=reference(["A:min", "A:min7", "A:min7"]))
        ids = equal_count.answers(dict(a=outputs))
        found = equal_count.pooled(equal_count.scores_of(ids, dict(a=intervals), refs))
        self.assertAlmostEqual(found["minor_chord"], 100 * 2 / 3)

    def test_the_constants_never_see_the_right_answers(self):
        """The whole comparison of one seed with shuffled references: same constants."""
        plan = load_plan(PLAN_RWC)
        rng = np.random.default_rng(5)
        labels = {rid: [chord_label(v) for v in rng.integers(0, 169, 7)] for rid in "ab"}
        found = []
        for table in (labels, dict(a=labels["b"], b=labels["a"])):
            refs = dict(billboard={rid: reference(v) for rid, v in table.items()})
            found.append(self.compare(plan, refs))
        for part in ("pairs", "curve"):
            first, second = (self.constants(f[part]) for f in found)
            self.assertEqual(first, second)
        self.assertNotEqual(
            found[0]["pairs"]["R-C1"]["scores"], found[1]["pairs"]["R-C1"]["scores"]
        )

    def constants(self, part):
        if "constant" in part:
            return {k: part[k] for k in ("constant", "seventh_time", "gap")}
        return {key: self.constants(value) for key, value in part.items()}

    def compare(self, plan, refs, shift=0.6):
        """R says more sevenths than C1; C1's outputs are R's with a lower seventh side."""
        arms = dict(
            R=OUTPUTS, C1={r: dict(s, margin=s["margin"] + shift) for r, s in OUTPUTS.items()}
        )
        task = dict(plan=plan, folders={a: a for a in arms}, kind="last", pairs=[("R", "C1")])
        task.update(rule=plan["decision"]["equal_count"], curve=(10, 20), smoke=False)

        def saved(folder, kind, songs):
            return equal_count.answers(arms[folder]), INTERVALS

        with (
            mock.patch.object(equal_count, "development_songs"),
            mock.patch.object(equal_count, "read_json", return_value=refs),
            mock.patch.object(equal_count, "saved", saved),
            mock.patch.object(equal_count, "load_model", lambda folder, kind: folder),
            mock.patch.object(equal_count, "replay", lambda folder, songs: arms[folder]),
        ):
            return equal_count.seed_scores(task)

    def test_a_shifted_model_gains_nothing(self):
        """Saying 'seventh' more often is no gain: at equal count both arms are the same."""
        plan = load_plan(PLAN_RWC)
        refs = dict(billboard=dict(a=reference(["C:7"] * 7), b=reference(["A:min"] * 7)))
        for shift, sign in ((0.6, 1), (-0.6, -1)):
            found = self.compare(plan, refs, shift)
            raw = found["raw"]["R"]["scores"]["sevenths"] - found["raw"]["C1"]["scores"]["sevenths"]
            pair = found["pairs"]["R-C1"]
            with self.subTest(shift=shift):
                self.assertGreaterEqual(sign * raw, 0)
                self.assertGreater(sign * pair["constant"], 0)
                self.assertEqual(pair["scores"], found["raw"]["R"]["scores"])

    def test_unreachable_count_is_invalid(self):
        plan = load_plan(PLAN_RWC)
        refs = dict(billboard=dict(a=reference(["C:7"] * 7), b=reference(["A:min"] * 7)))
        flat = {r: dict(s, margin=np.full(7, 1.0)) for r, s in OUTPUTS.items()}
        original = equal_count.find_constant

        def search(outputs, intervals, target):
            return original(flat, intervals, target)

        with mock.patch.object(equal_count, "find_constant", search):
            with self.assertRaisesRegex(equal_count.Invalid, "cannot say as much seventh time"):
                self.compare(plan, refs)

    def test_replay_must_give_the_saved_predictions(self):
        ids = equal_count.answers(OUTPUTS)
        self.assertEqual(equal_count.same_answers(OUTPUTS, ids, 0.01)["different_frames"], 0)
        ids["a"] = ids["a"].copy()
        ids["a"][3] = output("G:maj")
        with self.assertRaisesRegex(equal_count.Invalid, "changes 1 of 14 saved frames"):
            equal_count.same_answers(OUTPUTS, ids, 0.01)
        self.assertEqual(equal_count.same_answers(OUTPUTS, ids)["different_frames"], 1)

    def test_only_billboard_dev_is_opened(self):
        plan = load_plan(PLAN_RWC)
        with (
            mock.patch.object(chroma, "roster", lambda c, _: {"0004": "test", "x": "validation"}),
            mock.patch.object(equal_count, "refuse_protected", side_effect=ValueError) as refused,
        ):
            with self.assertRaises(ValueError):
                equal_count.development_songs(plan)
        self.assertEqual(refused.call_args.args[1], dict(billboard=dict(x="validation")))


# Verdict -------------------------------------------------------------------------------------

BASE = dict(tetrads=50.0, guitarset=27.0, swd=57.0, maj=77.0, min=56.0, dominant=28.0)
BASE |= dict(sevenths_time=19.0, N=58.0, min7=14.0, false_N=1.5, selected_tetrads=49.0)
BASE |= dict(predicted_sevenths=12.0, minor_chord=64.0)


def rows(r=(), c1=()):
    """Six equal seeds; `r` and `c1` are changes against C0."""
    result = {}
    for seed in SEEDS:
        arms = dict(C0=dict(BASE), C1=dict(BASE), R=dict(BASE))
        for arm, changes in (("R", dict(r)), ("C1", dict(c1))):
            for key, change in changes.items():
                arms[arm][key] += change
        result[seed] = arms
    return result


def equal(first=2.0, base=2.0, extra=0.0, interval=(0.1, 4.0)):
    values = {"R-C1": first, "R-C0": base, "C1-C0": extra}
    return {
        name: dict(sevenths=dict(mean=value, per_seed=[value] * 6), song_interval_95=list(interval))
        for name, value in values.items()
    }


class Verdict(unittest.TestCase):
    rule = load_plan(PLAN_RWC)["decision"]

    def decide(self, r=(), c1=(), selected=0.0, few=2.0, **changes):
        few = dict(songs=[], change=dict(mean=few))
        return score.decide(rows(r, c1), equal(**changes), equal(first=selected), few, self.rule)

    def test_verdict_table(self):
        cases = (
            # Exact limits pass everywhere.
            ("RWC HELPS", {}),
            ("RWC HELPS", dict(r=dict(tetrads=3.0), c1=dict(tetrads=3.0))),
            ("RWC HURTS", dict(r=dict(tetrads=-1.0))),
            ("RWC HURTS", dict(first=-2.0)),
            ("RWC HURTS", dict(first=5.0, c1=dict(tetrads=1.0))),
            ("NO USEFUL GAIN", dict(first=-1.75, r=dict(tetrads=-0.75))),
            ("NO USEFUL GAIN", dict(first=1.75)),
            ("NO USEFUL GAIN", dict(first=1.75, r=dict(dominant=-9))),
            ("NOT ADOPTED: LIMIT", dict(r=dict(swd=-1.25))),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(interval=(0.0, 4.0))),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(base=1.75)),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(r=dict(tetrads=-0.25))),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(c1=dict(tetrads=0.25))),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(selected=-0.25)),
            # A failed check comes before a failed limit.
            ("NOT ADOPTED: CHECKS DISAGREE", dict(base=1.75, r=dict(swd=-2.0))),
        )
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                self.assertEqual(self.decide(**changes)["verdict"], expected)
        self.assertEqual({v for v, _ in cases}, set(score.ACTIONS))

    def test_reasons(self):
        found = self.decide(interval=(0.0, 4.0), base=0.0, selected=-1.0, r=dict(tetrads=-0.5))
        self.assertEqual(found["reason"], "failed: E2, E3, E4, E5")
        for high, text in ((2.0, "still reaches +2"), (1.99, "does not reach +2")):
            found = self.decide(first=1.0, interval=(0.1, high))
            self.assertIn(text, found["reason"])

    def test_every_limit(self):
        """Exactly the limit passes, a little more fails; a change to the good side never fails."""
        expected = dict(guitarset=1.0, swd=1.0, maj=3.0, min=5.0, N=3.0, false_N=1.0, min7=2.0)
        expected |= dict(sevenths_time=2.5, dominant=5.0, minor_chord=3.0)
        self.assertEqual(self.rule["limits"], expected)
        self.assertEqual(set(self.rule["luck_percent"]), set(expected))
        for key, limit in expected.items():
            sign = 1 if key == "false_N" else -1
            with self.subTest(key=key):
                for change in (sign * limit, -sign * 9):
                    self.assertEqual(self.decide(r={key: change})["verdict"], "RWC HELPS")
                found = self.decide(r={key: sign * (limit + 0.25)})
                self.assertEqual(found["verdict"], "NOT ADOPTED: LIMIT")
                self.assertEqual(found["limits_beyond"], [key])
                self.assertIn(f"by luck in {self.rule['luck_percent'][key]:g}%", found["reason"])

    def test_speaking_up_less_is_not_harm(self):
        quiet = dict(min7=-3, dominant=-6)
        self.assertIsNone(self.decide(r=quiet)["wording"])  # as many sevenths as C0
        self.assertIsNone(self.decide(r=dict(predicted_sevenths=-1))["wording"])
        self.assertIsNone(self.decide(r=dict(predicted_sevenths=-1, swd=-2))["wording"])
        found = self.decide(r=dict(quiet, predicted_sevenths=-1))
        self.assertIn("speaks up less", found["wording"])
        self.assertEqual(found["verdict"], "NOT ADOPTED: LIMIT")

    def test_notes_never_change_the_verdict(self):
        self.assertEqual(self.decide()["notes"], [])
        cases = (
            ("More sevenths, not better ones", dict(first=1.0, r=dict(sevenths_time=3.0))),
            ("Extra training, not RWC", dict(extra=2.0)),
            ("Overall gain too", dict(r=dict(tetrads=1.0))),
            ("Few songs", dict(few=1.99)),
        )
        for note, changes in cases:
            with self.subTest(note=note):
                found = self.decide(**changes)
                self.assertEqual(found["notes"], [note])
                expected = "NO USEFUL GAIN" if "first" in changes else "RWC HELPS"
                self.assertEqual(found["verdict"], expected)
        for changes in (
            dict(first=2.0, r=dict(sevenths_time=3.0)),  # E1 holds
            dict(first=1.0, r=dict(sevenths_time=2.99)),
            dict(extra=1.99),
            dict(r=dict(tetrads=1.0), c1=dict(tetrads=0.25)),
            dict(first=1.0, few=0.5),  # E1 did not hold with all songs either
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.decide(**changes)["notes"], [])

    def test_summary_and_top_songs(self):
        """Song a holds most seventh time and all of the gain."""

        def row(a, b):
            songs = dict(a=[a, 100.0], b=[b, 20.0], c=[5.0, 10.0])
            return dict(
                scores=dict(sevenths=100 * (a + b + 5) / 130, tetrads=50.0, minor_chord=60.0),
                songs=songs,
            )

        found = {}
        for index, seed in enumerate(SEEDS):
            for kind in score.KINDS:
                moved = dict(row(20.0, 10.0), constant=-0.1, seventh_time=9.0, gap=0.0)
                moved["target_seventh_time"] = 9.0
                found[seed, kind] = dict(raw=dict(R=row(32.0 + index, 10.0)), pairs={"R-C1": moved})
        table = score.equal_summary(found, "last", [("R", "C1")], self.rule["bootstrap"])["R-C1"]
        self.assertAlmostEqual(table["sevenths"]["per_seed"][0], 1200 / 130)
        self.assertEqual(table["per_seed"][str(SEEDS[0])]["constant"], -0.1)
        self.assertGreater(table["song_interval_95"][1], 9)
        few = score.without_top_songs(found, ("R", "C1"), 1)
        self.assertEqual((few["songs"], few["change"]["mean"]), (["a"], 0.0))

    def test_model_for_the_next_step(self):
        plan = load_plan(PLAN_RWC)
        with tempfile.TemporaryDirectory() as folder:
            folders = {(SEEDS[0], "R"): Path(folder)}
            write_json(Path(folder) / "summary.json", dict(last_state_sha256="z"))
            chosen = score.next_model(plan, folders, "RWC HELPS", "R", score.HELPS)
            self.assertEqual((chosen["arm"], chosen["seed"]), ("R", 20310110))
            self.assertEqual(chosen["last_state_sha256"], "z")
            for verdict in {None, *score.ACTIONS} - {"RWC HELPS"}:
                chosen = score.next_model(plan, folders, verdict, "R", score.HELPS)
                self.assertEqual(chosen, plan["decision"]["if_not_adopted"])


# F-AAM-v1's returned runs --------------------------------------------------------------------


def old_folders(arms=("C0", "C1", "A")):
    seeds = load_plan(PLAN_AAM)["seeds"]
    return {(seed, arm): RETURNED / f"{seed}/{arm}" for seed in seeds for arm in arms}


@unittest.skipUnless(RETURNED.is_dir(), "needs the local returned F-AAM-v1 runs")
class ReturnedRuns(unittest.TestCase):
    committed = read_json(ROOT / "reports/teachers/f-aam-v1/verdict.json")["verdict_numbers"]

    def test_committed_raw_numbers(self):
        """The equal-count scorer's own seconds against F-AAM-v1's committed verdict numbers."""
        minor = {}
        for (seed, arm), folder in old_folders().items():
            part = folder / "last/billboard"
            songs = {path.stem for path in part.glob("*.npz")}
            ids, intervals = {}, {}
            for rid in songs:
                with np.load(part / (rid + ".npz")) as data:
                    ids[rid] = data["btc_prediction"]
                intervals[rid], _ = equal_count.read_lab((part / (rid + ".lab")).read_bytes())
            refs = read_json(folder / "references.json")["billboard"]
            found = equal_count.pooled(equal_count.scores_of(ids, intervals, refs))
            wanted = self.committed[str(seed)][arm]
            with self.subTest(seed=seed, arm=arm):
                said = equal_count.seventh_time(ids, intervals)
                self.assertAlmostEqual(said, wanted["predicted_sevenths"], 6)
                self.assertAlmostEqual(found["tetrads"], wanted["tetrads"], 6)
                self.assertAlmostEqual(found["sevenths"], wanted["sevenths_time"], 6)
                for own, usual in (("7", "dominant"), ("maj", "maj"), ("min7", "min7")):
                    self.assertAlmostEqual(found["recall"][own], wanted[usual], 6)
            minor.setdefault(arm, []).append(found["minor_chord"])
        means = {arm: round(float(np.mean(values)), 2) for arm, values in minor.items()}
        self.assertEqual(means, dict(C0=64.70, C1=64.71, A=67.75))

    def test_own_metric_equals_the_usual_scorer(self):
        folder = RETURNED / "20300110/C0"
        refs = read_json(folder / "references.json")["billboard"]
        usual = corpus_scores(folder / "last/billboard", refs)
        self.assertAlmostEqual(
            usual["seventh_chords_tetrads"], self.committed["20300110"]["C0"]["sevenths_time"], 9
        )

    @unittest.skipUnless(DEV_CHROMA.is_dir(), "needs the local Billboard dev chroma")
    def test_replay_of_one_checkpoint(self):
        plan = load_plan(PLAN_RWC)
        folder = RETURNED / "20300110/C1"
        songs = equal_count.development_songs(plan)
        self.assertEqual(len(songs), 110)
        ids, _ = equal_count.saved(folder, "last", songs)
        some = dict(sorted(songs.items())[:4])
        outputs = equal_count.replay(equal_count.load_model(folder, "last"), some)
        again = equal_count.answers(outputs)
        frames = sum(int((again[rid] != ids[rid]).sum()) for rid in some)
        self.assertLessEqual(frames, 1)
        songs[next(iter(some))] = dict(next(iter(some.values())), y=np.zeros(3))
        with self.assertRaisesRegex(equal_count.Invalid, "other frames than the local cache"):
            equal_count.saved(folder, "last", songs)
        with (
            mock.patch.object(equal_count, "CHECKPOINTS", dict(last="best.pt")),
            self.assertRaisesRegex(equal_count.Invalid, "is not the last checkpoint"),
        ):
            equal_count.load_model(folder, "last")

    @unittest.skipUnless(
        DEV_CHROMA.is_dir() and os.environ.get("ACR_FULL_REPLAY") == "1",
        "18 replays, about 10 minutes with 6 processes: set ACR_FULL_REPLAY=1",
    )
    def test_equal_count_of_section_11(self):
        contrasts = (("A", "C1"), ("A", "C0"), ("C1", "C0"))
        plan, rule = load_plan(PLAN_AAM), load_plan(PLAN_RWC)["decision"]["equal_count"]
        found = score.equal_counts(plan, old_folders(), rule, contrasts, ("last",), workers=6)
        spec = plan["decision"]["bootstrap"]
        table = score.equal_summary(found, "last", contrasts, spec)
        for name, values in SECTION_11.items():
            row = table[name]
            numbers = [row["sevenths"]["mean"], row["sevenths"]["sd"], row["tetrads"]["mean"]]
            self.assertEqual([round(v, 2) for v in numbers], values[:3])
            # The note's intervals came from other random draws of the same songs.
            np.testing.assert_allclose(row["song_interval_95"], values[3:], atol=0.05)
        different = [
            arm["different_frames"] for seed in found.values() for arm in seed["replay"].values()
        ]
        self.assertEqual((len(different), sum(different)), (18, 2))


# Mean, paired spread, overall Tetrads at equal count, song interval (the note's section 11).
SECTION_11 = {
    "C1-C0": [1.29, 0.86, 0.18, 0.42, 2.24],
    "A-C1": [-0.25, 0.97, 0.31, -2.18, 1.50],
    "A-C0": [0.80, 0.89, 0.42, -0.79, 2.28],
}


class Notebook(unittest.TestCase):
    path = ROOT / "notebooks/teachers/t07_f_rwc.ipynb"

    def cells(self, path=None):
        return json.loads((path or self.path).read_text(encoding="utf-8"))["cells"]

    def test_text_and_order(self):
        cells, plan = self.cells(), load_plan(PLAN_RWC)
        text = ["".join(cell["source"]) for cell in cells]
        self.assertIn(f'REVISION = "{plan["tag"]}"', text[1])
        for part in (plan["rwc"]["attribution"], plan["rwc"]["excerpts"]["attribution"]):
            self.assertIn(part, text[0])
        self.assertIn("**Keep that dataset PRIVATE**", text[0])
        self.assertIn("every student of such a model, is non-commercial", text[0])
        self.assertIn('"test_f_rwc*.py"', text[1])
        whole = "\n".join(text)
        for word in ("parity", "input-check.json", "no_new_seed_after_session_seconds"):
            self.assertIn(word, whole)
        self.assertLess(whole.index("parity.json"), whole.index('"--device", "cuda"'))
        for cell in cells:
            self.assertFalse(cell.get("outputs"))
        for word in ("PLAN_AAM", "f_aam", "f-aam", "20300"):
            self.assertNotIn(word, whole)

    def test_same_shape_as_t06(self):
        old = self.cells(ROOT / "notebooks/teachers/t06_f_aam.ipynb")
        new = self.cells()
        self.assertEqual([c["cell_type"] for c in new], [c["cell_type"] for c in old])
        for index in (7,):
            self.assertEqual(new[index]["source"], old[index]["source"])

    def test_results_archive_holds_this_study(self):
        sources = export.STUDY_SOURCES["f-rwc-v1"]
        self.assertIn("notebooks/teachers/t07_f_rwc.ipynb", sources)
        self.assertFalse(any("aux" in Path(p).parts for p in sources))


if __name__ == "__main__":
    unittest.main()
