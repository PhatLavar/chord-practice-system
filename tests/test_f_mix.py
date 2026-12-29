"""F-MIX-v1: locked numbers, draws, pairing, hours, both decision steps, reports, notebook."""

from collections import Counter
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from acr.common.io import read_json, write_json
from acr.data.clip_cache import FRAME_SECONDS
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux import check, export, run, toy
from acr.experiments.f_aux.protocol import (
    ARMS_MIX,
    PLAN_AAM,
    PLAN_MIX,
    PLAN_RWC,
    load_plan,
    source_inputs,
)
from acr.experiments.f_aux.score import SHARED, pairing_problems
from acr.experiments.f_mix import score
from acr.experiments.f_mix.draws import PieceSampler, piece_of
from acr.experiments.f_rwc import equal_count
from acr.experiments.f_rwc import score as rwc_score
from acr.vocabulary import QUALITIES

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20320110, 20320120, 20320130, 20320140, 20320150, 20320160]
NOTE = "877a5554dfe2b2c7a16aaf3f838882eee9306a18fabf3474146d9c596a44a946"
AUTHORS = ("Johannes Zeitler", "Christof Weiß", "Vlora Arifi-Müller", "Meinard Müller")
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
# Hashes of all draws, saved by the returned Kaggle runs of F-AAM-v1 and F-RWC-v1.
AAM_DRAWS = dict(
    songs="5baddaf3f24869e427063a1fa43f1a09dc84077e07ee172e4ff304293dade811",
    C1="3e83d43de7e6038d807abbd745531cf1015b9212428e8089ca334ffce5ea0505",
    A="96f9f56c0f70c56c892862e7a689cd55c74c1c9d70218922428674ad4d3a2d6e",
)
RWC_DRAWS = dict(
    songs="870d4ab166abb46046132af62178a0b7c6349b80221fc2b3d87874f73b0652de",
    C1="aef656d91a2344b1808db426dea8dac221cc8f3ed104eb329207c507dc501e09",
    R="db9d161fd957cb86f40c19f1f9f338a602963db9fcafd2b9fe4fcd29ede97836",
)
RETURNED = ROOT / "runs/f-rwc-v1-returned/f-rwc-v1-results/full"
COMMITTED = ROOT / "reports/teachers/f-rwc-v1/verdict.json"
SONG_CACHE = ROOT / "data/processed/whole-record-nnls1/full"


def bpsd_like(works=5, versions=4):
    """Window lists of works with 10, 20, 30 ... windows per version; the last work lacks one."""
    windows = []
    for work in range(works):
        for version in range(versions - (work == works - 1)):
            windows += [(f"w{work}_{version}", 108 * i) for i in range(10 * (work + 1))]
    return windows


class Pool(list):
    """What the samplers need of a `Windows`."""

    def __init__(self, windows):
        super().__init__(windows)
        self.windows = windows


class Config(unittest.TestCase):
    def test_locked_choices(self):
        plan = load_plan(PLAN_MIX)
        self.assertEqual(plan["locked"]["protocol_notes"][0]["sha256"], NOTE)
        self.assertEqual((plan["seeds"], plan["order"]), (SEEDS, ["C0", "R", "RB"]))
        self.assertEqual(plan["tag"], "exp/f-mix-v1")
        extra = plan["extra"]
        self.assertEqual((extra["song_weight"], extra["extra_weight"]), (16 / 24, 8 / 24))
        for arm in ("R", "RB"):
            self.assertEqual(sum(p["windows"] for p in extra["streams"][arm]), 8)
            self.assertEqual(extra["streams"][arm][0], extra["streams"]["R"][0])
        files = plan["bpsd"]["chroma"]["files"]
        self.assertEqual((len(files), len(set(map(piece_of, files)))), (124, 32))
        self.assertFalse(set(files) & set(plan["bpsd"]["absent"]))
        rule = plan["decision"]
        self.assertEqual((rule["base"]["effect"], rule["added"]["effect"]), (2.0, 1.0))
        self.assertEqual(rule["candidate_seed"], SEEDS[0])
        self.assertTrue(plan["implementer_readings"])

    def test_same_as_f_rwc_v1_apart_from_the_data(self):
        plan, old = load_plan(PLAN_MIX), load_plan(PLAN_RWC)
        for key in ("training", "normalization", "protected", "tools", "caps", "parity"):
            self.assertEqual(plan[key], old[key], key)
        for key in ("limits", "equal_count", "bootstrap", "if_not_adopted"):
            self.assertEqual(plan["decision"][key], old["decision"][key], key)
        hashes = "metadata_sha256"
        self.assertEqual(plan["earlier_song_cache"][hashes], old["earlier_song_cache"][hashes])
        self.assertTrue(plan["earlier_song_cache"]["required"])

    def test_changed_numbers_are_refused(self):
        plan = load_plan(PLAN_MIX)
        cases = [("extra", key) for key in plan["extra"]]
        cases += [("decision", key) for key in plan["decision"] if key != "primary"]
        free = {"audit_config", "audit", "archive", "chroma", "labels", "attribution"}
        cases += [("bpsd", key) for key in set(plan["bpsd"]) - free]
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
            with self.assertRaisesRegex(ValueError, f"F-MIX-v1.*{key}"):
                load_plan(path)

    def test_each_dataset_has_its_own_pins(self):
        plan, old = load_plan(PLAN_MIX), load_plan(PLAN_RWC)
        found = source_inputs(plan, "x/cache")
        self.assertEqual(list(found), ["rwc", "bpsd"])
        self.assertEqual(found["rwc"], (old, Path("x/cache/rwc")))
        self.assertEqual(found["bpsd"][0]["inputs"], plan["inputs"])
        self.assertEqual(found["bpsd"][1], Path("x/cache/bpsd"))
        self.assertEqual(source_inputs(old, "x"), dict(rwc=(old, "x")))
        self.assertEqual(source_inputs(load_plan(ROOT / "configs/teachers/f-len-v1.json")), {})

    def test_rights(self):
        plan = load_plan(PLAN_MIX)
        self.assertIsNone(run.rights_text(plan, "C0"))
        first, second = (run.rights_text(plan, arm) for arm in ("R", "RB"))
        self.assertEqual(first, run.rights_text(load_plan(PLAN_RWC), "R"))
        self.assertTrue(second.startswith(first.strip()))
        self.assertNotIn("Beethoven", first)
        for part in (*AUTHORS, "25488518", "10.5334/tismir.196", "CC BY 3.0", "`maj7` ignored"):
            self.assertIn(part, second)
            self.assertIn(part, plan["bpsd"]["attribution"])


class Draws(unittest.TestCase):
    def test_same_picks_as_the_dry_run(self):
        """The order of random calls of the pre-lock script, written out once more."""
        windows, total = bpsd_like(), 400
        sampler = PieceSampler("bpsd", windows, 7, total)
        own = {}
        for index, (rid, _) in enumerate(windows):
            own.setdefault(rid[:2], []).append(index)
        lengths = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(sampler.lengths.tolist(), lengths.tolist())  # three versions or four
        rng = np.random.default_rng(7)
        works = rng.choice(5, size=total, p=lengths / lengths.sum())
        expected = [own[f"w{k}"][rng.integers(len(own[f"w{k}"]))] for k in works]
        found = [item for _ in range(100) for item in sampler.draw(4)]
        self.assertEqual(found, [("bpsd", index) for index in expected])
        with self.assertRaisesRegex(ValueError, "More windows drawn"):
            sampler.draw(4)

    def test_shares_follow_length_not_versions(self):
        windows, total = bpsd_like(), 60_000
        picks = [i for _, i in PieceSampler("bpsd", windows, 1, total).draw(total)]
        by_work = Counter(windows[i][0][:2] for i in picks)
        for work in range(5):
            self.assertAlmostEqual(by_work[f"w{work}"] / total, (work + 1) / 15, delta=0.01)
        versions = Counter(windows[i][0] for i in picks)
        self.assertEqual(len(versions), 19)
        self.assertAlmostEqual(versions["w4_0"] / by_work["w4"], 1 / 3, delta=0.02)
        self.assertAlmostEqual(versions["w0_0"] / by_work["w0"], 1 / 4, delta=0.03)

    def streams(self, plan, arm, seed, clips):
        songs = {c: range(n) for c, n in SONG_WINDOWS.items()}
        return run.planned_streams(plan, arm, seed, songs, clips, run.settings_for(plan, False))

    def test_old_studies_draw_as_before(self):
        clips = dict(aam=range(13542), rwc=range(2297))
        for path, seed, saved in (
            (PLAN_AAM, 20300110, AAM_DRAWS),
            (PLAN_RWC, 20310110, RWC_DRAWS),
        ):
            for arm in load_plan(path)["order"]:
                expected = dict(songs=saved["songs"], extra=saved.get(arm))
                with self.subTest(seed=seed, arm=arm):
                    self.assertEqual(self.streams(load_plan(path), arm, seed, clips), expected)

    def test_r_joins_f_rwc_v1s_two_arms(self):
        """At an old seed, R's two sources are the saved draws of F-RWC-v1's R and C1."""
        plan, clips = load_plan(PLAN_MIX), dict(rwc=range(2297), bpsd=Pool(bpsd_like()))
        base, first, second = (self.streams(plan, arm, 20310110, clips) for arm in ARMS_MIX)
        self.assertEqual(base, dict(songs=RWC_DRAWS["songs"], extra=None))
        self.assertEqual(first["extra"], dict(rwc=RWC_DRAWS["R"], replay=RWC_DRAWS["C1"]))
        self.assertEqual((first["songs"], second["songs"]), (base["songs"],) * 2)
        self.assertEqual(second["extra"]["rwc"], RWC_DRAWS["R"])
        self.assertEqual(set(second["extra"]), {"rwc", "bpsd"})

    def test_one_pass_of_eight_windows(self):
        plan, songs = load_plan(PLAN_MIX), toy.songs()["train"]
        songs = {c: run.Windows(part, 108, 0) for c, part in songs.items()}
        clips = toy.dataset("rwc") | toy.dataset("bpsd")
        settings = run.settings_for(plan, True)
        self.assertEqual(settings["extra_windows"], 8)
        batches = {}
        for arm in ("R", "RB"):
            stream = run.open_extra(plan, arm, SEEDS[0], songs, clips, settings)
            batches[arm] = [stream.batch(8) for _ in range(settings["updates"])]
            self.assertEqual(batches[arm][0][0].shape, (8, 24, 108))
            self.assertEqual(
                stream.digest(),
                run.planned_streams(plan, arm, SEEDS[0], songs, clips, settings)["extra"],
            )
            found = {c: row["windows"] for c, row in stream.exposure().items()}
            other = dict(guitarset=4, swd=4, billboard=8) if arm == "R" else dict(bpsd=16)
            self.assertEqual(found, dict(rwc=16, **other))
            with self.assertRaisesRegex(ValueError, "do not fill"):
                stream.batch(4)
        for (x, _), (x2, _) in zip(batches["R"], batches["RB"]):
            self.assertTrue(torch.equal(x[:4], x2[:4]))
            self.assertFalse(torch.equal(x[4:], x2[4:]))
        self.assertIsNone(run.open_extra(plan, "C0", SEEDS[0], songs, clips, settings))

    def test_pairing_of_each_source(self):
        """R and RB need the same RWC draws; BPSD and the replayed songs have no partner."""

        def record(arm, extra):
            identity = dict.fromkeys(("seed", "arm", *SHARED), 0)
            identity.update(seed=1, arm=arm)
            streams = dict(songs="s", extra=extra)
            return dict(
                status="complete", identity=identity, initial_state_sha256="w", streams=streams
            )

        records = {
            (1, "C0"): record("C0", None),
            (1, "R"): record("R", dict(rwc="a", replay="b")),
            (1, "RB"): record("RB", dict(rwc="a", bpsd="c")),
        }
        self.assertEqual(pairing_problems(records), [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "1/R/run.json"
            path.parent.mkdir(parents=True)
            write_json(path, records[1, "R"])
            streams = records[1, "RB"]["streams"]
            run.check_pairing(folder, 1, "RB", "w", streams, ARMS_MIX)
            streams["extra"]["rwc"] = "other"
            with self.assertRaisesRegex(ValueError, "rwc draws differ from arm R of seed 1"):
                run.check_pairing(folder, 1, "RB", "w", streams, ARMS_MIX)
        self.assertEqual(pairing_problems(records), ["1: rwc draws differ between R and RB"])


def local_cache():
    """The BPSD cache of the data stage, or of its trial."""
    for root in ("data/processed/f-mix-v1", "runs/f-mix-v1-trial/work"):
        if (ROOT / root / "cache/bpsd/metadata.json").is_file():
            return ROOT / root / "cache"
    return None


@unittest.skipUnless(local_cache() and SONG_CACHE.is_dir(), "needs the local caches")
class Hours(unittest.TestCase):
    def test_hours_of_section_5(self):
        """Hours drawn per run, mean of the six seeds, from the runner's own samplers."""
        plan, cache = load_plan(PLAN_MIX), local_cache()
        songs = {
            c: run.Windows(part, 108, 0) for c, part in check.load_songs(plan)[0]["train"].items()
        }
        self.assertEqual({c: len(pool) for c, pool in songs.items()}, SONG_WINDOWS)
        clips = {
            name: run.Windows(inputs.read_cache(cache / name, name)[0], 108, 0)
            for name in ("rwc", "bpsd")
        }
        tables = {name: self.table(pool) for name, pool in (songs | clips).items()}
        found, plays = {}, None
        for seed in SEEDS:
            samplers = dict(base=(run.song_sampler(plan, seed, songs), None, 16))
            for arm in ("R", "RB"):
                samplers |= run.joined_samplers(plan, arm, seed, songs, clips, 8000)
            for name, (sampler, _, count) in samplers.items():
                draws = Counter(item for _ in range(8000) for item in sampler.draw(count))
                hours = sum(n * tables[c][i] for (c, i), n in draws.items())
                found.setdefault(name, []).append(hours)
            if plays is None:
                plays = self.plays(samplers["bpsd"][0], clips["bpsd"])
        mean = {name: np.mean(values, axis=0) for name, values in found.items()}
        expected = dict(
            base=[37.95, 18.2, 9.1, 7.93, 297.33],
            rwc=[6.44, 12.0, 6.23, 1.62, 83.97],
            replay=[9.52, 4.57, 2.3, 2.0, 74.33],
            bpsd=[24.15, 1.36, 0, 0, 86.73],
        )
        for name, values in expected.items():
            np.testing.assert_allclose(mean[name], values, atol=0.0051, err_msg=name)
        first = mean["base"] + mean["rwc"] + mean["replay"]
        second = mean["base"] + mean["rwc"] + mean["bpsd"]
        change = (100 * (second / first - 1)).round(1)
        self.assertEqual(change.tolist(), [27.1, -9.2, -13.1, -17.3, 2.7])
        self.assertEqual([round(v, 1) for v in plays], [23.0, 26.3])

    def table(self, pool):
        """Hours of 7, min7, maj7, N and all labels in every window."""
        y = np.stack([pool[i][1].numpy() for i in range(len(pool))])
        kind = np.where(y > 0, (y - 1) % len(QUALITIES), -1)
        columns = [kind == QUALITIES.index(q) for q in ("7", "min7", "maj7")]
        return np.stack([c.sum(1) for c in (*columns, y == 0, y >= 0)], 1) * FRAME_SECONDS / 3600

    def plays(self, sampler, pool):
        drawn = Counter(piece_of(pool.windows[i][0]) for i in sampler.picks)
        times = [drawn[p] / length for p, length in zip(sampler.pieces, sampler.lengths)]
        return min(times), max(times)


# Verdict -------------------------------------------------------------------------------------

BASE = dict(tetrads=50.0, guitarset=27.0, swd=57.0, maj=77.0, min=56.0, dominant=28.0)
BASE |= dict(sevenths_time=19.0, N=58.0, min7=14.0, false_N=1.5, selected_tetrads=49.0)
BASE |= dict(predicted_sevenths=12.0, minor_chord=64.0)
LIMITS = dict(guitarset=1.0, swd=1.0, maj=3.0, min=5.0, N=3.0, false_N=1.0, min7=2.0)
LIMITS |= dict(sevenths_time=2.5, dominant=5.0, minor_chord=3.0)
NOTHING, RWC, BOTH = score.NOTHING, score.RWC, score.BOTH


def rows(r=(), rb=()):
    """Six equal seeds; `r` and `rb` are the changes of both arms against C0."""
    result = {}
    for seed in SEEDS:
        arms = {arm: dict(BASE) for arm in ARMS_MIX}
        for arm, changes in (("R", dict(r)), ("RB", dict(rb))):
            for key, change in changes.items():
                arms[arm][key] += change
        result[seed] = arms
    return result


def equal(added=1.0, r=2.0, rb=2.0, lows=(), interval=(0.1, 2.0)):
    values = {"RB-R": added, "R-C0": r, "RB-C0": rb}
    lows = dict(lows)
    return {
        name: dict(
            sevenths=dict(mean=value, per_seed=[value] * 6),
            song_interval_95=[lows.get(name, interval[0]), interval[1]],
        )
        for name, value in values.items()
    }


class Verdict(unittest.TestCase):
    rule = load_plan(PLAN_MIX)["decision"]

    def decide(self, r=(), rb=(), selected=0.0, few=1.0, gain_r=2.0, gain_rb=2.0, **changes):
        few = dict(songs=[], change=dict(mean=few))
        now = equal(r=gain_r, rb=gain_rb, **changes)
        return score.decide(rows(r, rb), now, equal(added=selected), few, self.rule)

    def test_verdict_table(self):
        cases = (
            # Exact limits pass everywhere.
            (BOTH, "", {}),
            (BOTH, "", dict(r=dict(tetrads=3), rb=dict(tetrads=3))),
            # R fails any of B1 to B4.
            (NOTHING, "R failed B1", dict(gain_r=1.75)),
            (NOTHING, "R failed B2", dict(lows={"R-C0": 0.0})),
            (NOTHING, "R failed B3", dict(r=dict(tetrads=-0.25))),
            (NOTHING, "R failed B4: swd beyond its limit against C0", dict(r=dict(swd=-1.25))),
            # RB cannot rescue it, however good it looks.
            (NOTHING, "R failed B1", dict(gain_r=1.75, gain_rb=9, added=7, rb=dict(tetrads=2))),
            # R passes, and any of P1 to P6 fails.
            (RWC, "BPSD hurts", dict(added=-1.0)),
            (RWC, "BPSD hurts", dict(added=5.0, r=dict(tetrads=1.0))),
            (RWC, "no useful gain", dict(added=-0.75, r=dict(tetrads=0.75))),
            (RWC, "no useful gain", dict(added=0.75)),
            (RWC, "no useful gain", dict(added=0.75, rb=dict(swd=-9))),
            (RWC, "checks disagree: failed P2", dict(lows={"RB-R": 0.0})),
            (RWC, "checks disagree: failed P3", dict(r=dict(tetrads=0.25))),
            (RWC, "checks disagree: failed P4", dict(selected=-0.25)),
            (RWC, "checks disagree: failed P6 (B1)", dict(gain_rb=1.75)),
            (RWC, "checks disagree: failed P6 (B2)", dict(lows={"RB-C0": 0.0})),
            (RWC, "checks disagree: failed P3, P6 (B3)", dict(rb=dict(tetrads=-0.25))),
            # A failed check comes before a failed limit.
            (RWC, "checks disagree: failed P4", dict(selected=-0.25, rb=dict(swd=-2.0))),
            (RWC, "limit: swd beyond its limit against R", dict(r=dict(swd=2), rb=dict(swd=0.75))),
            (RWC, "limit: swd beyond its limit against C0", dict(r=dict(swd=-1), rb=dict(swd=-2))),
        )
        for expected, reason, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                found = self.decide(**changes)
                self.assertEqual(found["verdict"], expected, found["reason"])
                self.assertIn(reason, found["reason"])
                self.assertEqual(bool(found["reason"]), expected != BOTH)
                self.assertEqual(found["action"], score.ACTIONS[expected])
        self.assertEqual({v for v, *_ in cases}, set(score.ACTIONS))

    def test_the_interval_is_named_when_there_is_no_useful_gain(self):
        for high, text in ((1.0, "still reaches +1"), (0.99, "does not reach +1")):
            found = self.decide(added=0.5, interval=(0.1, high))
            self.assertIn(text, found["reason"])

    def test_every_limit_in_both_steps(self):
        """Exactly the limit passes, a little more fails; a change to the good side never fails."""
        self.assertEqual(self.rule["limits"], LIMITS)
        for key, limit in LIMITS.items():
            sign = 1 if key == "false_N" else -1
            exact, beyond = sign * limit, sign * (limit + 0.25)
            with self.subTest(key=key):
                same = dict(r={key: exact}, rb={key: exact})
                self.assertEqual(self.decide(**same)["verdict"], BOTH)
                self.assertEqual(self.decide(rb={key: exact})["verdict"], BOTH)
                found = self.decide(r={key: beyond}, rb={key: beyond})
                self.assertEqual(found["verdict"], NOTHING)
                luck = self.rule["luck_percent"]["C0"][key]
                text = f"{key} beyond its limit against C0, by luck in {luck:g}%"
                self.assertIn(text, found["reason"])
                self.assertIn("any of the ten: 0.4%", found["reason"])
                # RB may be better than C0 and still destroy what R gained.
                found = self.decide(r={key: -sign * 9}, rb={key: -sign * 9 + beyond})
                self.assertEqual(found["verdict"], RWC)
                luck = self.rule["luck_percent"]["R"][key]
                text = f"{key} beyond its limit against R, by luck in {luck:g}%"
                self.assertIn(text, found["reason"])
                self.assertIn("any of the ten: 4%", found["reason"])
                self.assertTrue(found["step_2"]["checks"]["P6"])
                self.assertFalse(found["step_2"]["checks"]["P5"])

    def test_speaking_up_less_is_not_harm(self):
        quiet = dict(min7=-3, predicted_sevenths=-1)
        self.assertEqual(self.decide(rb=dict(min7=-3))["wording"], [])
        self.assertEqual(self.decide(rb=dict(swd=-3, predicted_sevenths=-1))["wording"], [])
        found = self.decide(rb=quiet)
        self.assertEqual(found["verdict"], RWC)
        bases = [text.split(";")[0] for text in found["wording"]]
        self.assertEqual(
            bases, ["RB speaks up less than C0", "RB speaks up less than R"], found["wording"]
        )
        self.assertIn("R speaks up less than C0", self.decide(r=quiet)["wording"][0])

    def test_notes(self):
        self.assertIn("+0.25 points", self.decide(rb=dict(tetrads=0.25))["notes"][0])
        found = self.decide(few=0.99)
        self.assertEqual((found["verdict"], found["notes"][-1]), (BOTH, "Few songs"))
        self.assertEqual(self.decide(added=0.5, few=0.2)["notes"], [])
        found = self.decide(gain_r=0.0)
        self.assertIn("disagree about RWC", found["notes"][0])
        self.assertIn("cannot rescue", found["notes"][1])

    def test_model_for_the_next_step(self):
        plan = load_plan(PLAN_MIX)
        self.assertEqual(score.ARM, {RWC: "R", BOTH: "RB"})
        with tempfile.TemporaryDirectory() as folder:
            write_json(Path(folder) / "summary.json", dict(last_state_sha256="z"))
            folders = {(SEEDS[0], arm): Path(folder) for arm in ARMS_MIX}
            chosen = score.next_model(plan, folders, True, "RB", True)
        self.assertEqual((chosen["arm"], chosen["seed"]), ("RB", 20320110))
        chosen = score.next_model(plan, {}, False, None, True)
        self.assertEqual((chosen["protocol"], chosen["arm"]), ("f-len-v1", "L8"))


# `7` alone -----------------------------------------------------------------------------------

NAMES, IS_DOMINANT = equal_count.SYMBOLS, equal_count.IS_DOMINANT


class DominantAlone(unittest.TestCase):
    def test_split_moves_only_the_twelve_outputs(self):
        self.assertEqual(int(equal_count.IS_DOMINANT.sum()), 12)
        logits = np.random.default_rng(3).normal(size=(500, 170)).astype(np.float32)
        parts = dict(x=equal_count.split(logits, equal_count.IS_DOMINANT))
        for constant in (-0.7, 0.0, 2.0):
            moved = logits.astype(np.float64) + constant * equal_count.IS_DOMINANT
            found = equal_count.answers(parts, constant)["x"]
            self.assertTrue(np.array_equal(found, moved.argmax(1)), constant)

    def test_one_seed(self):
        """RB says 7 in all four frames, R in two; at equal count R is right in as many."""
        frame, outputs = 0.5, {}
        for arm, sevens in (("RB", (3, 3, 3, 3)), ("R", (3, 3, 0.5, 0.4))):
            logits = np.zeros((4, 170))
            logits[:, NAMES.index("C:maj")] = 1
            logits[:, NAMES.index("C:7")] = sevens
            song = equal_count.split(logits)
            outputs[arm] = dict(a=dict(song, dominant=equal_count.split(logits, IS_DOMINANT)))
        cuts = np.arange(5) * frame
        intervals = dict(a=np.stack([cuts[:-1], cuts[1:]], axis=1))
        labels = ("C:7", "C:7", "C:7", "C:maj")
        events = [dict(time=i * frame, duration=frame, value=v) for i, v in enumerate(labels)]
        refs = dict(billboard=dict(a=dict(events=events, duration=4 * frame)))
        task = dict(plan=None, folders=dict(RB="RB", R="R"), kind="last", pairs=[("RB", "R")])
        task.update(rule=self.rule, curve=(), smoke=False, dominant=True)

        def saved(folder, kind, songs):
            return equal_count.answers(outputs[folder]), intervals

        with (
            mock.patch.object(equal_count, "development_songs"),
            mock.patch.object(equal_count, "read_json", return_value=refs),
            mock.patch.object(equal_count, "saved", saved),
            mock.patch.object(equal_count, "load_model", lambda folder, kind: folder),
            mock.patch.object(
                equal_count, "replay", lambda folder, songs, dominant: outputs[folder]
            ),
        ):
            found = equal_count.seed_scores(task)["dominant"]
        self.assertEqual(found["raw"], dict(RB=dict(a=[1.5, 1.5]), R=dict(a=[1.0, 1.5])))
        pair = found["pairs"]["RB-R"]
        self.assertEqual((pair["songs"], pair["target_time"]), (dict(a=[1.5, 1.5]), 100.0))
        table = score.dominant_summary(
            {(s, "last"): dict(dominant=found) for s in SEEDS},
            [("RB", "R")],
            load_plan(PLAN_MIX)["decision"]["bootstrap"],
        )
        self.assertEqual(table["RB-R"]["recall_of_7"]["mean"], 0.0)

    rule = load_plan(PLAN_MIX)["decision"]["equal_count"]


# F-RWC-v1's returned runs --------------------------------------------------------------------

# Mean, paired spread and 95% song interval of `7` at its own equal count (section 13, M3).
M3 = {
    "R-C1": [1.51, 1.02, -0.55, 3.60],
    "R-C0": [2.29, 0.55, -0.27, 4.58],
    "C1-C0": [0.81, 0.54, -0.57, 2.20],
}


class OldNumbers(unittest.TestCase):
    def test_report_repeats_the_committed_numbers(self):
        found = score.earlier(load_plan(PLAN_MIX))
        gains = found["sevenths_at_equal_count"]
        means = {name: round(row["mean"], 2) for name, row in gains.items()}
        self.assertEqual(means, {"R-C1": 4.31, "R-C0": 4.83, "C1-C0": 0.62})

    @unittest.skipUnless(
        RETURNED.is_dir() and SONG_CACHE.is_dir() and os.environ.get("ACR_FULL_REPLAY") == "1",
        "36 replays, 10 to 20 minutes with 6 processes: set ACR_FULL_REPLAY=1",
    )
    def test_f_rwc_v1s_scorer_gives_its_committed_verdict(self):
        """The whole file, digit by digit; the same replays then give M3's numbers."""
        kept, original = {}, rwc_score.equal_counts

        def counted(*arguments, **options):
            kept.update(original(*arguments, **options, dominant=True))
            return kept

        with mock.patch.object(rwc_score, "equal_counts", counted):
            result = rwc_score.evaluate_matrix(RETURNED)
        self.assertEqual(json.loads(json.dumps(result)), read_json(COMMITTED))
        spec = load_plan(PLAN_MIX)["decision"]["bootstrap"]
        for name, row in score.dominant_summary(kept, rwc_score.CONTRASTS, spec).items():
            numbers = [row["recall_of_7"]["mean"], row["recall_of_7"]["sd"]]
            self.assertEqual([round(v, 2) for v in numbers], M3[name][:2])
            # M3's intervals came from other random draws of the same songs.
            np.testing.assert_allclose(row["song_interval_95"], M3[name][2:], atol=0.1)


class Notebook(unittest.TestCase):
    path = ROOT / "notebooks/teachers/t08_f_mix.ipynb"

    def cells(self, path):
        return json.loads(path.read_text(encoding="utf-8"))["cells"]

    def test_text_and_order(self):
        cells, plan = self.cells(self.path), load_plan(PLAN_MIX)
        text = ["".join(cell["source"]) for cell in cells]
        self.assertIn(f'REVISION = "{plan["tag"]}"', text[1])
        self.assertIn('"test_f_mix*.py"', text[1])
        rwc = load_plan(PLAN_RWC)["rwc"]
        for part in (
            rwc["attribution"],
            plan["bpsd"]["attribution"],
            rwc["excerpts"]["attribution"],
            "**Keep that dataset PRIVATE**",
            "every student of such a model, is non-commercial",
            "**no RWC or BPSD audio**",
        ):
            self.assertIn(part, text[0])
        whole = "\n".join(text)
        for word in ("input-check.json", "no_new_seed_after_session_seconds", "f_mix.score"):
            self.assertIn(word, whole)
        self.assertLess(whole.index("parity.json"), whole.index('"--device", "cuda"'))
        for cell in cells:
            self.assertFalse(cell.get("outputs"))
        for word in ("PLAN_RWC", "f_rwc", "f-rwc-v1", "20310"):
            self.assertNotIn(word, whole)

    def test_same_steps_as_t07(self):
        old = self.cells(ROOT / "notebooks/teachers/t07_f_rwc.ipynb")
        new = self.cells(self.path)
        self.assertEqual([c["cell_type"] for c in new], [c["cell_type"] for c in old])
        for index in (1, 3, 5, 7, 8, 10, 12, 14):
            before = "".join(old[index]["source"]).replace("f-rwc-v1", "f-mix-v1")
            before = before.replace("PLAN_RWC", "PLAN_MIX").replace("f_rwc", "f_mix")
            before = before.replace("no pinned RWC input", "no pinned input")
            self.assertEqual("".join(new[index]["source"]), before, index)

    def test_results_archive_holds_this_study(self):
        sources = export.STUDY_SOURCES["f-mix-v1"]
        for name in ("configs/teachers/f-rwc-v1.json", "notebooks/teachers/t08_f_mix.ipynb"):
            self.assertIn(name, sources)
        self.assertFalse(any("aux" in Path(p).parts for p in sources))


if __name__ == "__main__":
    unittest.main()
