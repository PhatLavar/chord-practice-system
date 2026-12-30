"""F-POP-v1 stage 2: locked numbers, both phases' draws, pairing, verdict, rare types, notebook."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json
from acr.data.clip_cache import FRAME_SECONDS, section_sha256
from acr.experiments.f_aam import inputs
from acr.experiments.f_aux import export, length, protocol, run, toy
from acr.experiments.f_aux.protocol import (
    ARMS_POP,
    PLAN_MIX,
    PLAN_POP,
    PLAN_RWC,
    load_plan,
    source_inputs,
)
from acr.experiments.f_pop import draws, pins, rare, score
from acr.experiments.f_pop.protocol import load as load_data_plan
from acr.vocabulary import QUALITIES

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20330110, 20330120, 20330130, 20330140, 20330150, 20330160]
NOTE = "80eb72b50a8286668820fe9730bc4e6f495745359f6f6ee436a8d8f9449b7f60"
# The finished data stage is bound to this hash of the section.
DATA_SECTION = "789412a803db5f629d6639a641634248db15426acd42f4c937a0a81b0f750de0"
# Saved by F-MIX-v1's returned Kaggle run of arm R, seed 20320110.
MIX_SEED = 20320110
MIX_DRAWS = dict(
    songs="078178c88df3883eec31ac6ac4b1c7f4520b732f6721e4b95bd0094df0d952ef",
    extra=dict(
        rwc="b9b91b93684333ba6c02984b3884ced91d5e388082b5d4eca83cf5456494e6e4",
        replay="6bc10976418849a98bef4bf88092027169aecf389104efd05375d8c005d6676b",
    ),
)
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
CLIPS = dict(rwc=range(2297), pop909=range(8000))


def one_layer():
    """`run.model_config` with one layer; one thread is set by the caller."""
    original = run.model_config

    def config(plan, seed):
        cfg = original(plan, seed)
        cfg["model"].update(num_layers=1)
        return cfg

    return mock.patch.object(run, "model_config", config)


class Config(unittest.TestCase):
    def test_locked_choices(self):
        plan = load_plan(PLAN_POP)
        self.assertEqual(plan["locked"]["protocol_notes"][0]["sha256"], NOTE)
        self.assertEqual((plan["seeds"], plan["order"]), (SEEDS, ["R", "S", "P"]))
        self.assertEqual(plan["tag"], "exp/f-pop-v1")
        caps = dict(run_seconds=3000, total_seconds=36000)
        self.assertEqual(plan["caps"], dict(caps, no_new_seed_after_session_seconds=36000))
        first = plan["pretraining"]
        self.assertEqual((first["updates"], first["learning_rate"]), (1500, 1e-4))
        offsets = {
            arm: {p["source"]: (p["windows"], p["rng_seed_offset"]) for p in parts}
            for arm, parts in first["streams"].items()
        }
        joined = dict(songs=(16, 4000), rwc=(4, 5000), replay=(4, 6000))
        self.assertEqual(offsets, dict(S=joined, P=dict(pop909=(24, 7000))))

    def test_main_phase_is_f_mix_v1s_arm_r(self):
        plan, old = load_plan(PLAN_POP), load_plan(PLAN_MIX)
        for key in ("training", "normalization", "protected", "tools", "parity", "model_config"):
            self.assertEqual(plan[key], old[key], key)
        for key in ("limits", "equal_count", "bootstrap", "billboard_dev_songs"):
            self.assertEqual(plan["decision"][key], old["decision"][key], key)
        for arm in ARMS_POP:
            self.assertEqual(plan["extra"]["streams"][arm], old["extra"]["streams"]["R"])
        hashes = "metadata_sha256"
        self.assertEqual(plan["earlier_song_cache"][hashes], old["earlier_song_cache"][hashes])

    def test_the_data_stage_still_reads_this_config(self):
        plan = load_data_plan(PLAN_POP)
        self.assertEqual(section_sha256(plan["pop909"]), DATA_SECTION)

    def test_changed_numbers_are_refused(self):
        plan = load_plan(PLAN_POP)
        cases = [("extra", key) for key in plan["extra"]]
        cases += [("pretraining", key) for key in plan["pretraining"] if key != "then"]
        cases += [("decision", key) for key in plan["decision"] if key != "primary"]
        cases.append(("input_check", "percentiles"))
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
            with self.assertRaisesRegex(ValueError, f"F-POP-v1.*{key}"):
                load_plan(path)

    def test_each_dataset_has_its_own_pins(self):
        plan = load_plan(PLAN_POP)
        found = source_inputs(plan, "x/cache")
        self.assertEqual(list(found), ["rwc", "pop909"])
        self.assertEqual(found["rwc"], (load_plan(PLAN_RWC), Path("x/cache/rwc")))
        self.assertEqual(found["pop909"][0]["inputs"], plan["inputs"])

    def test_no_training_without_pins(self):
        plan = dict(load_plan(PLAN_POP))
        view = source_inputs(dict(plan, inputs=dict.fromkeys(plan["inputs"])), "x")["pop909"][0]
        with self.assertRaisesRegex(ValueError, "No training yet"):
            inputs.load("x", view)

    def test_rights(self):
        plan = load_plan(PLAN_POP)
        texts = {arm: run.rights_text(plan, arm) for arm in ARMS_POP}
        self.assertEqual(texts["R"], texts["S"])
        self.assertEqual(texts["R"], run.rights_text(load_plan(PLAN_MIX), "R"))
        self.assertIn("CC BY-NC 4.0", texts["R"])
        self.assertNotIn("POP909", texts["R"])
        self.assertTrue(texts["P"].startswith(texts["R"].strip()))
        self.assertIn("POP909-CL", texts["P"])

    def test_level_check_uses_the_percentiles_of_the_config(self):
        rng = np.random.default_rng(0)
        train = {
            c: dict(a=dict(x=rng.random((400, 24)))) for c in ("guitarset", "swd", "billboard")
        }
        song = dict(x=rng.random((400, 24)), y=np.ones(400, dtype=np.int64))
        view = source_inputs(load_plan(PLAN_POP), "x")["pop909"][0]
        same = dict(view, pop909=dict(level_percentiles=[1, 99]))
        self.assertEqual(
            inputs.level(view, train, dict(a=song)), inputs.level(same, train, dict(a=song))
        )


class Draws(unittest.TestCase):
    def streams(self, path, arm, seed):
        plan, songs = load_plan(path), {c: range(n) for c, n in SONG_WINDOWS.items()}
        return run.planned_streams(plan, arm, seed, songs, CLIPS, run.settings_for(plan, False))

    def test_r_draws_f_mix_v1s_arm_r_bit_for_bit(self):
        self.assertEqual(self.streams(PLAN_MIX, "R", MIX_SEED), MIX_DRAWS)
        self.assertEqual(self.streams(PLAN_POP, "R", MIX_SEED), dict(MIX_DRAWS, first=None))

    def test_same_main_phase_and_fresh_first_phase(self):
        found = {arm: self.streams(PLAN_POP, arm, SEEDS[0]) for arm in ARMS_POP}
        for arm in ("S", "P"):
            for key in ("songs", "extra"):
                self.assertEqual(found[arm][key], found["R"][key])
        self.assertEqual(set(found["S"]["first"]), {"songs", "rwc", "replay"})
        self.assertEqual(set(found["P"]["first"]), {"pop909"})
        main = {found["R"]["songs"], *found["R"]["extra"].values()}
        first = {*found["S"]["first"].values(), *found["P"]["first"].values()}
        self.assertEqual((len(main), len(first), len(main & first)), (3, 4, 0))

    def test_first_phase_streams_start_at_the_locked_offsets(self):
        plan, songs = load_plan(PLAN_POP), {c: range(n) for c, n in SONG_WINDOWS.items()}
        parts = run.joined_samplers(plan, "S", SEEDS[0], songs, CLIPS, 1500, "pretraining")
        for name, offset, count in (("songs", 4000, 16), ("replay", 6000, 4)):
            sampler, _, size = parts[name]
            fresh = run.song_sampler(plan, SEEDS[0] + offset, songs)
            self.assertEqual(size, count)
            self.assertEqual(sampler.draw(count), fresh.draw(count))
        for arm, name, offset in (("S", "rwc", 5000), ("P", "pop909", 7000)):
            parts = run.joined_samplers(plan, arm, SEEDS[0], songs, CLIPS, 1500, "pretraining")
            sampler, _, size = parts[name]
            old = copy.deepcopy(plan["extra"]["streams"]["R"][0])
            old.update(source=name, windows=size, rng_seed_offset=0)
            view = dict(plan, extra=dict(streams=dict(R=[old])))
            fresh = run.joined_samplers(view, "R", SEEDS[0] + offset, songs, CLIPS, 1500)[name][0]
            self.assertEqual(sampler.draw(size), fresh.draw(size))

    def toy(self, arm):
        plan = load_plan(PLAN_POP)
        songs = {c: run.Windows(p, 108, 0) for c, p in toy.songs()["train"].items()}
        clips = toy.dataset("rwc") | toy.dataset("pop909")
        settings = run.settings_for(plan, True)
        return plan, songs, clips, settings, (plan, arm, SEEDS[0], songs, clips, settings)

    def test_two_part_loss_of_the_first_phase(self):
        for arm in ("S", "P"):
            *_, arguments = self.toy(arm)
            twin = run.FirstPhase(*arguments).stream.batch(24)
            seen = []

            def step(model, optimizer, parts, microbatch):
                seen.extend(parts)
                return [dict(loss=1.0), dict(loss=2.0)]

            with mock.patch.object(run, "optimizer_step", step):
                losses = run.FirstPhase(*arguments).update(None, None)
            self.assertEqual(losses, [1.0, 2.0])
            self.assertEqual([w for w, *_ in seen], [16 / 24, 8 / 24])
            self.assertEqual([len(x) for _, x, _ in seen], [16, 8])
            for column in (0, 1):
                whole = torch.cat([part[1 + column] for part in seen])
                self.assertTrue(torch.equal(whole, twin[column]), arm)

    def test_s_joins_songs_rwc_and_replay_in_that_order(self):
        *_, arguments = self.toy("S")
        first = run.FirstPhase(*arguments)
        self.assertEqual(list(first.stream.parts), ["songs", "rwc", "replay"])
        first.stream.batch(24)
        found = {
            name: sum(row["windows"] for row in part.values())
            for name, part in first.exposure().items()
        }
        self.assertEqual(found, dict(songs=16, rwc=4, replay=4))

    def test_dry_run_counts_every_draw(self):
        plan, songs, clips, *_ = self.toy("R")
        short = dict(plan, seeds=SEEDS[:2])
        settings = dict(run.settings_for(plan, True), pretraining_updates=3, updates=5)
        with mock.patch.object(draws, "settings_for", lambda plan, smoke: settings):
            found = draws.dry_run(short, songs, clips, ARMS_POP)
        self.assertEqual(list(found["R"]), ["main", "whole_run"])
        for arm, first in (("S", dict(songs=48, rwc=12, replay=12)), ("P", dict(pop909=72))):
            self.assertEqual(found[arm]["main"], found["R"]["main"])
            self.assertEqual(set(found[arm]["first"]["by_source"]), set(first))
            windows = found[arm]["first"]["windows"]
            self.assertEqual(sum(row["drawn"] for row in windows.values()), 72)
        windows = found["P"]["first"]["windows"]["pop909"]
        self.assertEqual(windows["available"], len(clips["pop909"]))
        self.assertEqual(windows["passes"], round(72 / len(clips["pop909"]), 3))
        # Every label of 24 windows per update of 108 frames is in one column.
        table = draws.hours_of(clips["pop909"])
        np.testing.assert_allclose(table.sum(axis=1), 108 * FRAME_SECONDS / 3600)
        self.assertEqual(draws.COLUMNS, ("N", *QUALITIES, "ignored"))


class Training(unittest.TestCase):
    """Synthetic songs, one layer. The random state must not depend on the first phase."""

    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        for patch in (one_layer(), mock.patch.object(torch, "set_num_threads")):
            patch.start()
            cls.addClassCleanup(patch.stop)

    def train(self, path, arm, seed, root):
        run.run(path, None, arm, seed, root, smoke=True)
        return read_json(Path(root) / f"{seed}/{arm}/summary.json")["last_state_sha256"]

    def test_r_trains_as_f_mix_v1s_arm_r(self):
        locked, *rest = protocol.SPECS["f-pop-v1"]
        moved = [MIX_SEED + 10 * i for i in range(6)]
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.dict(protocol.SPECS, {"f-pop-v1": (dict(locked, seeds=moved), *rest)}),
        ):
            path = Path(folder) / "plan.json"
            write_json(path, dict(read_json(PLAN_POP), seeds=moved))
            new = self.train(path, "R", MIX_SEED, Path(folder) / "new")
            old = self.train(PLAN_MIX, "R", MIX_SEED, Path(folder) / "old")
        self.assertEqual(new, old)

    def test_first_phase_losses_stay_apart_from_the_main_curve(self):
        original = run.settings_for

        def longer(plan, smoke, arm=None):
            return dict(original(plan, smoke, arm), pretraining_updates=2)

        with tempfile.TemporaryDirectory() as root, mock.patch.object(run, "settings_for", longer):
            self.train(PLAN_POP, "P", SEEDS[0], root)
            folder = Path(root) / f"{SEEDS[0]}/P"
            history = read_json(folder / "history.json")
            curve = length.curves({(SEEDS[0], "P"): folder})[SEEDS[0], "P"]
        self.assertEqual([row["phase"] for row in history], ["pretraining"] + ["training"] * 2)
        self.assertEqual(set(history[0]), {"phase", "update", "loss", "extra_loss"})
        self.assertEqual([row["update"] for row in curve], [2, 4])

    def test_optimizer_and_random_state_start_fresh(self):
        """A first phase that uses up random numbers but moves no weight leaves R's result."""

        def idle(self, model, optimizer):
            x, _ = self.stream.batch(self.settings["pretraining_windows"])
            torch.rand(100)
            np.random.rand(10)
            for group in optimizer.param_groups:
                group["weight_decay"] = 9.0
            return [0.0, 0.0]

        with tempfile.TemporaryDirectory() as folder:
            base = self.train(PLAN_POP, "R", SEEDS[0], folder)
            with mock.patch.object(run.FirstPhase, "update", idle):
                self.assertEqual(self.train(PLAN_POP, "S", SEEDS[0], folder), base)
            self.assertNotEqual(self.train(PLAN_POP, "P", SEEDS[0], folder), base)


# Verdict -------------------------------------------------------------------------------------

BASE = dict(tetrads=50.0, guitarset=27.0, swd=57.0, maj=77.0, min=56.0, dominant=28.0)
BASE |= dict(sevenths_time=19.0, N=58.0, min7=14.0, false_N=1.5, selected_tetrads=49.0)
BASE |= dict(predicted_sevenths=12.0, minor_chord=64.0)
LIMITS = dict(guitarset=1.0, swd=1.0, maj=3.0, min=5.0, N=3.0, false_N=1.0, min7=2.0)
LIMITS |= dict(sevenths_time=2.5, dominant=5.0, minor_chord=3.0)


def rows(p=(), s=()):
    """Six equal seeds; `p` and `s` are the changes of both arms against R."""
    result = {}
    for seed in SEEDS:
        arms = {arm: dict(BASE) for arm in ARMS_POP}
        for arm, changes in (("P", dict(p)), ("S", dict(s))):
            for key, change in changes.items():
                arms[arm][key] += change
        result[seed] = arms
    return result


def equal(gain=1.0, over=1.0, longer=0.0, low=0.1, longer_low=-1.0):
    values = {"P-S": (gain, low), "P-R": (over, 0.1), "S-R": (longer, longer_low)}
    return {
        name: dict(sevenths=dict(mean=v, per_seed=[v] * 6), song_interval_95=[lowest, 9.0])
        for name, (v, lowest) in values.items()
    }


class Verdict(unittest.TestCase):
    rule = load_plan(PLAN_POP)["decision"]

    def decide(self, p=(), s=(), selected=0.0, **changes):
        return score.decide(rows(p, s), equal(**changes), equal(gain=selected), self.rule)

    def test_verdict_table(self):
        cases = (
            # Exact limits pass everywhere.
            ("", {}),
            ("", dict(p=dict(tetrads=2), s=dict(tetrads=2))),
            ("POP909-CL hurts", dict(gain=-1.0)),
            ("no clear gain: failed Q1;", dict(gain=-0.75)),
            ("no clear gain: failed Q1;", dict(gain=0.75)),
            ("no clear gain: failed Q2;", dict(low=0.0)),
            ("no clear gain: failed Q1, Q2;", dict(gain=0.5, low=-0.5)),
            ("only longer training or no gain over R", dict(over=0.75)),
            ("checks disagree: failed Q4", dict(p=dict(tetrads=-0.25), s=dict(tetrads=-1))),
            ("checks disagree: failed Q4", dict(s=dict(tetrads=0.25))),
            ("checks disagree: failed Q5", dict(selected=-0.25)),
            ("checks disagree: failed Q4, Q5", dict(selected=-0.25, p=dict(tetrads=-1))),
            ("limit: failed Q6: swd beyond", dict(p=dict(swd=-1.25))),
            # The first match of section 9 names the reason.
            ("POP909-CL hurts", dict(gain=-1.0, low=-3, over=-2, p=dict(swd=-9))),
            ("no clear gain", dict(gain=0.75, over=0.5, p=dict(swd=-9))),
            ("only longer training", dict(over=0.5, selected=-1, p=dict(swd=-9))),
            ("checks disagree", dict(selected=-1, p=dict(swd=-9))),
        )
        for reason, changes in cases:
            with self.subTest(changes=changes):
                found = self.decide(**changes)
                self.assertEqual(found["verdict"], score.NOT if reason else score.ADOPT)
                self.assertTrue(found["reason"].startswith(reason), found["reason"])
                self.assertEqual(bool(found["reason"]), bool(reason))
                self.assertEqual(found["action"], score.ACTIONS[found["verdict"]])

    def test_every_limit_is_against_r(self):
        self.assertEqual(self.rule["limits"], LIMITS)
        for key, limit in LIMITS.items():
            sign = 1 if key == "false_N" else -1
            with self.subTest(key=key):
                self.assertEqual(self.decide(p={key: sign * limit})["verdict"], score.ADOPT)
                self.assertEqual(self.decide(p={key: -sign * 9})["verdict"], score.ADOPT)
                self.assertEqual(self.decide(s={key: -sign * 9})["verdict"], score.ADOPT)
                found = self.decide(p={key: sign * (limit + 0.25)})
                self.assertEqual(found["verdict"], score.NOT)
                luck = self.rule["luck_percent"][key]
                self.assertIn(f"{key} beyond its limit against R, by luck in {luck:g}%", str(found))
                self.assertIn("any of the ten: 4%", found["reason"])

    def test_notes_never_change_the_verdict(self):
        self.assertEqual(self.decide()["notes"], [])
        found = self.decide(longer=1.0, longer_low=0.1)
        self.assertEqual(found["verdict"], score.ADOPT)
        self.assertIn("not followed up", found["notes"][0])
        self.assertEqual(self.decide(longer=1.0, longer_low=0.0)["notes"], [])
        found = self.decide(p=dict(min7=-3, predicted_sevenths=-1))
        self.assertIn("speaks up less", found["notes"][0])

    def test_model_for_the_next_step(self):
        plan = load_plan(PLAN_POP)
        with tempfile.TemporaryDirectory() as folder:
            write_json(Path(folder) / "summary.json", dict(last_state_sha256="z"))
            chosen = score.next_model(plan, {(SEEDS[0], "P"): Path(folder)}, True, "P", True)
        self.assertEqual((chosen["arm"], chosen["seed"]), ("P", SEEDS[0]))
        chosen = score.next_model(plan, {}, False, "P", True)
        self.assertEqual((chosen["protocol"], chosen["arm"]), ("f-mix-v1", "R"))
        self.assertEqual(chosen["seed"], MIX_SEED)
        self.assertTrue(chosen["last_state_sha256"].startswith("00b4da46"))

    def test_f_mix_v1s_committed_model(self):
        """The hash of the fallback model is the one in F-MIX-v1's committed verdict."""
        old = read_json(ROOT / "reports/teachers/f-mix-v1/verdict.json")
        expected = self.rule["if_not_adopted"]["last_state_sha256"]
        self.assertIn(expected, json.dumps(old))
        self.assertEqual(old["verdict"], "SONGS + RWC")
        self.assertEqual(set(score.earlier(load_plan(PLAN_POP))), EARLIER)

    def test_not_finished(self):
        """Missing runs count as an outcome only when the GPU cap is used up."""
        plan = load_plan(PLAN_POP)
        for spent, expected in ((35_999.0, "INVALID"), (36_000.0, score.NOT)):
            with tempfile.TemporaryDirectory() as folder, self.subTest(spent=spent):
                path = Path(folder) / f"{SEEDS[0]}/R/run.json"
                path.parent.mkdir(parents=True)
                write_json(path, dict(status="failed", elapsed_seconds=spent))
                found = score.evaluate_matrix(folder)
                self.assertEqual(found["verdict"], expected)
                self.assertNotIn("decision", found)
                if expected == score.NOT:
                    self.assertTrue(found["reason"].startswith("not finished: 18 runs"))
                    self.assertEqual(found["next_model"], plan["decision"]["if_not_adopted"])


EARLIER = {"protocol", "verdict", "verdict_numbers_R"}


# Rare types ----------------------------------------------------------------------------------


def seconds(right=0.0, true=10.0, said=0.0):
    return [right, true, said]


class RareTypes(unittest.TestCase):
    rule = load_plan(PLAN_POP)["decision"]["rare_types"]
    spec = load_plan(PLAN_POP)["decision"]["bootstrap"]

    def test_seconds_of_one_song(self):
        """C:maj7 0-2, D:sus4 2-4, F:maj 4-6 and a label outside the vocabulary 6-7."""
        labels = ("C:maj7", "D:sus4", "F:maj", "C:maj9(*5)")
        cuts = (0, 2, 4, 6, 7)
        events = [dict(time=a, duration=b - a, value=v) for a, b, v in zip(cuts, cuts[1:], labels)]
        said = np.array([[0, 1], [1, 3], [3, 5], [5, 7]], dtype=float)
        names = ["C:maj7", "D:maj7", "D:sus4", "F:maj"]
        found = rare.song_seconds(dict(events=events, duration=7), said, names)
        self.assertEqual(found["maj7"], [1.0, 2.0, 3.0])
        self.assertEqual(found["sus4"], [1.0, 2.0, 2.0])
        self.assertEqual(found["dim"], [0.0, 0.0, 0.0])

    def runs(self, right, songs=12, said=10.0):
        """Six seeds; `right` seconds in every song, or one value per song."""
        right = np.broadcast_to(right, songs)
        blank = dict.fromkeys(rare.TYPES, seconds())
        run_ = {f"s{i}": blank | self.each(float(r), said) for i, r in enumerate(right)}
        return [run_] * 6

    def each(self, right, said):
        return {name: seconds(right, said=said) for name in ("maj7", "sus4")}

    def test_numbers(self):
        found = rare.arm_numbers(self.runs([5.0] * 3 + [0.0] * 9, said=4.0), "sus4")
        self.assertEqual(found["mean_recall"], 12.5)
        self.assertEqual(found["seconds_said"], 48.0)
        self.assertEqual(found["share_of_said_that_is_right"], 31.25)
        self.assertEqual((found["mean_songs_right"], found["songs_right_in_any_seed"]), (3, 3))
        self.assertEqual(found["seeds_above_0"], 6)
        never = rare.arm_numbers(self.runs(0.0, said=0.0), "dim")
        self.assertIsNone(never["share_of_said_that_is_right"])
        self.assertEqual((never["mean_recall"], never["seeds_above_0"]), (0.0, 0))

    def word(self, p, r=0.0, said=10.0):
        runs = dict(R=self.runs(r), S=self.runs(r), P=self.runs(p, said=said))
        numbers = {n: {a: rare.arm_numbers(x, n) for a, x in runs.items()} for n in rare.TYPES}
        against = {n: rare.compared(runs["P"], runs["R"], n, self.spec) for n in rare.TYPES}
        return rare.wording(numbers, against, self.rule)

    def test_maj7_needs_the_interval_and_ten_songs(self):
        better, none = "P is better than R on maj7", "no statement that P is better"
        self.assertEqual(self.word([1.0] * 10 + [0.0] * 2)["maj7"], better)
        self.assertEqual(self.word([1.0] * 9 + [0.0] * 3)["maj7"], none)
        # Ten songs a little better, two much worse: the interval reaches below zero.
        self.assertEqual(self.word([5.1] * 10 + [0.0] * 2, r=5.0)["maj7"], none)

    def test_sus4_is_at_most_a_sign(self):
        five = [2.4] * 5 + [0.0] * 7  # recall exactly 10%
        self.assertEqual(self.word(five, said=3.0)["sus4"], "a sign, no proof")
        self.assertEqual(self.word([2.3] * 5 + [0.0] * 7, said=3.0)["sus4"], "no sign")
        self.assertEqual(self.word([3.0] * 4 + [0.0] * 8, said=3.0)["sus4"], "no sign")
        self.assertEqual(self.word(five, said=3.4)["sus4"], "no sign")
        self.assertEqual(self.word(five, said=0.0)["sus4"], "no sign")

    def test_sus2_and_dim_never_get_a_statement(self):
        found = self.word(9.0)
        for name in ("sus2", "dim"):
            self.assertEqual(found[name], "numbers only; no statement")


# Pins, archive, notebook ---------------------------------------------------------------------


class Pins(unittest.TestCase):
    def receipt(self, plan, **changes):
        checks = [dict(check=n, status="pass") for n in range(1, 14)]
        return dict(
            dict(protocol="f-pop-v1", rehearsal=False, status="complete", checks=checks),
            pop909_sha256=section_sha256(plan["pop909"]),
            **changes,
        )

    def test_only_a_complete_data_stage_gives_pins(self):
        plan = load_plan(PLAN_POP)
        good = self.receipt(plan)
        with mock.patch.object(inputs, "archive_pins", return_value="pins") as archive:
            self.assertEqual(pins.pins_from(good, "zip", plan), "pins")
            archive.assert_called_once_with(good, "zip", plan, "cache/pop909")
            fail = [dict(row) for row in good["checks"]]
            fail[4]["status"] = "fail"
            for changes, text in (
                (dict(rehearsal=True), "never from the trial"),
                (dict(status="running"), "never from the trial"),
                (dict(pop909_sha256="0"), "another protocol or recipe"),
                (dict(checks=good["checks"][:12]), "Not every check"),
                (dict(checks=fail), "Not every check"),
            ):
                with self.assertRaisesRegex(ValueError, text):
                    pins.pins_from(dict(good, **changes), "zip", plan)


class Notebook(unittest.TestCase):
    path = ROOT / "notebooks/teachers/t09_f_pop.ipynb"

    def cells(self, path):
        return json.loads(path.read_text(encoding="utf-8"))["cells"]

    def test_text_and_order(self):
        cells, plan = self.cells(self.path), load_plan(PLAN_POP)
        text = ["".join(cell["source"]) for cell in cells]
        self.assertIn(f'REVISION = "{plan["tag"]}"', text[1])
        rwc = load_plan(PLAN_RWC)["rwc"]
        for part in (
            rwc["attribution"],
            plan["pop909"]["attribution"],
            rwc["excerpts"]["attribution"],
            "**Keep that dataset PRIVATE**",
            "every student of such a model, is non-commercial",
        ):
            self.assertIn(part, text[0])
        whole = "\n".join(text)
        for word in ("input-check.json", "no_new_seed_after_session_seconds", "f_pop.score"):
            self.assertIn(word, whole)
        self.assertLess(whole.index("parity.json"), whole.index('"--device", "cuda"'))
        for cell in cells:
            self.assertFalse(cell.get("outputs"))
        for word in ("PLAN_MIX", "f_mix", "f-mix-v1", "BPSD", "20320"):
            self.assertNotIn(word, whole)

    def test_same_steps_as_t08(self):
        old = self.cells(ROOT / "notebooks/teachers/t08_f_mix.ipynb")
        new = self.cells(self.path)
        self.assertEqual([c["cell_type"] for c in new], [c["cell_type"] for c in old])
        for index in (1, 3, 5, 7, 8, 9, 10, 12, 14):
            before = "".join(old[index]["source"]).replace("test_f_mix*.py", "test_f_pop_stage2.py")
            before = before.replace("f-mix-v1", "f-pop-v1")
            before = before.replace("PLAN_MIX", "PLAN_POP").replace("f_mix", "f_pop")
            self.assertEqual("".join(new[index]["source"]), before, index)

    def test_results_archive_holds_this_study(self):
        sources = export.STUDY_SOURCES["f-pop-v1"]
        for name in ("configs/teachers/f-pop-v1.json", "notebooks/teachers/t09_f_pop.ipynb"):
            self.assertIn(name, sources)
        self.assertFalse(any("aux" in Path(p).parts for p in sources))
        old = load_plan(PLAN_POP)["earlier_results"]
        self.assertEqual(lf_sha256(ROOT / old["path"]), old["sha256_lf"])


if __name__ == "__main__":
    unittest.main()
