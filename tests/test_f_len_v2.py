"""F-LEN-v2: locked numbers, lengths, the recorded stop rule, both decisions, notebook."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.experiments.f_aux import check, confirm, export, length, length_v2, run, score
from acr.experiments.f_aux.protocol import (
    ARMS_LEN_V2,
    PLAN,
    PLAN_LEN,
    PLAN_LEN_V2,
    PLAN_V2,
    load_plan,
    refuse_protected,
)
from acr.training import loop

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20290110, 20290120, 20290130, 20290140, 20290150, 20290160]
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
# F-LEN-v1, seed 20280110: draw hashes saved by the returned Kaggle runs.
V1_L4_DRAWS = "c41c93244e1baca6de6d09a99fe3827b74aa2446ec47ed8b41ba8ee1a1005fe9"
V1_L8_DRAWS = "edcdeb53037f223e7ad001cc1153ea152bfad2a1dc1611d6303d6cb45520e3f5"
V1_L8_STATE = "fa32924821e5dbca683c5ac3d17c052470662a7be5408fc4d07a0f5ca5a20094"
# Section 6 of the note: (stop, returned) of the rule on F-LEN-v1's curves, in seed order.
V1_STOPS = dict(
    C0=[(1900, 1500), (2000, 2000), (2000, 2000), (1500, 1100), (1600, 1200), (2000, 2000)],
    L4=[(3800, 3000), (4000, 3200), (4000, 3600), (4000, 4000), (4000, 3600), (4000, 3600)],
    L8=[(8000, 8000), (6400, 4800), (6400, 4800), (6400, 4800), (6800, 5200), (8000, 6800)],
)


class Config(unittest.TestCase):
    def test_locked_choices(self):
        plan = load_plan(PLAN_LEN_V2)
        pins = {n["path"][-10:-3]: n["sha256"] for n in plan["locked"]["protocol_notes"]}
        self.assertEqual(
            pins,
            {
                "flen-v2": "9600459eb91082de4aba94787c9aed4bfe5fa9f0f0d4517936a90bb738cca974",
                "flen-v1": "8817ff729db1b3f2972686a2aab3541d3a42fefa77b50522c391f55ab2ba5e83",
            },
        )
        self.assertEqual((plan["seeds"], plan["order"]), (SEEDS, ["L8", "L16"]))
        self.assertEqual(plan["caps"], dict(run_seconds=2700, total_seconds=21600))
        self.assertEqual(plan["tag"], "exp/f-len-v2")
        self.assertEqual(plan["decision"]["representative_seed"], 20290110)
        # "L8 stays" means the F-LEN-v1 model that the committed verdict names.
        old = read_json(ROOT / "reports/teachers/f-len-v1/verdict.json")
        named, stays = old["representative_of_base_recipe"], plan["decision"]["if_not_adopted"]
        self.assertEqual(stays, dict(protocol="f-len-v1", **{k: named[k] for k in list(stays)[1:]}))
        self.assertEqual(stays["selected_state_sha256"], V1_L8_STATE)

    def test_the_rest_is_inherited_from_v1(self):
        plan, earlier = load_plan(PLAN_LEN_V2), load_plan(PLAN_LEN)
        same = ("training", "normalization", "protected", "tools", "model_config", "pairing")
        for key in (*same, "restart", "frozen_sources", "billboard_plan"):
            self.assertEqual(plan[key], earlier[key], key)
        self.assertEqual(plan["arms"]["L8"], earlier["arms"]["L8"])
        changed = {"effect", "last_effect", "representative_seed"}
        for key in set(plan["decision"]) & set(earlier["decision"]) - changed:
            self.assertEqual(plan["decision"][key], earlier["decision"][key], key)

    def test_seeds_share_no_generator(self):
        own = [s + i for s in SEEDS for i in range(3)]
        self.assertEqual(len(set(own)), 18)
        earlier = [s for p in (PLAN, PLAN_V2, PLAN_LEN) for s in load_plan(p)["seeds"]]
        used = {s + offset + i for s in earlier for offset in (0, 1000, 2000) for i in range(3)}
        self.assertFalse(set(own) & used)

    def test_locked_numbers_are_enforced(self):
        plan = load_plan(PLAN_LEN_V2)
        cases = [
            ("arms", "L16", dict(updates=16000, check_every=400)),
            ("training", "updates", 8000),
            ("caps", "total_seconds", 18000),
            ("normalization", "refit_check_tolerance", 1.0),
        ]
        cases += [("decision", key, 9.0) for key in plan["decision"] if key != "primary"]
        cases += [("early_stopping", key, 9) for key in plan["early_stopping"] if key != "use"]
        for section, key, value in cases:
            changed = copy.deepcopy(plan)
            changed[section][key] = value
            self.refused(changed, section, key)
        for key in ("seeds", "order", "extra", "pretraining", "auxiliary", "pairing", "restart"):
            self.refused(dict(plan, **{key: ["x"]}), key, key)

    def refused(self, changed, message, key):
        with tempfile.TemporaryDirectory() as folder, self.subTest(message=message, key=key):
            path = Path(folder) / "plan.json"
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, f"F-LEN-v2.*{message}"):
                load_plan(path)

    def test_each_study_has_its_own_scorer(self):
        scorers = {PLAN: score, PLAN_V2: confirm, PLAN_LEN: length, PLAN_LEN_V2: length_v2}
        self.assertEqual(
            sorted(score.SCORERS.values()), sorted(m.__name__ for m in scorers.values())
        )
        with tempfile.TemporaryDirectory() as folder:
            for plan, own in scorers.items():
                self.assertEqual(own.evaluate_matrix(folder, plan)["verdict"], "INVALID")
                if own is not length_v2:
                    name = own.__name__.replace(".", r"\.") + "$"
                    with self.assertRaisesRegex(ValueError, name):
                        length_v2.evaluate_matrix(folder, plan)
                    with self.assertRaisesRegex(ValueError, r"\.length_v2$"):
                        own.evaluate_matrix(folder, PLAN_LEN_V2)

    def test_protected_recordings_are_refused(self):
        plan = load_plan(PLAN_LEN_V2)
        self.assertEqual(plan["protected"]["guitarset_players"], ["04"])
        self.assertEqual(plan["protected"]["billboard_partitions"], ["test", "train_hidden"])
        with (ROOT / "splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            split = {r["partition"]: r["id"] for r in csv.DictReader(stream)}
        cases = [dict(guitarset={"04_BN1-129-Eb_comp": "validation"}), dict(swd={"x": "test"})]
        cases += [dict(billboard={split[p]: "train"}) for p in ("test", "train_hidden")]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                refuse_protected(plan, case)
            with (
                mock.patch.object(chroma, "roster", lambda c, _: case.get(c, {})),
                mock.patch.object(check, "load_inputs") as opened,
            ):
                with self.assertRaises(ValueError):
                    check.load_songs(plan)
                opened.assert_not_called()

    def test_results_of_the_first_length_study_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root, work = Path(folder) / "input", Path(folder) / "work"
            old = root / "old/f-len-v1-results"
            done = old / "full/20280110/L8/run.json"
            done.parent.mkdir(parents=True)
            write_json(done, dict(status="complete"))
            files = {"full/20280110/L8/run.json": sha256_file(done)}
            write_json(old / "export_manifest.json", dict(protocol="f-len-v1", files=files))
            self.assertEqual(export.restore(root, work, PLAN_LEN_V2), [])
            self.assertFalse((work / "full").exists())


class Lengths(unittest.TestCase):
    def setUp(self):
        self.plan = load_plan(PLAN_LEN_V2)

    def test_learning_rate_at_every_boundary(self):
        expected = dict(L8=(4000, 6000, 8000), L16=(8000, 12000, 16000))
        for arm, (half, quarter, end) in expected.items():
            updates = run.settings_for(self.plan, False, arm)["updates"]
            self.assertEqual(updates, end)
            rates = [
                loop.learning_rate(self.plan["training"]["learning_rate"], step, updates)
                for step in (1, half, half + 1, quarter, quarter + 1, end)
            ]
            self.assertEqual(rates, [1e-4, 1e-4, 5e-5, 5e-5, 2.5e-5, 2.5e-5], arm)

    def test_every_arm_has_20_checks(self):
        for arm in ARMS_LEN_V2:
            settings = run.settings_for(self.plan, False, arm)
            checks = list(
                range(settings["check_every"], settings["updates"] + 1, settings["check_every"])
            )
            self.assertEqual((len(checks), checks[-1]), (20, settings["updates"]))
            self.assertTrue({800, 4000, 8000} <= set(checks))
            self.assertEqual(settings["stop_patience"], 4)
            smoke = run.settings_for(self.plan, True, arm)
            self.assertEqual(smoke["updates"] // smoke["check_every"], 4)
            self.assertEqual(smoke["stop_patience"], 1)

    def test_v1_settings_did_not_change(self):
        """The scorer compares F-LEN-v1's saved settings with these."""
        plan, updates = load_plan(PLAN_LEN), dict(C0=2000, L4=4000, L8=8000)
        for index, (arm, full) in enumerate(updates.items()):
            size = dict(global_batch=16, microbatch=16)
            expected = dict(updates=full, check_every=full // 20, **size)
            self.assertEqual(run.settings_for(plan, False, arm), expected)
            size = dict(global_batch=4, microbatch=4)
            expected = dict(updates=4 * 2**index, check_every=2**index, **size)
            self.assertEqual(run.settings_for(plan, True, arm), expected)

    def test_v1_draws_are_reproduced(self):
        """The draws depend only on the seed and the number of windows."""
        songs = {c: range(SONG_WINDOWS[c]) for c in chroma.CORPORA}
        settings = run.settings_for(self.plan, False, "L8")
        streams = run.planned_streams(self.plan, "L8", 20280110, songs, None, settings)
        self.assertEqual(streams, dict(songs=V1_L8_DRAWS, extra=None))
        half = dict(settings, updates=4000)
        streams = run.planned_streams(self.plan, "L8", 20280110, songs, None, half)
        self.assertEqual(streams["songs"], V1_L4_DRAWS)
        shared = run.planned_prefixes(self.plan, "L16", 20280110, songs, False)
        self.assertEqual(shared, dict(L8=(8000, V1_L8_DRAWS)))

    def test_l16_starts_with_the_draws_of_l8(self):
        songs = {c: range(SONG_WINDOWS[c]) for c in chroma.CORPORA}
        full = [
            run.planned_streams(
                self.plan, arm, SEEDS[0], songs, None, run.settings_for(self.plan, False, arm)
            )["songs"]
            for arm in ARMS_LEN_V2
        ]
        self.assertNotEqual(*full)
        for arm, other in (("L8", "L16"), ("L16", "L8")):
            shared = run.planned_prefixes(self.plan, arm, SEEDS[0], songs, False)
            self.assertEqual(shared, {other: (8000, full[0])})


def curve(*selection, cut=10, every=400):
    """A history of 20 checks; the learning rate falls after check `cut`."""
    return [
        dict(update=every * i, learning_rate=1e-4 if i <= cut else 5e-5, selection=value)
        for i, value in enumerate(selection, 1)
    ]


class StopRule(unittest.TestCase):
    def stop(self, *selection, patience=4):
        stop = run.early_stop(curve(*selection), patience)
        return stop["fired"], stop["stop_update"], stop["returned_update"]

    def test_the_18_curves_of_v1(self):
        curves = read_json(ROOT / "reports/teachers/f-len-v1/verdict.json")["report_only"]["curves"]
        for arm, expected in V1_STOPS.items():
            for seed, pair in zip(range(20280110, 20280161, 10), expected):
                stop = run.early_stop(curves[f"{seed}/{arm}"], 4)
                self.assertEqual((stop["stop_update"], stop["returned_update"]), pair, (seed, arm))

    def test_a_plateau_at_full_rate_does_not_count(self):
        flat = [5.0] + [1.0] * 9
        # Checks 11 to 14 are the first that count; the best may come from before the cut.
        self.assertEqual(self.stop(*flat, *[1.0] * 10), (True, 14 * 400, 400))
        self.assertEqual(self.stop(*flat, 1.0, 1.0, 1.0, 6.0, *[1.0] * 6), (True, 18 * 400, 5600))
        for checks in range(1, 14):  # online, nothing fires before check 14
            self.assertFalse(run.early_stop(curve(*[5.0, *[1.0] * 12][:checks]), 4)["fired"])

    def test_only_a_strict_maximum_resets_the_counter(self):
        rising = [float(i) for i in range(1, 11)]
        self.assertEqual(self.stop(*rising, 10.0, 10.0, 10.0, 10.0, *[99.0] * 6)[1:], (5600, 4000))
        # Better than the check before, but not a new maximum: still counts as a failure.
        self.assertEqual(self.stop(*rising, 7.0, 8.0, 9.0, 9.5, *[99.0] * 6)[1:], (5600, 4000))

    def test_a_run_without_a_stop_has_its_full_length(self):
        rising = [float(i) for i in range(1, 21)]
        self.assertEqual(self.stop(*rising), (False, 8000, 8000))
        self.assertEqual(self.stop(*rising[:17], 0.0, 0.0, 0.0), (False, 8000, 6800))
        self.assertEqual(self.stop(*rising[:16], 0.0, 0.0, 0.0, 0.0), (True, 8000, 6400))


BASE = dict(tetrads=50.0, last_tetrads=49.5, guitarset=40.0, swd=60.0, maj=78.0, min=50.0)
BASE.update(dominant=3.0, sevenths_time=1.0, N=53.0, N_last=52.0, false_N=2.0)
LIMITS = dict(guitarset=-1.0, swd=-1.0, maj=-3.0, min=-3.0, dominant=-1.0, sevenths_time=-1.0)
LIMITS.update(N=-3.0, N_last=-3.0, false_N=1.0)


def shifted(changes, index):
    """The base numbers plus an offset per metric: one number, or one per seed."""
    row = dict(BASE)
    for key, offset in changes.items():
        row[key] += offset[index] if isinstance(offset, tuple) else offset
    return row


class LengthVerdict(unittest.TestCase):
    def decide(self, gain, last=None, interval=(0.1, 2.0), **changes):
        changes = dict(changes, tetrads=gain, last_tetrads=gain if last is None else last)
        rows = {s: dict(L8=dict(BASE), L16=shifted(changes, i)) for i, s in enumerate(SEEDS)}
        return length_v2.decide(rows, list(interval), load_plan(PLAN_LEN_V2)["decision"])

    def test_verdict_table(self):
        worse, helps, guard, none = (
            "LONGER IS WORSE",
            "LONGER HELPS",
            "NOT ADOPTED: GUARD",
            "NO USEFUL GAIN",
        )
        self.assertEqual({worse, helps, guard, none}, set(length_v2.BASE))
        cases = [
            (helps, dict(gain=1.0)),
            (helps, dict(gain=0.5, last=0.25)),  # both limits met exactly
            (helps, dict(gain=(3.0, 3.0, 1.0, 1.0, -0.5, -0.5))),  # no "all 6 seeds" rule
            (none, dict(gain=0.4375, last=1.0)),
            (none, dict(gain=1.0, last=0.1875)),
            (none, dict(gain=1.0, interval=(0.0, 2.0))),  # the interval must be above 0
            (none, dict(gain=0.0)),
            (none, dict(gain=-0.4375, interval=(-1.0, 0.1))),
            (none, dict(gain=0.25, N=-9.0)),  # a guard decides only after E1 to E3
            (guard, dict(gain=1.0, dominant=-1.5)),
            (guard, dict(gain=1.0, false_N=1.5)),
            (worse, dict(gain=-0.5, last=2.0)),
            (worse, dict(gain=-2.0, last=2.0, interval=(0.1, 2.0), N=-9.0)),
        ]
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                result = self.decide(**changes)
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["base_recipe"], "L16" if expected == helps else "L8")
                self.assertEqual("not shown to have converged" in result["note"], expected == helps)

    def test_guards_name_the_metric_and_its_false_alarm_rate(self):
        alarms = dict(dominant=31, N=18, sevenths_time=15, N_last=4)
        for key, limit in LIMITS.items():
            with self.subTest(key=key):
                exact = self.decide(gain=1.0, **{key: limit})
                self.assertEqual((exact["verdict"], exact["failed_guards"]), ("LONGER HELPS", {}))
                result = self.decide(gain=1.0, **{key: 1.5 * limit})
                self.assertEqual(result["verdict"], "NOT ADOPTED: GUARD")
                failed = dict(change=1.5 * limit, limit=limit, false_alarm=alarms.get(key, 0))
                self.assertEqual(result["failed_guards"], {key: failed})
                self.assertIn(f"{key} (false alarm about {alarms.get(key, 0)}%)", result["note"])
                self.assertEqual("do not call L16 harmful" in result["note"], key in alarms)
        both = self.decide(gain=1.0, N=-4.0, swd=-2.0)
        self.assertEqual(set(both["failed_guards"]), {"N", "swd"})
        self.assertNotIn("harmful", both["note"])
        self.assertNotIn("swd", self.decide(gain=1.0, N=-4.0, N_last=-4.0)["note"])

    def test_no_convergence_claim_while_the_interval_reaches_the_margin(self):
        for high, open_question in ((0.4375, False), (0.5, True), (0.9, True)):
            result = self.decide(gain=0.25, interval=(0.1, high))
            self.assertEqual(result["verdict"], "NO USEFUL GAIN")
            self.assertEqual("do not call F converged" in result["note"], open_question)

    def test_partial_matrix_gives_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            result = length_v2.evaluate_matrix(folder)
        self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 12))
        self.assertIn("L8 recipe of F-LEN-v1 stays", result["note"])
        self.assertFalse({"decision", "early_stopping", "report_only"} & set(result))


class StoppingOutcome(unittest.TestCase):
    """`stops`: share of the length used. `changes`: stopped minus selected, per arm."""

    def outcome(self, stops=0.75, **changes):
        plan = load_plan(PLAN_LEN_V2)
        rows, stopped, records = {}, {}, {}
        for index, seed in enumerate(SEEDS):
            rows[seed] = {arm: dict(BASE) for arm in ARMS_LEN_V2}
            for arm in ARMS_LEN_V2:
                updates = plan["arms"][arm]["updates"]
                share = stops.get(arm, 0.75) if isinstance(stops, dict) else stops
                share = share[index] if isinstance(share, tuple) else share
                stopped[seed, arm] = shifted(changes.get(arm, {}), index)
                del stopped[seed, arm]["N_last"]
                records[seed, arm] = dict(stop_update=round(share * updates))
        return length_v2.early_stopping(rows, stopped, records, plan, False)

    def test_outcome_table(self):
        costs, little, usable = "COSTS POINTS", "SAFE, SAVES LITTLE", "USABLE"
        worst, over = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0), (-1.125, 0.0, 0.0, 0.0, 0.0, 0.0)
        cases = [
            (usable, {}),
            (usable, dict(L8=dict(tetrads=-0.25), L16=dict(tetrads=-0.25))),  # exactly 0.25
            (usable, dict(L16=dict(tetrads=worst))),  # one seed at exactly 1.0
            (usable, dict(L16=dict(tetrads=2.0))),  # the stopped checkpoint may be better
            (usable, dict(stops=0.9)),  # exactly 10% saved
            (costs, dict(L8=dict(tetrads=-0.3125))),
            (costs, dict(L16=dict(tetrads=-0.3125))),
            (costs, dict(L16=dict(tetrads=over))),  # mean 0.19, but one seed above 1.0
            (little, dict(stops=dict(L8=0.95))),
            (little, dict(stops=dict(L16=0.95))),
            (little, dict(stops=1.0)),
            (little, dict(stops=dict(L16=(0.7, 1.0, 1.0, 0.8, 1.0, 1.0)))),  # 8.3% on average
            (usable, dict(stops=dict(L16=(0.7, 1.0, 1.0, 0.7, 1.0, 1.0)))),  # 10% on average
            (costs, dict(stops=1.0, L8=dict(tetrads=-0.3125))),  # points come first
        ]
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                self.assertEqual(self.outcome(**changes)["outcome"], expected)

    def test_guards_of_the_stopped_checkpoint(self):
        for key, limit in LIMITS.items():
            if key == "N_last":  # compares last checkpoints; it does not exist here
                continue
            for arm in ARMS_LEN_V2:
                with self.subTest(key=key, arm=arm):
                    exact = self.outcome(**{arm: {key: limit}})
                    self.assertEqual(exact["outcome"], "USABLE")
                    beyond = self.outcome(**{arm: {key: 1.5 * limit}})
                    self.assertEqual(beyond["outcome"], "COSTS POINTS")
        guards = self.outcome()["arms"]["L8"]["guards"]
        self.assertEqual(list(guards), ["G1", "G2", "G3", "G4", "G5a", "G5c"])

    def test_quantities(self):
        report = self.outcome(stops=dict(L16=0.7), L16=dict(tetrads=-0.125))["arms"]["L16"]
        self.assertEqual(report["updates_used"], [11200] * 6)
        self.assertAlmostEqual(report["mean_share_saved"], 0.3)
        self.assertEqual(report["loss"]["per_seed"], [0.125] * 6)
        self.assertEqual(report["hidden_cost"]["mean"], 49.5 - 49.875)  # last - stopped
        same = self.outcome()["arms"]["L8"]
        self.assertEqual(same["loss"]["per_seed"], [0.0] * 6)

    def test_the_hidden_cost_never_decides(self):
        plan = load_plan(PLAN_LEN_V2)
        rows = {s: {a: dict(BASE, last_tetrads=70.0) for a in ARMS_LEN_V2} for s in SEEDS}
        stopped = {(s, a): dict(BASE) for s in SEEDS for a in ARMS_LEN_V2}
        records = {(s, a): dict(stop_update=5600) for s in SEEDS for a in ARMS_LEN_V2}
        result = length_v2.early_stopping(rows, stopped, records, plan, False)
        self.assertEqual(result["outcome"], "USABLE")
        self.assertEqual(result["arms"]["L16"]["hidden_cost"]["mean"], 20.0)


class Caps(unittest.TestCase):
    def test_messages_name_the_limits_of_the_config(self):
        """The run stops at the first check of the clock; the text follows the study's own cap."""
        plan = load_plan(PLAN_LEN_V2)
        cases = [
            (dict(run_seconds=0.06, total_seconds=1e9), "0.001-minute run cap"),
            (dict(run_seconds=1e9, total_seconds=0.036), "1e-05 GPU-hour total cap"),
        ]
        for caps, message in cases:
            with tempfile.TemporaryDirectory() as folder, self.subTest(message=message):
                changed = dict(plan, caps=caps)
                with mock.patch.object(run, "load_plan", return_value=changed):
                    with self.assertRaisesRegex(TimeoutError, message):
                        run.run(PLAN_LEN_V2, None, "L8", SEEDS[0], Path(folder), smoke=True)


class Notebook(unittest.TestCase):
    def test_text_and_modules(self):
        path = ROOT / "notebooks/teachers/t05_f_len_16k.ipynb"
        cells = json.loads(path.read_text("utf-8"))["cells"]
        text = "\n".join("".join(c["source"]) for c in cells)
        for phrase in ("f-len-v2-results.zip", "exp/f-len-v2", "Nothing has to be uploaded"):
            self.assertIn(phrase, text)
        self.assertFalse(any(c.get("outputs") for c in cells))
        for stale in ("f-len-v1-results", "exp/f-len-v1", "18 runs", "20280120", "5 GPU"):
            self.assertNotIn(stale, text)
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        for word in ("tetrads", "selection", "f-aux", "install(", "--cache", "early_stop"):
            self.assertNotIn(word, code)
        self.assertEqual(code.count('"--plan", PLAN_LEN_V2'), 3)
        self.assertEqual(code.count('"--plan", str(PLAN_LEN_V2)'), 1)
        self.assertEqual(code.count("PLAN_LEN,"), 0)
        self.assertIn('"acr.experiments.f_aux.length_v2"', code)
        self.assertIn("test_f_len*.py", code)


if __name__ == "__main__":
    unittest.main()
