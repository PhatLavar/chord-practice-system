"""F-LEN-v1: locked numbers, lengths, shared draws, restart rule, verdict table, notebook."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.experiments.f_aux import check, confirm, export, length, run, score
from acr.experiments.f_aux.protocol import (
    ARMS_LEN,
    PLAN,
    PLAN_LEN,
    PLAN_V2,
    load_plan,
    refuse_protected,
)
from acr.training import loop

ROOT = Path(__file__).resolve().parents[1]
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
# F-AUX-v2, arm C0, seed 20270110: draw hashes saved by the returned Kaggle run.
V2_DRAWS = {
    800: "0b5a7d70d32c39897b6513d76b1f8e14a4d12a815d50aa89a475b8b82432a498",
    2000: "b26a644e9b19fe8fec386b540f04c7233d028ca13515a79f42ec4c4bd8722020",
}


class Config(unittest.TestCase):
    def test_the_rest_is_inherited_from_v2(self):
        plan, earlier = load_plan(PLAN_LEN), load_plan(PLAN_V2)
        self.assertEqual(
            plan["locked"]["protocol_notes"][0]["sha256"],
            "8817ff729db1b3f2972686a2aab3541d3a42fefa77b50522c391f55ab2ba5e83",
        )
        for key in ("normalization", "protected", "caps", "tools", "model_config"):
            self.assertEqual(plan[key], earlier[key], key)
        for section in ("training", "decision"):
            for key in set(plan[section]) & set(earlier[section]) - {"representative_seed"}:
                self.assertEqual(plan[section][key], earlier[section][key], key)
        self.assertEqual(plan["order"], ["C0", "L4", "L8"])
        self.assertEqual(plan["seeds"], list(range(20280110, 20280161, 10)))
        self.assertEqual(plan["tag"], "exp/f-len-v1")

    def test_seeds_share_no_generator(self):
        """The sampler uses seed + 0, 1, 2; earlier studies also used offsets 1000 and 2000."""
        own = [s + i for s in load_plan(PLAN_LEN)["seeds"] for i in range(3)]
        self.assertEqual(len(set(own)), 18)
        earlier = [s for p in (PLAN, PLAN_V2) for s in load_plan(p)["seeds"]]
        used = {s + offset + i for s in earlier for offset in (0, 1000, 2000) for i in range(3)}
        self.assertFalse(set(own) & used)

    def test_locked_numbers_are_enforced(self):
        plan = load_plan(PLAN_LEN)
        cases = [
            ("arms", "L4", dict(updates=5000, check_every=250)),
            ("arms", "L8", dict(updates=8000, check_every=200)),
            ("training", "updates", 2000),
            ("caps", "total_seconds", 1),
            ("normalization", "refit_check_tolerance", 1.0),
        ]
        numbers = {k: v for k, v in plan["decision"].items() if k != "primary"}
        cases += [("decision", key, 9.0) for key in numbers]
        for section, key, value in cases:
            changed = copy.deepcopy(plan)
            changed[section][key] = value
            self.refused(changed, section, key)
        # No clips, no pretraining; the pairing and restart rules cannot be switched off.
        for key in ("auxiliary", "extra", "pretraining", "pairing", "restart"):
            self.refused(dict(plan, **{key: dict(updates=500)}), key, key)

    def refused(self, changed, message, key):
        with tempfile.TemporaryDirectory() as folder, self.subTest(message=message, key=key):
            path = Path(folder) / "plan.json"
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, f"F-LEN-v1.*{message}"):
                load_plan(path)

    def test_each_study_has_its_own_scorer(self):
        scorers = {PLAN: score, PLAN_V2: confirm, PLAN_LEN: length}
        for plan, own in scorers.items():
            with tempfile.TemporaryDirectory() as folder:
                self.assertEqual(own.evaluate_matrix(folder, plan)["verdict"], "INVALID")
                for other in set(scorers.values()) - {own}:
                    name = own.__name__.replace(".", r"\.") + "$"
                    with self.assertRaisesRegex(ValueError, name):
                        other.evaluate_matrix(folder, plan)

    def test_only_studies_with_clips_need_the_clip_cache(self):
        arguments = ["run", "--arm", "C0", "--seed", "1", "--root", "x", "--plan"]
        with mock.patch.object(run, "run") as started:
            with mock.patch("sys.argv", [*arguments, str(PLAN_LEN)]):
                run.main()
            self.assertEqual(started.call_count, 1)
            with mock.patch("sys.argv", [*arguments, str(PLAN_V2)]), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    run.main()


class Lengths(unittest.TestCase):
    def setUp(self):
        self.plan = load_plan(PLAN_LEN)

    def test_learning_rate_at_every_boundary(self):
        expected = dict(
            C0=(1000, 1500, 2000),
            L4=(2000, 3000, 4000),
            L8=(4000, 6000, 8000),
        )
        for arm, (half, quarter, end) in expected.items():
            updates = run.settings_for(self.plan, False, arm)["updates"]
            self.assertEqual(updates, end)
            rates = {
                step: loop.learning_rate(self.plan["training"]["learning_rate"], step, updates)
                for step in (1, half, half + 1, quarter, quarter + 1, end)
            }
            values = (1e-4, 1e-4, 5e-5, 5e-5, 2.5e-5, 2.5e-5)
            self.assertEqual(list(rates.values()), list(values), arm)

    def test_every_arm_has_20_checks(self):
        for arm in ARMS_LEN:
            settings = run.settings_for(self.plan, False, arm)
            every, updates = settings["check_every"], settings["updates"]
            checks = [step for step in range(1, updates + 1) if step % every == 0]
            self.assertEqual((len(checks), checks[-1]), (20, updates))
            # Every arm has a check at the noise update and where its draws are compared.
            self.assertTrue({800, 2000} <= set(checks))
            self.assertEqual(4000 in checks, arm != "C0")
            smoke = run.settings_for(self.plan, True, arm)
            self.assertEqual(smoke["updates"] // smoke["check_every"], 4)

    def test_v2_draws_are_reproduced(self):
        """Section 7. The draws depend only on the seed and the number of windows."""
        songs = {c: range(SONG_WINDOWS[c]) for c in chroma.CORPORA}
        settings = run.settings_for(self.plan, False, "C0")
        streams = run.planned_streams(self.plan, "C0", 20270110, songs, None, settings)
        self.assertEqual(streams, dict(songs=V2_DRAWS[2000], extra=None))
        short = run.planned_streams(
            self.plan, "C0", 20270110, songs, None, dict(settings, updates=800)
        )
        self.assertEqual(short["songs"], V2_DRAWS[800])
        for arm in ("L4", "L8"):
            shared = run.planned_prefixes(self.plan, arm, 20270110, songs, False)
            self.assertEqual(shared["C0"], (2000, V2_DRAWS[2000]))

    def test_shared_draws(self):
        songs = {c: range(SONG_WINDOWS[c]) for c in chroma.CORPORA}
        for seed in self.plan["seeds"][:2]:
            full = {
                arm: run.planned_streams(
                    self.plan, arm, seed, songs, None, run.settings_for(self.plan, False, arm)
                )["songs"]
                for arm in ARMS_LEN
            }
            self.assertEqual(len(set(full.values())), 3)
            shared = {
                arm: run.planned_prefixes(self.plan, arm, seed, songs, False) for arm in ARMS_LEN
            }
            two, four = (2000, full["C0"]), (4000, full["L4"])
            self.assertEqual(shared["C0"], dict(L4=two, L8=two))
            self.assertEqual(shared["L4"], dict(C0=two, L8=four))
            self.assertEqual(shared["L8"], dict(C0=two, L4=four))


def fake_run(folder, status="complete", **history):
    folder.mkdir(parents=True)
    record = dict(status=status, elapsed_seconds=5.0, initial_state_sha256="w", streams={})
    record["streams"] = dict(songs="unused", extra=None)
    write_json(folder / "run.json", record)
    rows = [dict(phase="training", update=int(k[1:]), songs_sha256=v) for k, v in history.items()]
    write_json(folder / "history.json", rows)


class PairingAndRestart(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def test_pairing_compares_shared_draws(self):
        fake_run(self.root / "1/C0", u1000="x", u2000="two")
        fake_run(self.root / "1/L8", u2000="two", u4000="four")
        good = dict(C0=(2000, "two"), L8=(4000, "four"))
        streams = dict(songs="own", extra=None)

        def pair(initial, prefixes):
            run.check_pairing(self.root, 1, "L4", initial, streams, ARMS_LEN, prefixes)

        pair("w", good)
        with self.assertRaisesRegex(ValueError, "Initial weights"):
            pair("other", good)
        for arm, value in (("C0", (2000, "x")), ("L8", (4000, "x"))):
            with self.assertRaisesRegex(ValueError, f"draws differ from arm {arm}"):
                pair("w", {**good, arm: value})

    def test_an_unfinished_seed_restarts_whole(self):
        seed = self.root / "1"
        run.restart_seed(seed, ARMS_LEN, "C0", None)  # nothing there yet
        fake_run(seed / "C0")
        run.restart_seed(seed, ARMS_LEN, "L4", None)  # the next arm of the same go
        fake_run(seed / "L4", status="failed")
        for arm in ("L4", "L8"):
            with self.assertRaisesRegex(ValueError, "whole seed again from arm C0"):
                run.restart_seed(seed, ARMS_LEN, arm, "session ended")
        with self.assertRaisesRegex(ValueError, "restart-cause"):
            run.restart_seed(seed, ARMS_LEN, "C0", " ")
        run.restart_seed(seed, ARMS_LEN, "C0", "session ended")
        self.assertFalse(seed.exists())
        kept = self.root / "1.stopped-1"
        self.assertEqual(read_json(kept / "stop-cause.json")["cause"], "session ended")
        self.assertEqual(run.spent_seconds(self.root), 10.0)  # stopped runs still count
        for arm in ARMS_LEN:
            fake_run(seed / arm)
        for arm in ARMS_LEN:
            run.restart_seed(seed, ARMS_LEN, arm, "a cause changes nothing now")
        self.assertTrue(seed.exists())

    def test_a_seed_between_two_arms_is_unfinished_too(self):
        fake_run(self.root / "1/C0")
        run.restart_seed(self.root / "1", ARMS_LEN, "C0", "stopped between two runs")
        self.assertTrue((self.root / "1.stopped-1/C0/run.json").is_file())


BASE = dict(tetrads=50.0, last_tetrads=49.5, guitarset=40.0, swd=60.0, maj=78.0, min=50.0)
BASE.update(dominant=3.0, sevenths_time=1.0, N=53.0, N_last=52.0, false_N=2.0)


def matrix(**changes):
    """Six seeds of the verdict numbers; changes[arm] = {key: offset from the base}."""
    rows = {}
    for index in range(6):
        rows[index] = {arm: dict(BASE) for arm in ARMS_LEN}
        for arm, offsets in changes.items():
            for key, offset in offsets.items():
                value = offset[index] if isinstance(offset, tuple) else offset
                rows[index][arm][key] += value
    return rows


def up(gain, last=None, **others):
    return dict(tetrads=gain, last_tetrads=gain if last is None else last, **others)


class Verdict(unittest.TestCase):
    def decide(self, l4=(0.5, 2.0), l8=(0.5, 2.0), **changes):
        intervals = {"L4-C0": list(l4), "L8-C0": list(l8)}
        return length.decide(matrix(**changes), intervals, load_plan(PLAN_LEN)["decision"])

    def test_verdict_table(self):
        flat, improving, unsafe, late, none = (
            "LONGER HELPS, FLAT",
            "LONGER HELPS, STILL IMPROVING",
            "LONGER HELPS, L8 UNSAFE",
            "LATE GAIN",
            "NO USEFUL GAIN",
        )
        crossing = (-0.1, 2.0)
        cases = [
            # Step 1 passes; step 2 decides.
            (flat, dict(L4=up(1.5), L8=up(1.5))),
            (flat, dict(L4=up(1.0, 0.5), L8=up(1.25))),  # both limits met exactly
            (flat, dict(L4=up(1.5), L8=up(-5.0))),  # a bad L8 does not harm L4
            (flat, dict(L4=up(1.5), L8=up(1.75, N=-9.0))),  # below +0.5 comes first
            (improving, dict(L4=up(1.5), L8=up(2.0))),
            (improving, dict(L4=up(1.5), L8=up(2.0), l8=crossing)),  # step 2 has no interval rule
            (unsafe, dict(L4=up(1.5), L8=up(2.0, N=-3.5))),
            (unsafe, dict(L4=up(1.5), L8=up(2.0, false_N=1.5))),
            # Step 1 fails without harm: E1 (mean, one seed), E2, E3.
            (none, dict(L4=up(0.9), L8=up(0.9))),
            (none, dict(L4=up((3.0, 3.0, 3.0, 3.0, 3.0, 0.0)), L8=up(0.9))),
            (none, dict(L4=up(1.5), L8=up(0.9), l4=crossing)),
            (none, dict(L4=up(1.5, 0.25), L8=up(0.9))),
            (late, dict(L4=up(0.9), L8=up(1.5))),
            (late, dict(L4=up(1.5, 0.25), L8=up(1.5))),
            (none, dict(L4=up(0.9), L8=up(1.5, 0.25))),
            (none, dict(L4=up(0.9), L8=up(1.5), l8=crossing)),
            (none, dict(L4=up(0.9), L8=up(1.5, swd=-1.5))),
            # Harm comes before everything else.
            ("HARM", dict(L4=up(-1.0), L8=up(3.0))),
            ("HARM", dict(L4=up(1.5, N=-3.5), L8=up(3.0))),
            (none, dict(L4=up(-0.75), L8=up(0.5))),
        ]
        recipes = {flat: "L4", improving: "L8", unsafe: "L4", late: "C0", none: "C0"}
        self.assertEqual({v for v, _ in cases}, set(length.BASE))
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                result = self.decide(**changes)
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["base_recipe"], recipes.get(expected, "C0"))
                self.assertEqual("step_2" in result, expected in (flat, improving, unsafe))
                self.assertEqual("late_gain" in result, expected in (late, none))
                self.assertEqual(
                    "not shown to have converged" in result["note"], expected == improving
                )

    def test_guards_compare_with_c0(self):
        limits = dict(guitarset=-1.0, swd=-1.0, maj=-3.0, min=-3.0, dominant=-1.0)
        limits.update(sevenths_time=-1.0, N=-3.0, N_last=-3.0, false_N=1.0)
        for key, limit in limits.items():
            for factor, holds in ((1.0, True), (1.5, False)):
                with self.subTest(key=key, holds=holds):
                    changed = {key: limit * factor}
                    result = self.decide(L4=up(1.5, **changed), L8=up(1.5))
                    self.assertEqual(result["verdict"] == "HARM", not holds)
                    result = self.decide(L4=up(1.5), L8=up(2.0, **changed))
                    self.assertEqual(result["step_2"]["guards_hold"], holds)
            # L8 is guarded against C0, not against a better L4.
            result = self.decide(L4=up(1.5, **{key: -limit * 9}), L8=up(2.0))
            self.assertEqual(result["verdict"], "LONGER HELPS, STILL IMPROVING")

    def test_no_convergence_claim_while_the_interval_reaches_the_margin(self):
        for high, open_question in ((0.99, False), (1.0, True)):
            result = self.decide(L4=up(0.5), L8=up(0.5), l4=(0.1, high))
            self.assertEqual("do not call F converged" in result["note"], open_question)

    def test_partial_matrix_gives_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            result = length.evaluate_matrix(folder)
        self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 18))
        self.assertFalse({"decision", "report_only"} & set(result))


class EarlierStudies(unittest.TestCase):
    """The shared decision code still gives the published verdicts, from the published numbers."""

    def test_v2_decision(self):
        old = read_json(ROOT / "reports/teachers/f-aux-v2/verdict.json")
        interval = old["decision"]["song_interval_95"]
        rule = load_plan(PLAN_V2)["decision"]
        self.assertEqual(confirm.decide(old["verdict_numbers"], interval, rule), old["decision"])

    def test_v1_decision(self):
        old = read_json(ROOT / "reports/teachers/f-aux-v1/verdict.json")
        for arm, key in (("M", "primary"), ("P", "secondary_P")):
            decision = score.decide(
                arm, old["verdict_numbers"], old[key]["song_interval_95"], load_plan()["decision"]
            )
            self.assertEqual(decision, old[key])


class Reports(unittest.TestCase):
    def setUp(self):
        self.plan = load_plan(PLAN_LEN)

    def history(self, losses, states="same"):
        def rows(arm):
            return [
                dict(update=u, training_loss=v, selection=30.0 + len(arm), state_sha256=states)
                for u, v in losses.items()
            ]

        return {(s, a): rows(a) for s in self.plan["seeds"] for a in ARMS_LEN}

    def test_overfitting_flag(self):
        rows = {
            s: {a: dict(tetrads=50.0, last_tetrads=49.0) for a in ARMS_LEN}
            for s in self.plan["seeds"]
        }
        for row in rows.values():
            row["L4"]["last_tetrads"] = 49.25  # below the limit of 1.0
        chosen = {(s, a): 800 for s in rows for a in ARMS_LEN}
        falling = length.overfitting(rows, self.history({800: 2.0, 2000: 1.5}), chosen, self.plan)
        self.assertEqual(
            {a: v["raised"] for a, v in falling.items()}, dict(C0=True, L4=False, L8=True)
        )
        self.assertAlmostEqual(falling["L8"]["loss_change_after_selection"]["mean"], -0.5)
        rising = length.overfitting(rows, self.history({800: 2.0, 2000: 2.5}), chosen, self.plan)
        self.assertFalse(any(v["raised"] for v in rising.values()))

    def test_early_noise(self):
        result = length.early_noise(self.history({800: 2.0}), self.plan, 800)
        self.assertEqual(result["largest_spread"], 0.0)
        self.assertTrue(all(v["identical_weights"] for v in result["seeds"].values()))
        history = self.history({800: 2.0})
        history[20280120, "L8"][0].update(selection=33.5, state_sha256="other")
        result = length.early_noise(history, self.plan, 800)
        self.assertEqual(result["largest_spread"], 1.5)
        self.assertFalse(result["seeds"]["20280120"]["identical_weights"])
        self.assertIn("Billboard", result["not_available"])

    def test_influence_uses_the_primary_contrast(self):
        low, high = dict(a=[50.0, 100.0], b=[50.0, 100.0]), dict(a=[54.0, 100.0], b=[50.0, 100.0])
        songs = dict(C0=[low] * 6, L4=[high] * 6, L8=[low] * 6)
        result = confirm.influence(songs, 1.0, length.CONTRASTS[0], length.CONTRASTS)
        entry = result["lowest_gain_without"]
        self.assertEqual((entry["song"], entry["thin"]), ("a", True))
        self.assertEqual(set(entry["contrasts"]), {"L4-C0", "L8-L4", "L8-C0"})


class SongCheck(unittest.TestCase):
    def test_refit_and_song_cache_report(self):
        plan = load_plan(PLAN_LEN)
        song = dict(x=np.zeros((4, 24), dtype=np.float32))
        found = dict(plan["earlier_song_cache"]["metadata_sha256"], swd="other")
        data = dict(cache_metadata_sha256=found)
        data.update({p: {c: dict(a=song) for c in chroma.CORPORA} for p in ("train", "validation")})
        with (
            mock.patch.object(check, "check_tools"),
            mock.patch.object(check, "read_json", return_value={}),
            mock.patch.object(check, "load_songs", return_value=(data, dict(mean=0.0))),
        ):
            result = check.song_check(plan)
            self.assertEqual(
                result["same_song_cache_as"]["corpora"],
                dict(guitarset=True, swd=False, billboard=True),
            )
            song["x"][0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                check.song_check(plan)

    def test_another_normalization_stops(self):
        plan, song = load_plan(PLAN_LEN), dict(x=np.zeros((4, 24)))
        data = dict(train={c: dict(a=song) for c in chroma.CORPORA})
        for shift, stops in ((0.0, False), (1e-5, True)):
            fitted = dict(mean=shift, std=1.0)
            with (
                mock.patch.object(check, "load_inputs", return_value=data),
                mock.patch.object(check, "refit", return_value=fitted),
            ):
                if stops:
                    with self.assertRaisesRegex(ValueError, "normalization"):
                        check.load_songs(plan)
                else:
                    self.assertEqual(check.load_songs(plan)[1], dict(mean=0.0, std_minus_one=0.0))


class ProtectedData(unittest.TestCase):
    def test_protected_recordings_are_refused(self):
        plan = load_plan(PLAN_LEN)
        self.assertEqual(plan["protected"]["guitarset_players"], ["04"])
        self.assertEqual(plan["protected"]["billboard_partitions"], ["test", "train_hidden"])
        refuse_protected(plan, {c: chroma.roster(c, False) for c in chroma.CORPORA})
        with (ROOT / "splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            split = {r["partition"]: r["id"] for r in csv.DictReader(stream)}
        cases = [dict(guitarset={"04_BN1-129-Eb_comp": "validation"}), dict(swd={"x": "test"})]
        cases += [dict(billboard={split[p]: "train"}) for p in ("test", "train_hidden")]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                refuse_protected(plan, case)
            # The runner and the song check stop before any recording is opened.
            with (
                mock.patch.object(chroma, "roster", lambda c, _: case.get(c, {})),
                mock.patch.object(check, "load_inputs") as opened,
            ):
                with self.assertRaises(ValueError):
                    check.load_songs(plan)
                opened.assert_not_called()


class AttachedInputs(unittest.TestCase):
    def test_other_studies_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root, work = Path(folder) / "input", Path(folder) / "work"
            old = root / "old/f-aux-v2-results"
            done = old / "full/20270110/C0/run.json"
            done.parent.mkdir(parents=True)
            write_json(done, dict(status="complete"))
            pin = hashlib.sha256(done.read_bytes()).hexdigest()
            files = {"full/20270110/C0/run.json": pin}
            write_json(old / "export_manifest.json", dict(protocol="f-aux-v2", files=files))
            for name in ("f-aux-v1-inputs", "f-aux-v2-results"):
                with zipfile.ZipFile(root / f"{name}.zip", "w") as archive:
                    archive.writestr(f"{name}/manifest.json", "{}")
            self.assertEqual(export.restore(root, work, PLAN_LEN), [])
            self.assertFalse((work / "full").exists())


class Notebook(unittest.TestCase):
    def test_text_and_modules(self):
        path = ROOT / "notebooks/teachers/t04_f_len.ipynb"
        cells = json.loads(path.read_text("utf-8"))["cells"]
        text = "\n".join("".join(c["source"]) for c in cells)
        for phrase in ("f-len-v1-results.zip", "exp/f-len-v1", "Nothing has to be uploaded"):
            self.assertIn(phrase, text)
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        for word in ("tetrads", "selection", "f-aux", "PLAN_V2", "install(", "parity", "--cache"):
            self.assertNotIn(word, code)
        self.assertEqual(code.count('"--plan", PLAN_LEN'), 3)
        self.assertEqual(code.count('"--plan", str(PLAN_LEN)'), 1)
        self.assertIn("test_f_len*.py", code)


if __name__ == "__main__":
    unittest.main()
