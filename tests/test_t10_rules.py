"""T10: locked numbers, naming the candidate, C-equal, every rule at its border, known scores."""

import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from test_s2a_heldout import TINY

from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json, write_json
from acr.experiments.f_aux.confirm import no_chord_seconds
from acr.experiments.f_pop import score as f_pop
from acr.experiments.t01.scoring import Scorer, cluster_bootstrap, evaluate
from acr.experiments.t10 import candidate, rules, scoring
from acr.experiments.t10.protocol import LOCKED, PLAN, Invalid, NotNamed, load_plan
from acr.models.btc import BTCFrame
from acr.vocabulary import QUALITIES

ROOT = Path(__file__).resolve().parents[1]
NOTE = "f1d02d0de271ea822f49f95faca0067847a7336ebfd0a0c3623b9d82c04d1f33"


class Config(unittest.TestCase):
    def test_pins_equal_the_committed_receipts(self):
        plan = load_plan(PLAN)
        t1, summary = read_json(plan["teacher"]["t1_plan"]), read_json(
            plan["sources"]["t1_summary"]
        )
        self.assertEqual((plan["note"]["sha256"], plan["locked"]["by"]), (NOTE, "PhatLavar"))
        self.assertEqual(plan["teacher"]["bundle_sha256"], t1["sources"]["f_bundle_sha256"])
        self.assertEqual(plan["teacher"]["checkpoint_sha256"], t1["sources"]["f_checkpoint_sha256"])
        self.assertEqual(plan["teacher"]["penalty"], summary["parameters"]["billboard"]["lambda"])
        self.assertEqual(plan["calibration"]["grid"], t1["selection"]["lambda_grid"])
        for split, name in (("billboard_dev", "teacher_dev"), ("billboard_test", "teacher_sealed")):
            systems = summary["splits"][split]["systems"]
            expected = dict(argmax=systems["A0"]["tetrads"], hmm=systems["H1"]["tetrads"])
            self.assertEqual(plan["replay"][name], expected)
        self.assertEqual(plan["sources"]["test_cache"], summary["test_cache"]["path"])
        calibration = summary["calibration"]["billboard"]
        self.assertEqual(
            plan["calibration"]["report_only"]["target_changes"],
            calibration["train_reference_changes"],
        )
        for key in ("resamples", "seed", "interval"):
            self.assertEqual(plan["bootstrap"][key], t1["bootstrap"][key])
        s2a = read_json("configs/student/s2a-test-scoring.json")
        self.assertEqual(plan["forbidden_paths"], s2a["forbidden_paths"])
        key = "test_cache_metadata_sha256"
        self.assertEqual(plan["sources"][key], s2a["sources"][key])

    def test_both_candidates_are_the_ones_of_the_two_studies(self):
        plan = load_plan(PLAN)
        old = read_json(plan["candidates"]["R"]["verdict"])["next_model"]
        rule = read_json(plan["candidates"]["P"]["plan"])["decision"]
        r, p = plan["candidates"]["R"], plan["candidates"]["P"]
        self.assertEqual((old["arm"], old["seed"]), ("R", r["seed"]))
        for state in (old, rule["if_not_adopted"]):
            self.assertEqual(state["last_state_sha256"], r["state_sha256"])
        self.assertEqual(p["seed"], rule["candidate_seed"])
        self.assertEqual({c["when"] for c in (p, r)}, {f_pop.ADOPT, f_pop.NOT})
        self.assertEqual((p["when"], r["when"]), (f_pop.ADOPT, f_pop.NOT))
        for chosen in (p, r):
            scalar = read_json(chosen["plan"])["normalization"]
            self.assertEqual(chosen["normalization"], {k: scalar[k] for k in ("mean", "std")})

    def test_changed_numbers_are_refused(self):
        def leaves(tree, path=()):
            for key, value in tree.items():
                yield from (
                    leaves(value, (*path, key)) if isinstance(value, dict) else [(*path, key)]
                )

        plan = load_plan(PLAN)
        cases = list(leaves(LOCKED))
        self.assertGreater(len(cases), 60)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            for keys in cases:
                changed = copy.deepcopy(plan)
                section = changed
                for key in keys[:-1]:
                    section = section[key]
                section[keys[-1]] = "changed"
                write_json(path, changed)
                with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "locked t10"):
                    load_plan(path)
            for section, key in (("decision", "R5"), ("candidates", "S"), ("dev_guards", "x")):
                changed = copy.deepcopy(plan)
                changed[section][key] = {}
                write_json(path, changed)
                with self.assertRaisesRegex(ValueError, section):
                    load_plan(path)
            changed = copy.deepcopy(plan)
            changed["decision"]["R4"]["maj"] = 5.0  # the limit before amendment 1
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, r"locked t10.*: decision\.R4\.maj$"):
                load_plan(path)
            changed = copy.deepcopy(plan)
            changed["decision"]["R4"]["min7"] = 2.0
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "R4"):
                load_plan(path)


# Candidate -----------------------------------------------------------------------------------


class Naming(unittest.TestCase):
    """F-POP-v1's verdict and its verification are invented here."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.plan = load_plan(PLAN)
        self.source = self.plan["candidate_source"]
        self.source.update(
            verdict=(self.folder / "verdict.json").as_posix(),
            verification=(self.folder / "result-verification.json").as_posix(),
            verdict_sha256_lf=None,
            verification_sha256_lf=None,
        )
        self.plan["candidates"]["P"].update(results_sha256=None, state_sha256=None)
        patch = mock.patch.object(candidate, "load_plan", lambda path: read_json(path))
        patch.start()
        self.addCleanup(patch.stop)
        self.path = self.folder / "plan.json"

    def verdict(self, name, **changes):
        adopted = name == f_pop.ADOPT
        chosen = self.plan["candidates"]["P" if adopted else "R"]
        state = "p" * 64 if adopted else chosen["state_sha256"]
        model = dict(protocol=chosen["protocol"], seed=chosen["seed"], last_state_sha256=state)
        value = dict(
            protocol="f-pop-v1",
            smoke=False,
            verdict=name,
            plan_sha256_lf=lf_sha256(self.source["plan"]),
            next_model=model,
            verdict_numbers={"20330110": dict(P=dict(tetrads=56.5))},
        )
        write_json(self.source["verdict"], dict(value, **changes))

    def verified(self, **changes):
        verdict = read_json(self.source["verdict"])["verdict"]
        record = dict(protocol="f-pop-v1", status="verified", verdict=verdict)
        record["verdict_sha256_lf"] = lf_sha256(self.source["verdict"])
        record["results_sha256"] = "z" * 64
        write_json(self.source["verification"], dict(record, **changes))

    def fill(self):
        write_json(self.path, self.plan)
        return candidate.fill(self.path)

    def refused(self, text, error=NotNamed):
        before = json.dumps(self.plan)
        with self.assertRaisesRegex(error, text):
            self.fill()
        self.assertEqual(read_json(self.path), json.loads(before))

    def test_the_real_config_names_nobody_before_the_verdict(self):
        source = read_json(ROOT / PLAN)["candidate_source"]
        if source["verdict_sha256_lf"] is None:
            with self.assertRaisesRegex(NotNamed, "pins are empty"):
                candidate.choose(load_plan(PLAN))

    def test_missing_invalid_or_unverified_verdicts_name_nobody(self):
        self.refused("verdict.json does not exist")
        self.verdict(f_pop.ADOPT)
        self.refused("result-verification.json does not exist")
        self.verified(status="received")
        self.refused("not verified: status")
        self.verified(verdict=f_pop.NOT)
        self.refused("not verified: verdict")
        self.verified(verdict_sha256_lf="0" * 64)
        self.refused("not verified: verdict_sha256_lf")
        for name in ("INVALID", "SMOKE_ONLY"):
            self.verdict(name)
            self.verified()
            self.refused(f"verdict is {name}: this study waits")
        for changes, text in (
            (dict(smoke=True), "full F-POP-v1 run"),
            (dict(protocol="f-mix-v1"), "full F-POP-v1 run"),
            (dict(plan_sha256_lf="0"), "another config"),
            (dict(next_model=dict(protocol="f-pop-v1", seed=1)), "another model"),
        ):
            self.verdict(f_pop.ADOPT, **changes)
            self.verified()
            self.refused(text)

    def test_adopted_names_p(self):
        self.verdict(f_pop.ADOPT)
        self.verified()
        chosen = self.fill()
        self.assertEqual((chosen["arm"], chosen["seed"]), ("P", 20330110))
        self.assertEqual(chosen["state_sha256"], "p" * 64)
        self.assertEqual(chosen["results_sha256"], "z" * 64)
        self.assertEqual(chosen["recorded_tetrads"], 56.5)
        self.plan = read_json(self.path)
        self.assertEqual(self.fill(), chosen)  # filling again changes nothing

    def test_not_adopted_names_r(self):
        self.verdict(f_pop.NOT)
        self.verified()
        chosen = self.fill()
        self.assertEqual((chosen["arm"], chosen["seed"]), ("R", 20320110))
        self.assertIsNone(read_json(self.path)["candidates"]["P"]["state_sha256"])
        recorded = read_json(chosen["verdict"])["verdict_numbers"]["20320110"]["R"]["tetrads"]
        self.assertEqual(chosen["recorded_tetrads"], recorded)

    def test_a_verdict_that_changes_later_is_refused(self):
        self.verdict(f_pop.NOT)
        self.verified()
        self.fill()
        self.plan = read_json(self.path)
        self.verdict(f_pop.ADOPT)
        self.verified()
        with self.assertRaisesRegex(Invalid, "changed after it was pinned"):
            candidate.choose(self.plan)
        self.refused("already holds other pins", ValueError)


class Loading(unittest.TestCase):
    def archive(self, folder, **identity):
        torch.manual_seed(3)
        model = BTCFrame(TINY)
        state = io.BytesIO()
        torch.save(dict(state_dict=model.state_dict(), update=8000), state)
        pin = state_sha256(model.state_dict())
        files = {
            "last.pt": state.getvalue(),
            "summary.json": json.dumps(dict(last_state_sha256=pin)).encode(),
            "NON-COMMERCIAL.txt": b"NON-COMMERCIAL",
        }
        who = dict(protocol="f-mix-v1", arm="R", seed=7, smoke=False, config=dict(model=TINY))
        run = dict(status="complete", identity=dict(who, **identity))
        run["artifact_sha256"] = {name: sha256_bytes(raw) for name, raw in files.items()}
        files["run.json"] = json.dumps(run).encode()
        path = Path(folder) / "f-mix-v1-results.zip"
        with zipfile.ZipFile(path, "w") as stream:
            for name, raw in files.items():
                stream.writestr("f-mix-v1-results/full/7/R/" + name, raw)
        scalar = dict(mean=0.4, std=0.7)
        chosen = dict(arm="R", seed=7, protocol="f-mix-v1", update=8000, normalization=scalar)
        return dict(
            chosen,
            results=path.as_posix(),
            results_sha256=sha256_file(path),
            state_sha256=pin,
        )

    def test_the_pinned_checkpoint_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder:
            chosen = self.archive(folder)
            system = candidate.load(chosen)
            self.assertEqual(state_sha256(system.model.state_dict()), chosen["state_sha256"])
            self.assertEqual((system.penalty, system.rights), (None, "NON-COMMERCIAL"))
            self.assertFalse(system.model.training)
            for change, text in (
                (dict(results_sha256="0"), "ZIP differs"),
                (dict(state_sha256="0"), "checkpoint differs"),
                (dict(update=7200), "checkpoint differs"),
                (dict(results="missing.zip"), "missing"),
            ):
                with self.assertRaisesRegex(Invalid, text):
                    candidate.load(dict(chosen, **change))
            for identity in (dict(smoke=True), dict(seed=8), dict(arm="C0")):
                with self.assertRaisesRegex(Invalid, "run record"):
                    candidate.load(self.archive(folder, **identity))


# Rules ---------------------------------------------------------------------------------------


class Calibration(unittest.TestCase):
    spec = LOCKED["calibration"]

    def find(self, count, target=1000):
        return rules.calibrate_equal(lambda values: [count(v) for v in values], target, self.spec)

    def test_smallest_penalty_within_one_percent(self):
        found = self.find(lambda v: round(3000 / (1 + v)))
        self.assertEqual(found["status"], "matched")
        self.assertTrue(990 <= found["changes"] <= 1010)
        smaller = [row for row in found["trace"] if row["penalty"] < found["penalty"]]
        self.assertTrue(all(row["changes"] > 1010 for row in smaller))
        self.assertEqual(sum(row["stage"] == "bisection" for row in found["trace"]), 12)

    def test_a_calmer_candidate_gets_argmax(self):
        for start in (989, 500, 1):
            found = self.find(lambda v, start=start: round(start / (1 + v)))
            self.assertEqual((found["status"], found["penalty"]), ("argmax", 0.0))
            self.assertEqual(found["changes"], start)
        for start in (990, 1000, 1010):  # inside the band without any smoothing
            found = self.find(lambda v, start=start: round(start / (1 + v)))
            self.assertEqual((found["status"], found["penalty"]), ("matched", 0.0))

    def test_every_other_mismatch_is_invalid(self):
        with self.assertRaisesRegex(Invalid, "unreached"):
            self.find(lambda v: 5000)
        with self.assertRaisesRegex(Invalid, "skipped_band"):
            self.find(lambda v: 5000 if v < 3.3 else 900)


class Decoder(unittest.TestCase):
    def keep(self, **change):
        base = dict(tetrads=50.0, seg=70.0, boundary_f1=40.0)
        found = {k: base[k] + change.get(k, 0.0) for k in base}
        return rules.keep_hmm(found, base, LOCKED["hmm_choice"])["keep"]

    def test_borders(self):
        self.assertTrue(self.keep())
        self.assertTrue(self.keep(tetrads=-0.5, seg=-1.0))
        self.assertFalse(self.keep(tetrads=-0.5625, boundary_f1=9))
        self.assertFalse(self.keep(seg=-1.0625, boundary_f1=9))
        self.assertFalse(self.keep(boundary_f1=-0.0625, tetrads=9))


def change(mean, low=None, high=None):
    return dict(
        mean=mean, interval=[mean - 1 if low is None else low, mean + 1 if high is None else high]
    )


def good():
    """Changes that pass every rule exactly at its minimum, or without any loss."""
    result = {name: change(0.0, -1.0, 1.0) for name in scoring.METRICS}
    result["tetrads"], result["sevenths"] = change(1.0, 0.01, 2.0), change(2.0, 0.01, 4.0)
    return result


LOSSES = {**LOCKED["decision"]["R3"], **LOCKED["decision"]["R4"]}


class Judgement(unittest.TestCase):
    rule = LOCKED["decision"]

    def judge(self, **changes):
        return rules.judge(dict(good(), **changes), self.rule)

    def test_exact_minimum_passes(self):
        found = self.judge()
        self.assertTrue(found["passed"])
        self.assertEqual((found["reasons"], found["warnings"]), ([], []))
        self.assertEqual(set(found["rules"]), {"R1", "R2", "R3", "R4"})

    def test_a_gain_needs_size_and_interval(self):
        for name, metric, need in (("R1", "tetrads", 1.0), ("R2", "sevenths", 2.0)):
            for bad in (
                change(need - 0.01, 0.5, 3.0),  # sure, but too small
                change(need + 3, 0.0, 9.0),  # large, but could be luck
                change(need + 3, -0.1, 9.0),
                change(-need, -3.0, -0.1),
            ):
                found = self.judge(**{metric: bad})
                self.assertFalse(found["passed"])
                self.assertEqual(len(found["reasons"]), 1)
                self.assertTrue(found["reasons"][0].startswith(name + ": " + metric))
                self.assertFalse(found["rules"][name]["holds"])

    def test_clear_loss_needs_both_and_luck_only_warns(self):
        names = {"boundary_f1", "seg", "maj", "major_chord", "min", "minor_chord", "dominant"}
        self.assertEqual(set(LOSSES), names | {"N", "false_N"})
        self.assertEqual((LOSSES["maj"], LOSSES["major_chord"], LOSSES["dominant"]), (3, 3, 0))
        for metric, limit in LOSSES.items():
            sign = 1 if metric == "false_N" else -1

            def bad(size, reach, sign=sign):
                """`size` to the bad side; `reach` is the interval's end nearest to 0."""
                ends = sorted((sign * reach, sign * (size + 5)))
                return dict(mean=sign * size, interval=ends)

            with self.subTest(metric=metric):
                found = self.judge(**{metric: bad(limit + 0.01, 0.01)})
                self.assertFalse(found["passed"])
                self.assertIn(metric, found["reasons"][0])
                self.assertEqual(found["warnings"], [])
                # Exactly the limit, however certain, is no loss and no warning.
                found = self.judge(**{metric: bad(limit, 0.01 if limit else 0.0)})
                self.assertTrue(found["passed"])
                self.assertEqual(found["warnings"], [])
                # Beyond the limit, but the interval reaches 0 or crosses it.
                for reach in (0.0, -2.0):
                    found = self.judge(**{metric: bad(limit + 4, reach)})
                    self.assertTrue(found["passed"])
                    self.assertIn(metric, found["warnings"][0])
                # The good side never counts.
                found = self.judge(**{metric: dict(mean=-sign * 30, interval=[-40, 40])})
                self.assertTrue(found["passed"])
                self.assertEqual(found["warnings"], [])

    def test_dev_guards(self):
        limits = LOCKED["dev_guards"]
        fine = dict(guitarset=change(-1.0, -2.0, -0.1), swd=change(-3.0, -7.0, 0.0))
        found = rules.judge(good(), self.rule, limits, fine)
        self.assertTrue(found["passed"])
        self.assertIn("swd", found["warnings"][0])
        for corpus in limits:
            lost = dict(fine, **{corpus: change(-1.01, -2.0, -0.01)})
            found = rules.judge(good(), self.rule, limits, lost)
            self.assertFalse(found["passed"])
            self.assertIn(f"guards: {corpus}", found["reasons"][0])

    def test_outcomes(self):
        passed, failed = self.judge(), self.judge(tetrads=change(0.5))
        found = rules.outcome(failed)
        self.assertEqual((found["verdict"], found["stage"]), ("KEEP", "dev gate"))
        self.assertIn("R1", found["reasons"][0])
        found = rules.outcome(passed, failed)
        self.assertEqual((found["verdict"], found["stage"]), ("KEEP", "sealed songs"))
        found = rules.outcome(passed, passed)
        self.assertEqual((found["verdict"], found["reasons"]), ("REPLACE", []))
        self.assertEqual(found["pending"], ["independent verification", "PhatLavar's final yes"])
        for arguments in ((passed,), (failed, passed)):
            with self.assertRaises(AssertionError):
                rules.outcome(*arguments)


# Scoring -------------------------------------------------------------------------------------


def song(labels, seconds=1.0):
    events = [dict(time=i * seconds, duration=seconds, value=v) for i, v in enumerate(labels)]
    return dict(events=events, duration=len(labels) * seconds)


def answer(labels, seconds=1.0):
    cuts = np.arange(len(labels) + 1) * seconds
    return np.stack([cuts[:-1], cuts[1:]], axis=1), list(labels)


class Scores(unittest.TestCase):
    TRUTH = ("C:maj", "C:7", "C:maj7", "A:min", "A:min7", "N", "D:maj", "G:7", "X", "E:min")
    SAID = ("C:7", "C:maj", "C:maj7", "A:min7", "A:min", "N", "N", "G:7", "N", "F:min")

    def measure(self, truth, said):
        references = {f"s{i}": song(t) for i, t in enumerate(truth)}
        scorer = Scorer(references, {}, [0.1, 0.2, 0.5])
        with mock.patch("acr.experiments.t01.scoring.quality_rows", lambda *a: []):
            timelines = {f"s{i}": answer(a) for i, a in enumerate(said)}
            return scoring.measure(scorer, timelines, 0.2), scorer, timelines

    def test_known_answers(self):
        found, _, _ = self.measure([self.TRUTH], [self.SAID])
        points = found["points"]
        expected = dict(
            tetrads=100 * 3 / 9,  # maj7, N and G:7; X does not count
            sevenths=100 * 2 / 4,
            maj=0.0,
            major_chord=100 * 4 / 5,  # all but D:maj, which was answered N
            min=0.0,
            minor_chord=100 * 2 / 3,  # E:min was answered with another root
            dominant=50.0,
            N=100.0,
            false_N=100 * 1 / 8,  # N answered on X is no false N
        )
        for name, value in expected.items():
            self.assertAlmostEqual(points[name], value, msg=name)

    def test_false_n_is_f_mix_v1s(self):
        with tempfile.TemporaryDirectory() as folder:
            intervals, labels = answer(self.SAID)
            text = "".join(f"{a} {b} {v}\n" for (a, b), v in zip(intervals, labels))
            (Path(folder) / "s.lab").write_text(text)
            row = no_chord_seconds(song(self.TRUTH), Path(folder), "s")
        scorer = Scorer({"s": song(self.TRUTH)}, {}, [0.2])
        found = scoring.type_seconds(scorer("s", *answer(self.SAID))[1])
        self.assertEqual(found["false_N"], [row["false_N"], row["reference_chord"]])

    def test_types_are_t1s_recall_also_for_slash_chords(self):
        truth = ("C:maj/2", "C:maj/3", "A:min/2", "A:min", "G:7/2", "N", "D:sus4(b7)", "F:maj")
        said = ("C:maj", "C:maj", "A:min", "A:min7", "G:7", "N", "D:maj", "F:7")
        references = {"s": song(truth)}
        support = {name: 1 for name in (*QUALITIES, "N", "X", "OOV")}
        found = scoring.measure(Scorer(references, support, [0.2]), {"s": answer(said)}, 0.2)
        recall = found["pooled"]["quality_recall"]
        for name, quality in (("maj", "maj"), ("min", "min"), ("dominant", "7"), ("N", "N")):
            self.assertAlmostEqual(found["points"][name], 100 * recall[quality])
        self.assertAlmostEqual(found["points"]["maj"], 100 * 2 / 3)
        self.assertEqual(
            (found["points"]["major_chord"], found["points"]["minor_chord"]), (100, 100)
        )

    def test_intervals_are_t1s_song_bootstrap(self):
        rng = np.random.default_rng(1)
        truth = [rng.permutation(self.TRUTH) for _ in range(12)]

        def noisy(share):
            return [[t if rng.random() < share else "N" for t in part] for part in truth]

        spec = dict(LOCKED["bootstrap"], resamples=500)
        first, scorer, a = self.measure(truth, noisy(0.8))
        second, _, b = self.measure(truth, noisy(0.5))
        found = scoring.compare(first, second, spec)
        with mock.patch("acr.experiments.t01.scoring.quality_rows", lambda *a: []):
            songs = {"a": evaluate(scorer, a)[0], "b": evaluate(scorer, b)[0]}
        units = {name: name for name in a}
        old = cluster_bootstrap(songs, units, [("a", "b")], spec, 0.2)["paired"]["a-b"]
        for name in ("tetrads", "boundary_f1", "seg"):
            np.testing.assert_allclose(found[name]["interval"], old[name])
            gap = first["points"][name] - second["points"][name]
            self.assertEqual(found[name]["mean"], gap)

    def test_an_undefined_metric_is_invalid(self):
        first, _, _ = self.measure([("C:maj", "N")] * 3, [("C:maj", "N")] * 3)
        with self.assertRaisesRegex(Invalid, "sevenths is not defined"):
            scoring.compare(first, first, LOCKED["bootstrap"])
        self.assertEqual(
            scoring.compare(first, first, LOCKED["bootstrap"], ("tetrads",))["tetrads"]["mean"], 0
        )


if __name__ == "__main__":
    os.chdir(ROOT)
    unittest.main()
