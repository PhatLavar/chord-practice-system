"""T10 end to end on invented songs: order, sealed songs, verdicts, rehearsal and export.

The networks here are look-up tables: each song's features already hold both systems' answers.
Labels are pickled objects in every cached song, so any read of them would fail.
"""

import copy
import itertools
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from acr.common.hashing import sha256_file, state_sha256
from acr.common.io import read_json, write_json
from acr.experiments.s2a import heldout, verify
from acr.experiments.t01 import guard
from acr.experiments.t01.scoring import Scorer, evaluate
from acr.experiments.t10 import export, run
from acr.experiments.t10.candidate import RIGHTS, System
from acr.experiments.t10.protocol import PLAN, Invalid, load_plan
from acr.experiments.t10.sealed import SealedGuard, SealedSongs
from acr.models.btc import btc_symbols
from acr.vocabulary import QUALITIES

ROOT = Path(__file__).resolve().parents[1]
IDS = {symbol: i for i, symbol in enumerate(btc_symbols(torch.arange(170)))}
TYPES = ("maj", "min", "7", "min7", "maj7", "N")
ROOTS = ("C", "D", "E", "F", "G", "A")
SAME = dict(mean=0.0, std=1.0)
SPLITS = {"billboard_train": 4, "billboard_dev": 6, "sealed": 6}
SPLITS |= {f"{c}_{part}": 3 for c in ("guitarset", "swd") for part in ("train", "dev")}


class Table(torch.nn.Module):
    """Reads (answer, strength) of one system from the features."""

    feature_size = 24

    def __init__(self, config):
        super().__init__()
        self.column = torch.nn.Parameter(torch.tensor(float(config["column"])))

    def forward(self, x):
        column = int(self.column)
        logits = torch.zeros(len(x), 170, x.shape[2])
        answers = x[:, column : column + 1].round().long()
        return logits.scatter_(1, answers, x[:, column + 1 : column + 2])


def symbol(root, quality):
    return "N" if quality == "N" else f"{root}:{quality}"


def make_song(rng, new):
    """(features at the raw rate, reference). new: how the candidate answers here."""
    truth = [(ROOTS[rng.integers(6)], q) for q in rng.permutation(TYPES * 2)]
    lengths = rng.integers(9, 14, len(truth))
    frames = np.repeat(np.arange(len(truth)), lengths)
    x = np.zeros((len(frames), 24), dtype=np.float32)
    simple = {"7": "maj", "maj7": "maj", "min7": "min"}
    for column, right in ((0, False), (2, new == "good")):
        said = [symbol(r, q if right else simple.get(q, q)) for r, q in truth]
        x[:, column] = [IDS[said[i]] for i in frames]
        x[:, column + 1] = 12.0
        for start in np.r_[0, np.cumsum(lengths)[:-1]]:  # one wrong frame inside each chord
            x[start + 4, column : column + 2] = IDS["A#:dim"], rng.uniform(0.5, 14)
    if new == "calm":
        x[:, 2:4] = IDS["C:maj"], 12.0
    starts = np.r_[0, np.cumsum(lengths)] * 0.25
    events = [
        dict(time=float(a), duration=float(b - a), value=symbol(*chord))
        for a, b, chord in zip(starts, starts[1:], truth)
    ]
    return np.repeat(x, 2, axis=0), dict(events=events, duration=float(starts[-1]))


class Sources:
    """Stands in for `LocalSources`; the sealed songs are not in here."""

    def __init__(self, folder, plan):
        self.root, self.plan = folder, plan
        self.models = {"T": Table(dict(column=0)), "candidate": Table(dict(column=2))}
        states = {name: state_sha256(m.state_dict()) for name, m in self.models.items()}
        self.chosen = dict(arm="R", seed=1, state_sha256=states["candidate"], when="x")

    def systems(self, checks):
        checks.record("invented", True)
        penalty, column = self.plan["teacher"]["penalty"], dict(column=2)
        new, state = self.models["candidate"].eval(), self.chosen["state_sha256"]
        old = self.models["T"].eval()
        return dict(
            T=System("T", old, SAME, state_sha256(old.state_dict()), penalty),
            candidate=System("R", new, SAME, state, config=column, rights="NON-COMMERCIAL"),
        )

    def folder(self, split):
        return self.root / split

    def references(self, split):
        return read_json(self.root / split / "references.json")

    def frame_labels(self, split):
        return {rid: np.arange(48) // 4 for rid in self.references(split)}


class Fixture:
    def __init__(self, folder, new="good", sealed=None):
        self.folder = Path(folder)
        rng = np.random.default_rng(7)
        for split, count in SPLITS.items():
            target, references = self.folder / split, {}
            target.mkdir()
            for i in range(count):
                kind = sealed if split == "sealed" and sealed else new
                x, references[f"{split}{i}"] = make_song(rng, kind)
                labels = np.array([object()] * len(x))
                times = (np.arange(len(x)) * 0.125).astype(np.float32)
                np.savez(target / f"{split}{i}.npz", x=x, times=times, y=labels)
            write_json(target / "references.json", references)
            if split != "sealed":
                write_json(target / "metadata.json", dict(identity=dict(tools=dict(nnls="1"))))
        self.sealed = self.folder / "sealed"
        self.ids = [f"sealed{i}" for i in range(SPLITS["sealed"])]
        artifacts = {name: sha256_file(self.sealed / name) for name in os.listdir(self.sealed)}
        write_json(self.sealed / "metadata.json", dict(status="complete"))
        summary = self.folder / "t1.json"
        pinned = dict(path=self.sealed.as_posix(), artifact_sha256=artifacts)
        write_json(summary, dict(test_cache=pinned))
        self.plan = copy.deepcopy(load_plan(PLAN))
        self.plan["sources"].update(
            t1_summary=summary.as_posix(),
            test_cache=self.sealed.as_posix(),
            test_cache_metadata_sha256=sha256_file(self.sealed / "metadata.json"),
        )
        self.plan["data"]["test_recordings"] = len(self.ids)
        self.plan["bootstrap"] = dict(self.plan["bootstrap"], resamples=400)
        out = self.folder / "out"
        self.plan["outputs"] = dict(
            analysis=(out / "analysis").as_posix(),
            invalid=(out / "invalid").as_posix(),
            verification=(out / "result-verification.json").as_posix(),
            bundle=(out / "teacher-v2.zip").as_posix(),
        )
        self.plan["test_guard"] = dict(ledger=(out / "test-ledger.json").as_posix())
        self.out, self.ledger = out, out / "test-ledger.json"
        self.sources = Sources(self.folder, self.plan)
        systems = self.sources.systems(verify.Checks())
        for name, split in (("teacher_dev", "billboard_dev"), ("teacher_sealed", "sealed")):
            old, penalty = systems["T"], systems["T"].penalty
            pins = dict(argmax=self.tetrads(old, split), hmm=self.tetrads(old, split, penalty))
            self.plan["replay"][name] = pins
        recorded = self.tetrads(systems["candidate"], "billboard_dev")
        self.sources.chosen["recorded_tetrads"] = recorded

    def tetrads(self, system, split, penalty=None):
        references = self.sources.references(split)
        timelines = run.decode(run.infer(system, self.folder / split, references), penalty)
        support = {name: 1 for name in (*QUALITIES, "N", "X", "OOV")}
        return evaluate(Scorer(references, support, [0.2]), timelines)[1]["tetrads"]

    def patched(self, dirty=False):
        real = run.frozen_code

        def frozen(path):
            return dict(real(path), dirty=dirty)

        stack = mock.patch.multiple(run, frozen_code=frozen)
        roster = mock.patch.object(
            heldout.holdout, "representatives", lambda split, part: sorted(self.ids)
        )
        return stack, roster, mock.patch("builtins.print")

    def full(self, dirty=False, **options):
        a, b, c = self.patched(dirty)
        with a, b, c:
            return run.full(PLAN, self.plan, self.sources, **options)


class EndToEnd(unittest.TestCase):
    def fixture(self, *arguments, **options):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Fixture(folder.name, *arguments, **options)

    def assert_closed(self, f, summary):
        """No ledger, and not one open below the sealed folder, not even for hashing."""
        self.assertFalse(f.ledger.exists())
        access = summary["access"]
        counts = [access[k] for k in ("hash_before_ledger", "read_before_ledger", "after_ledger")]
        self.assertEqual((counts, access["refused"]), ([0, 0, 0], []))
        self.assertFalse(access["gate_passed"] or access["ledger_written"])
        self.assertFalse(summary["sealed_opened"])

    def test_replace_opens_the_sealed_songs_once(self):
        f = self.fixture()
        summary = f.full()
        self.assertEqual((summary["verdict"], summary["reasons"]), ("REPLACE", []))
        self.assertEqual(summary["pending"], ["independent verification", "PhatLavar's final yes"])
        self.assertEqual(summary["calibration"]["C-equal"]["status"], "matched")
        self.assertEqual(summary["decoder"]["decoder"], "viterbi")
        systems = summary["systems"]
        four = {"T argmax", "T + HMM", "candidate argmax", "candidate system"}
        self.assertEqual(set(systems["sealed"]), four)
        ledger = read_json(f.ledger)
        self.assertEqual(ledger["test_recordings"], f.ids)
        frozen = ledger["frozen_parameters"]["systems"]["candidate"]
        self.assertEqual(frozen["penalty"], summary["decoder"]["penalty"])
        self.assertEqual(frozen["state_sha256"], f.sources.chosen["state_sha256"])
        access = summary["access"]
        self.assertEqual(access["read_before_ledger"], 0)
        self.assertEqual(access["hash_before_ledger"], len(f.ids) + 2)
        self.assertGreater(access["after_ledger"], 0)
        self.assertEqual(
            sorted(p.name for p in (f.out / "analysis").iterdir()),
            ["recordings.csv", "run.json", "summary.json"],
        )
        # A second opening is refused, also when the analysis is moved away.
        with self.assertRaises(guard.TestAlreadyOpened):
            f.full()
        (f.out / "analysis").rename(f.out / "moved")
        with self.assertRaises(guard.TestAlreadyOpened):
            f.full()
        access = SealedGuard([], f.sealed)
        access.pass_gate(dict(passed=True))
        songs = SealedSongs(f.plan, access)
        songs.ids = f.ids
        with self.assertRaises(guard.TestAlreadyOpened):
            songs.open({})
        self.assertFalse(access.ledger_written)

    def test_failed_dev_gate_never_touches_the_sealed_songs(self):
        f = self.fixture("like T")
        shutil.rmtree(f.sealed)  # the study does not even notice
        with mock.patch.object(heldout, "check_test_cache") as check:
            summary = f.full()
        check.assert_not_called()
        self.assertEqual((summary["verdict"], summary["stage"]), ("KEEP", "dev gate"))
        self.assertTrue(summary["reasons"][0].startswith("R1: tetrads"))
        self.assertTrue(summary["reasons"][1].startswith("R2: sevenths"))
        self.assert_closed(f, summary)
        self.assertNotIn("sealed", summary["systems"])
        with self.assertRaisesRegex(FileExistsError, "Preserve"):
            f.full()

    def test_a_loss_on_the_sealed_songs_keeps_t(self):
        f = self.fixture("good", sealed="like T")
        summary = f.full()
        self.assertEqual((summary["verdict"], summary["stage"]), ("KEEP", "sealed songs"))
        self.assertTrue(summary["dev_gate"]["passed"])
        self.assertTrue(f.ledger.exists())

    def test_a_calm_candidate_goes_on_without_hmm(self):
        f = self.fixture("calm")
        summary = f.full()
        self.assertEqual(summary["calibration"]["C-equal"]["status"], "argmax")
        decoder = summary["decoder"]
        self.assertEqual((decoder["decoder"], decoder["penalty"]), ("argmax", None))
        self.assertEqual(summary["verdict"], "KEEP")

    def test_a_dropped_hmm_means_argmax_everywhere(self):
        f = self.fixture()
        rule = f.plan["decision"]  # wide limits: plain argmax is noisy here
        for name in ("R3", "R4"):
            rule[name] = dict.fromkeys(rule[name], 100.0)
        dropped = dict(keep=False, checks={}, change=dict(boundary_f1=-1.0))
        with mock.patch.object(run.rules, "keep_hmm", return_value=dropped):
            summary = f.full()
        self.assertEqual(summary["decoder"]["decoder"], "argmax")
        sealed = summary["systems"]["sealed"]
        self.assertEqual(sealed["candidate system"], sealed["candidate argmax"])
        self.assertIsNone(
            read_json(f.ledger)["frozen_parameters"]["systems"]["candidate"]["penalty"]
        )

    # INVALID

    def invalid(self, f, text, **options):
        summary = f.full(**options)
        self.assertEqual(summary["verdict"], "INVALID")
        self.assertRegex(summary["reasons"][0], text)
        return summary

    def test_dev_replays(self):
        for owner, change in (("T argmax", "argmax"), (r"T \+ HMM", "hmm"), ("candidate", None)):
            f = self.fixture()
            if change:
                f.plan["replay"]["teacher_dev"][change] += 0.051
            else:
                f.sources.chosen["recorded_tetrads"] += 0.051
            summary = self.invalid(f, owner + ".* does not repeat")
            self.assert_closed(f, summary)
            self.assertNotIn("systems", summary)
            self.assertFalse((f.out / "invalid/1/recordings.csv").exists())
        f.sources.chosen["recorded_tetrads"] -= 0.002  # 0.049 away: allowed
        self.assertEqual(f.full()["verdict"], "REPLACE")

    def test_unmatched_calibration(self):
        f = self.fixture()
        with mock.patch.object(
            run, "change_counter", lambda items: lambda values: [9999] * len(values)
        ):
            summary = self.invalid(f, "C-equal is unmatched")
        self.assert_closed(f, summary)

    def test_time_limit_before_the_opening(self):
        f = self.fixture()
        clock = itertools.count(0, 3600)
        summary = self.invalid(f, "h used, at most 4 h", clock=lambda: next(clock))
        self.assertFalse(f.ledger.exists())
        self.assertEqual(summary["access"]["read_before_ledger"], 0)
        self.assertEqual(f.full()["verdict"], "REPLACE")  # an unopened study may be repeated
        self.assertTrue((f.out / "invalid/1/summary.json").exists())

    def test_t_must_repeat_its_sealed_scores_before_the_candidate_is_scored(self):
        for key in ("argmax", "hmm"):
            f = self.fixture()
            f.plan["replay"]["teacher_sealed"][key] -= 0.06
            summary = self.invalid(f, "sealed does not repeat")
            self.assertTrue(summary["sealed_opened"])
            self.assertEqual(set(summary["systems"]["sealed"]), {"T argmax", "T + HMM"})
            self.assertNotIn("decision", summary)
            with self.assertRaises(guard.TestAlreadyOpened):
                f.full()

    def test_a_crash_after_the_ledger_is_invalid_and_final(self):
        f = self.fixture()
        with mock.patch.object(run.Study, "shoot", side_effect=RuntimeError("power")):
            summary = self.invalid(f, "RuntimeError: power")
        self.assertIn("traceback", summary)
        self.assertTrue((f.out / "analysis/summary.json").exists())
        with self.assertRaises(guard.TestAlreadyOpened):
            f.full()

    def test_changed_parameters_after_the_ledger(self):
        f, real = self.fixture(), run.Study.shoot

        def change(study, *arguments):
            result = real(study, *arguments)
            study.systems["candidate"].penalty += 1
            return result

        with mock.patch.object(run.Study, "shoot", change):
            self.invalid(f, "frozen parameter changed")

    def test_changed_sealed_bytes(self):
        f = self.fixture()
        (f.sealed / "sealed0.npz").write_bytes(b"other")
        self.invalid(f, "test_cache_bytes|cache")
        self.assertFalse(f.ledger.exists())

    def test_a_dirty_tree_is_refused(self):
        f = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "clean"):
            f.full(dirty=True)
        self.assertFalse(f.out.exists())

    # Locks

    def test_both_locks(self):
        f = self.fixture()
        path = f.sealed / "references.json"
        with SealedGuard([f.folder / "t1.json"], f.sealed) as access:
            songs = SealedSongs(f.plan, access)
            for attempt in (lambda: path.read_text(), lambda: sha256_file(path)):
                with self.assertRaisesRegex(PermissionError, "before the dev gate"):
                    attempt()
            for attempt in (lambda: songs.check_bytes(verify.Checks()), lambda: songs.open({})):
                with self.assertRaisesRegex(PermissionError, "stay closed"):
                    attempt()
            with self.assertRaisesRegex(PermissionError, "did not pass"):
                access.pass_gate(dict(passed=False))
            access.pass_gate(dict(passed=True))
            sha256_file(path)
            with self.assertRaisesRegex(PermissionError, "before the ledger"):
                path.read_text()
            with self.assertRaisesRegex(PermissionError, "byte check is missing"):
                songs.open({})
            with self.assertRaisesRegex(PermissionError, "Forbidden"):
                (f.folder / "t1.json").read_text()
        self.assertFalse(f.ledger.exists())

    def test_calibration_sees_no_label(self):
        """It gets posteriors and frame times only, and works without any source of labels."""
        f = self.fixture()
        references = f.sources.references("billboard_dev")
        systems = f.sources.systems(verify.Checks())
        dev = {n: run.infer(s, f.folder / "billboard_dev", references) for n, s in systems.items()}
        allowed = {"log_probs", "times", "coverage", "duration"}
        self.assertEqual(set(next(iter(dev["candidate"].values()))), allowed)
        study = run.Study(f.plan, None, None, None)
        target = run.changes(run.decode(dev["T"], systems["T"].penalty))
        self.assertGreater(study.calibrate(dev["candidate"], target), 0)
        found = study.summary["calibration"]["C-equal"]
        self.assertLessEqual(abs(found["changes"] - target), 0.01 * target)
        smoothed = run.decode(dev["candidate"], found["penalty"])
        self.assertEqual(run.changes(smoothed), found["changes"])

    # Rehearsal

    def rehearse(self, f, songs=4):
        a, b, c = f.patched()
        with a, b, c:
            return run.rehearse(PLAN, f.plan, f.sources, songs, f.folder / "rehearsal")

    def test_rehearsal_walks_every_step_without_scores_or_sealed_songs(self):
        for kind in ("good", "like T", "calm"):  # a failed gate does not stop it
            f = self.fixture(kind)
            shutil.rmtree(f.sealed)
            record = self.rehearse(f)
            self.assertEqual(record["steps"][-2:], ["dev gate", "one shot"])
            self.assertEqual(record["verdict"], "REHEARSAL")
            self.assertEqual(record["access"]["after_ledger"], 0)
            self.assertFalse(f.out.exists())
            text = (f.folder / "rehearsal/rehearsal.json").read_text().lower()
            for word in ("tetrads", "points", "interval", "reasons"):
                self.assertNotIn(word, text)
            with self.assertRaisesRegex(ValueError, "fresh output"):
                self.rehearse(f)


class Export(unittest.TestCase):
    WORDS = "Synthetic yes"

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.f = Fixture(folder.name)
        cls.summary = cls.f.full()

    def setUp(self):
        self.path = self.f.out / "analysis/summary.json"
        original = self.path.read_bytes()
        self.addCleanup(self.path.write_bytes, original)
        self.addCleanup(lambda: Path(self.f.plan["outputs"]["bundle"]).unlink(missing_ok=True))
        self.verified()
        patch = mock.patch.object(export, "BTCFrame", Table)
        patch.start()
        self.addCleanup(patch.stop)

    def verified(self, **changes):
        record = dict(protocol="t10-teacher-replacement-v1", status="verified", verdict="REPLACE")
        record["summary_sha256"] = sha256_file(self.path)
        write_json(self.f.plan["outputs"]["verification"], dict(record, **changes))

    def export(self, words=WORDS, day="2026-12-31"):
        return export.export(self.f.plan, self.f.sources, words, day)

    def refused(self, text, **options):
        with self.assertRaisesRegex(export.Refused, text):
            self.export(**options)
        self.assertFalse(Path(self.f.plan["outputs"]["bundle"]).exists())

    def test_bundle_holds_the_whole_teacher_and_replays(self):
        result = self.export()
        self.assertEqual(result["sha256"], sha256_file(result["path"]))
        system = export.load_bundle(result["path"])
        self.assertEqual(system.penalty, self.summary["decoder"]["penalty"])
        self.assertEqual((system.scalar, system.rights.strip()), (SAME, "NON-COMMERCIAL"))
        with export.zipfile.ZipFile(result["path"]) as archive:
            names = {n.removeprefix("teacher-v2/") for n in archive.namelist()}
            info = export.json.loads(archive.read("teacher-v2/teacher.json"))
        self.assertEqual(names, {"teacher.pt", "teacher.json", RIGHTS, "manifest.json"})
        self.assertEqual(info["final_yes"]["words"], self.WORDS)
        self.assertEqual(len(info["vocabulary"]), 170)
        self.assertEqual(info["features"]["tools"], dict(nnls="1"))
        with self.assertRaisesRegex(FileExistsError, "overwrite"):
            self.export()

    def test_conditions(self):
        self.refused("final yes is missing", words=" ")
        self.refused("final yes is missing", words=None)
        with self.assertRaises(ValueError):
            self.export(day="yesterday")
        self.verified(status="received")
        self.refused("not verified: status")
        self.verified(summary_sha256="0")
        self.refused("not verified: summary_sha256")
        Path(self.f.plan["outputs"]["verification"]).unlink()
        self.refused("does not exist")
        for verdict in ("KEEP", "INVALID"):
            write_json(self.path, dict(self.summary, verdict=verdict))
            self.verified(verdict=verdict)
            self.refused(f"verdict is {verdict}")

    def test_a_bundle_that_does_not_replay_is_removed(self):
        with mock.patch.object(export, "replays", return_value=False):
            with self.assertRaisesRegex(Invalid, "replay from the bundle"):
                self.export()
        self.assertEqual(list(self.f.out.glob("teacher-v2*")), [])

    def test_changed_bundle_is_refused(self):
        path = Path(self.export()["path"])
        with export.zipfile.ZipFile(path) as archive:
            files = {n: archive.read(n) for n in archive.namelist()}
        files["teacher-v2/teacher.json"] += b" "
        with export.zipfile.ZipFile(path, "w") as archive:
            for name, raw in files.items():
                archive.writestr(name, raw)
        with self.assertRaisesRegex(Invalid, "manifest"):
            export.load_bundle(path)


if __name__ == "__main__":
    os.chdir(ROOT)
    unittest.main()
