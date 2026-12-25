"""F-AUX-v2: locked numbers, arm S, no-chord metrics, verdict table, protected data, notebook."""

from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import section_sha256
from acr.data.windows import Windows
from acr.experiments.auxaudit.probe import install
from acr.experiments.f_aux import confirm, export, run, score, toy
from acr.experiments.f_aux.protocol import (
    ARMS_V2,
    PLAN,
    PLAN_V2,
    SOURCES,
    load_plan,
    refuse_protected,
)

ROOT = Path(__file__).resolve().parents[1]
# Stage 1, seed 20261119: window counts and planned draws of the returned Kaggle runs.
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
CLIP_WINDOWS = dict(jazznet=5183, guitar=734)
SONG_DRAWS = "2bfcb649bf4defad93cfc85e589c746567171c845ea8d640bd9adea815d8572d"
CLIP_DRAWS = "6068b744abb2d0040e7ddf360daf1eaf1a290abb889f4fd00abd1fed6dd616ee"
REPLAY_DRAWS = "ae38ed69ebba49e8ef2a70c2bf2419b668bdfa424ae6f1fef15ee74236fd664b"


class Config(unittest.TestCase):
    def test_v2_repeats_v1_where_the_note_says_so(self):
        first, second = load_plan(PLAN), load_plan(PLAN_V2)
        self.assertEqual(
            second["locked"]["protocol_notes"][0]["sha256"],
            "348afb6df48b3892e9b8753759a59d8caf7d02cbd7a880bcc262f6e6a92bae32",
        )
        self.assertEqual(section_sha256(first["auxiliary"]), section_sha256(second["auxiliary"]))
        same = ("training", "pretraining", "normalization", "protected", "caps", "inputs", "tools")
        for key in (*same, "parity", "input_check", "model_config", "billboard_plan"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(second["order"], ["P", "S", "C0"])
        self.assertEqual(second["seeds"], list(range(20270110, 20270161, 10)))
        self.assertFalse(set(first["seeds"]) & set(second["seeds"]))

    def test_locked_numbers_are_enforced(self):
        plan = load_plan(PLAN_V2)
        cases = [
            ("training", "updates", 3000),
            ("extra", "replay_rng_seed_offset", 0),
            ("auxiliary", "packing_seed", 1),
            ("caps", "total_seconds", 1),
        ]
        cases += [
            ("decision", key, 9.0)
            for key in (
                "effect",
                "no_chord_guard",
                "last_no_chord_guard",
                "false_no_chord_guard",
                "representative_seed",
            )
        ]
        for section, key, value in cases:
            changed = copy.deepcopy(plan)
            changed[section][key] = value
            with tempfile.TemporaryDirectory() as folder, self.subTest(key=key):
                path = Path(folder) / "plan.json"
                write_json(path, changed)
                with self.assertRaisesRegex(ValueError, f"F-AUX-v2.*{section}"):
                    load_plan(path)

    def test_each_study_has_its_own_scorer(self):
        with self.assertRaisesRegex(ValueError, "confirm"):
            score.evaluate_matrix("unused", PLAN_V2)
        with self.assertRaisesRegex(ValueError, "f_aux.score"):
            confirm.evaluate_matrix("unused", PLAN)


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan(PLAN_V2)
        cls.songs = {c: Windows(s, 108, 0) for c, s in toy.songs()["train"].items()}
        cls.clips = toy.clips()

    def test_stage_1_draws_are_reproduced(self):
        """Section 7. The draws depend only on the seed and the number of windows."""
        songs = {c: range(SONG_WINDOWS[c]) for c in chroma.CORPORA}
        clips = {s: range(CLIP_WINDOWS[s]) for s in SOURCES}
        settings = run.settings_for(self.plan, False)
        expected = dict(P=CLIP_DRAWS, S=REPLAY_DRAWS, C0=None)
        for arm in ARMS_V2:
            streams = run.planned_streams(self.plan, arm, 20261119, songs, clips, settings)
            with self.subTest(arm=arm):
                self.assertEqual(streams, dict(songs=SONG_DRAWS, extra=expected[arm]))
        first = load_plan(PLAN)
        for arm, extra in dict(C0=None, C1=REPLAY_DRAWS, M=CLIP_DRAWS, P=CLIP_DRAWS).items():
            streams = run.planned_streams(first, arm, 20261119, songs, clips, settings)
            self.assertEqual(streams, dict(songs=SONG_DRAWS, extra=extra), arm)

    def test_arms_share_fine_tuning_draws_and_differ_in_pretraining(self):
        settings = run.settings_for(self.plan, False)
        for seed in self.plan["seeds"][:2]:
            streams = {
                a: run.planned_streams(self.plan, a, seed, self.songs, self.clips, settings)
                for a in ARMS_V2
            }
            self.assertEqual(len({s["songs"] for s in streams.values()}), 1)
            self.assertEqual(len({s["extra"] for s in streams.values()}), 3)
            self.assertIsNone(streams["C0"]["extra"])

    def test_pretraining_batch_composition(self):
        seed = self.plan["seeds"][0]
        expected = dict(P=dict(jazznet=12, guitar=4), S=dict(guitarset=4, swd=4, billboard=8))
        for arm, counts in expected.items():
            pools = self.songs if arm == "S" else self.clips
            sampler = run.extra_sampler(self.plan, arm, seed, self.songs, self.clips)
            stream = run.Stream(sampler, pools)
            x, _ = stream.batch(4, 4)
            self.assertEqual((len(x), stream.windows), (16, counts))
        self.assertIsNone(run.extra_sampler(self.plan, "C0", seed, self.songs, self.clips))

    def test_unknown_arm_or_seed_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for arm, seed in (("M", 20270110), ("P", 20261119)):
                with self.assertRaisesRegex(ValueError, "f-aux-v2"):
                    run.run(PLAN_V2, None, arm, seed, folder, smoke=True)
            with self.assertRaisesRegex(ValueError, "f-aux-v1"):
                run.run(PLAN, None, "S", 20261119, folder, smoke=True)


BASE = dict(tetrads=50.0, guitarset=40.0, swd=60.0, maj=78.0, min=50.0, dominant=3.0)
BASE.update(sevenths_time=1.0, N=53.0, N_last=52.0, false_N=2.0)


def matrix(**changes):
    """Six seeds of the verdict numbers; changes[arm] = {key: offset from the base}."""
    rows = {}
    for index in range(6):
        rows[index] = {arm: dict(BASE) for arm in ARMS_V2}
        for arm, offsets in changes.items():
            for key, offset in offsets.items():
                value = offset[index] if isinstance(offset, tuple) else offset
                rows[index][arm][key] += value
    return rows


class Verdict(unittest.TestCase):
    def decide(self, interval=(0.5, 2.0), **changes):
        return confirm.decide(matrix(**changes), list(interval), load_plan(PLAN_V2)["decision"])

    def test_verdict_table(self):
        up = dict(tetrads=1.5)
        crossing = dict(interval=(-0.1, 2.0))
        cases = [
            ("CONFIRMED ON DEV", dict(P=up)),
            ("CONFIRMED ON DEV", dict(P=dict(tetrads=1.0))),
            ("NOT CONFIRMED", dict(P=dict(tetrads=0.9))),
            ("NOT CONFIRMED", dict(P=dict(tetrads=(3.0, 3.0, 3.0, 3.0, 3.0, 0.0)))),
            ("NOT CONFIRMED", dict(P=up, **crossing)),
            ("NOT CONFIRMED", dict(P=up, S=dict(tetrads=-0.5), C0=dict(tetrads=0.75))),  # E2
            ("SCHEDULE", dict(P=up, S=dict(tetrads=1.25))),
            ("SCHEDULE", dict(P=up, S=dict(tetrads=1.0))),
            ("NOT CONFIRMED", dict(P=up, S=dict(tetrads=0.75))),
            ("SCHEDULE", dict(P=dict(tetrads=2.5), S=dict(tetrads=1.0), **crossing)),
            ("CONFIRMED ON DEV", dict(P=dict(tetrads=2.5), S=dict(tetrads=1.0))),
            ("NOT CONFIRMED", dict(P=dict(tetrads=0.5), S=dict(tetrads=1.25))),
            ("HARM", dict(P=dict(tetrads=-1.0))),
            ("HARM", dict(P=up, S=dict(tetrads=2.5))),  # P - S = -1.0, although above C0
        ]
        for expected, changes in cases:
            with self.subTest(expected=expected, changes=changes):
                self.assertEqual(self.decide(**changes)["verdict"], expected)

    def test_guards(self):
        limits = dict(guitarset=1.0, swd=1.0, maj=3.0, min=3.0, dominant=1.0, sevenths_time=1.0)
        for key, limit in limits.items():
            for extra, expected in ((0.0, "CONFIRMED ON DEV"), (0.25, "HARM")):
                with self.subTest(key=key, extra=extra):
                    changes = {"tetrads": 2.0, key: -limit - extra}
                    self.assertEqual(self.decide(P=changes)["verdict"], expected)
            # G1 to G4 look at C0 only.
            self.assertEqual(
                self.decide(P=dict(tetrads=2.0), S={key: 9.0})["verdict"], "CONFIRMED ON DEV"
            )

    def test_no_chord_guards_look_at_both_controls(self):
        for name, key, loss in (
            ("G5a", "N", 3.0),
            ("G5b", "N_last", 3.0),
            ("G5c", "false_N", -1.0),
        ):
            for control in ("S", "C0"):
                for factor, holds in ((1.0, True), (1.25, False)):
                    with self.subTest(name=name, control=control, holds=holds):
                        result = self.decide(P=dict(tetrads=2.0), **{control: {key: loss * factor}})
                        self.assertEqual(result["guards"][name]["holds"], holds)
                        expected = "CONFIRMED ON DEV" if holds else "HARM"
                        self.assertEqual(result["verdict"], expected)
        # Calling everything N raises recall and is stopped by G5c.
        greedy = self.decide(P=dict(tetrads=2.0, N=40.0, N_last=40.0, false_N=30.0))
        self.assertEqual(greedy["verdict"], "HARM")

    def test_seed_interval_for_six_seeds(self):
        value = score.seed_summary([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        half = 2.5705818356363146 * np.sqrt(3.5) / np.sqrt(6)
        np.testing.assert_allclose(value["t_interval"], [3.5 - half, 3.5 + half])
        self.assertIsNone(score.seed_summary([1.0, 2.0])["t_interval"])

    def test_partial_matrix_gives_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            result = confirm.evaluate_matrix(folder)
        self.assertEqual((result["verdict"], len(result["reasons"])), ("INVALID", 18))
        self.assertNotIn("decision", result)
        self.assertNotIn("report_only", result)


class Reports(unittest.TestCase):
    def test_no_chord_scores_known_answer(self):
        events = [("C:maj", 4), ("N", 2), ("G:7", 4), ("C:9", 2), ("X", 1), ("N", 2)]
        time, reference = 0.0, dict(duration=15.0, events=[])
        for value, length in events:
            reference["events"].append(dict(time=time, duration=float(length), value=value))
            time += length
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # N at 3-5 (1 s false, 1 s correct), 9-13 (1 s false, 2 s OOV, 1 s X), 14-15 correct.
            lab = "0 3 C:maj\n3 5 N\n5 9 G:7\n9 13 N\n13 14 C:maj\n14 15 N\n"
            (folder / "a.lab").write_text(lab)
            result = confirm.no_chord_scores(folder, dict(a=reference))
            shared = score.corpus_scores(folder, dict(a=reference))
        self.assertAlmostEqual(result["false_N"], 100 * 2 / 8)
        self.assertAlmostEqual(result["recall"], 100 * 2 / 4)
        self.assertAlmostEqual(result["recall"], shared["recall"]["N"])
        self.assertAlmostEqual(result["precision"], 100 * 2 / 4)
        self.assertAlmostEqual(result["f1"], 50.0)
        self.assertAlmostEqual(result["predicted_share"], 100 * 7 / 15)
        self.assertEqual(result["songs"], dict(a=[2.0, 4.0]))

    def test_most_influential_song(self):
        """a: 100 s, P +2 s; b: 100 s, P +2 s; c: 100 s, P -1 s; d: 100 s, P +1.4 s."""
        low = dict.fromkeys("abcd", [50.0, 100.0])
        high = dict(a=[53.0, 100.0], b=[52.0, 100.0], c=[47.0, 100.0], d=[52.4, 100.0])
        songs = dict(P=[high] * 6, S=[low] * 6, C0=[low] * 6)
        result = confirm.influence(songs, 1.0)
        # P - S = 1.1; without c it rises to 2.467, without a it falls to 0.467.
        self.assertEqual(result["most_influential"]["song"], "c")
        self.assertFalse(result["most_influential"]["thin"])
        lowest = result["lowest_gain_without"]
        self.assertEqual((lowest["song"], lowest["thin"]), ("a", True))
        self.assertAlmostEqual(lowest["contrasts"]["P-S"]["mean"], (2 - 3 + 2.4) / 3)
        self.assertAlmostEqual(lowest["contrasts"]["S-C0"]["mean"], 0.0)
        self.assertFalse(confirm.influence(songs, 2.0)["lowest_gain_without"]["thin"])

    def test_songs_losing_no_chord(self):
        s = [dict(a=[4.0, 5.0], b=[2.0, 5.0], c=[0.0, 0.0])] * 2
        p = [dict(a=[1.0, 5.0], b=[2.0, 5.0], c=[0.0, 0.0]), dict(s[0], b=[3.0, 5.0])]
        result = confirm.songs_losing_no_chord(dict(P=p, S=s, C0=p))
        self.assertEqual(
            result["P-S"], dict(songs_with_N=2, songs_losing_N=1, seconds_lost=dict(a=-1.5))
        )
        self.assertEqual(result["P-C0"]["songs_losing_N"], 0)


class ProtectedData(unittest.TestCase):
    def test_protected_recordings_are_refused(self):
        plan = load_plan(PLAN_V2)
        self.assertEqual(plan["protected"]["guitarset_players"], ["04"])
        self.assertEqual(plan["protected"]["billboard_partitions"], ["test", "train_hidden"])
        rosters = {c: chroma.roster(c, False) for c in chroma.CORPORA}
        refuse_protected(plan, rosters)
        self.assertEqual({r[:2] for r in rosters["guitarset"]}, {"00", "01", "02", "03", "05"})
        self.assertEqual(Counter(rosters["billboard"].values()), dict(train=367, validation=110))
        with (ROOT / "splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            split = {r["partition"]: r["id"] for r in csv.DictReader(stream)}
        cases = [dict(guitarset={"04_BN1-129-Eb_comp": "validation"}), dict(swd={"x": "test"})]
        cases += [dict(billboard={split[p]: "train"}) for p in ("test", "train_hidden")]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                refuse_protected(plan, case)


class AttachedInputs(unittest.TestCase):
    """The old t02 results may be attached, zipped or expanded; v2 must not see them."""

    def test_stage_1_results_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "input"
            old = root / "old/f-aux-v1-results"
            done = old / "full/20261119/P/run.json"
            done.parent.mkdir(parents=True)
            (old / "inputs").mkdir()
            write_json(done, dict(status="complete"))
            pins = {"full/20261119/P/run.json": hashlib.sha256(done.read_bytes()).hexdigest()}
            write_json(old / "export_manifest.json", dict(protocol="f-aux-v1", files=pins))
            write_json(old / "inputs/manifest.json", dict(files=[]))
            inputs = dict(rights="internal", files=[])
            with zipfile.ZipFile(root / "f-aux-v1-results.zip", "w") as archive:
                for path in old.rglob("*.json"):
                    archive.write(path, "f-aux-v1-results/" + path.relative_to(old).as_posix())
            text = json.dumps(inputs)
            with zipfile.ZipFile(root / "f-aux-v1-inputs.zip", "w") as archive:
                archive.writestr("f-aux-v1-inputs/manifest.json", text)
            work = Path(folder) / "work"
            pin = hashlib.sha256(text.encode()).hexdigest()
            _, manifest = install(root, work / "inputs", pin, "f-aux-v1-inputs")
            self.assertEqual(manifest, inputs)
            self.assertEqual(export.restore(root, work, PLAN_V2), [])
            self.assertFalse((work / "full").exists())


class Notebook(unittest.TestCase):
    def test_text_and_modules(self):
        path = ROOT / "notebooks/teachers/t03_f_aux_confirm.ipynb"
        cells = json.loads(path.read_text("utf-8"))["cells"]
        text = "\n".join("".join(c["source"]) for c in cells)
        for phrase in ("PRIVATE", "f-aux-v1-inputs.zip", "f-aux-v2-results.zip", "exp/f-aux-v2"):
            self.assertIn(phrase, text)
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        for word in ("tetrads", "selection", "f-aux-v1", "f_aux.score", "PLAN)"):
            self.assertNotIn(word, code)
        self.assertEqual(code.count('"--plan", PLAN_V2'), 4)
        self.assertEqual(code.count('"--plan", str(PLAN_V2)'), 1)
        self.assertEqual(read_json(PLAN_V2)["tag"], "exp/f-aux-v2")


if __name__ == "__main__":
    unittest.main()
