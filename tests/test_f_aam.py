"""F-AAM-v1: locked numbers, label rules, mix names, streams, every verdict row, notebook."""

import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import FRAME_SECONDS, IGNORE
from acr.data.windows import Windows
from acr.experiments.f_aam import labels, mixes, score
from acr.experiments.f_aam import run as data
from acr.experiments.f_aux import check, confirm, export, length, length_v2, run
from acr.experiments.f_aux import score as first_score
from acr.experiments.f_aux.protocol import (
    PLAN,
    PLAN_AAM,
    PLAN_LEN,
    PLAN_LEN_V2,
    PLAN_MIX,
    PLAN_POP,
    PLAN_RWC,
    PLAN_V2,
    load_plan,
    refuse_protected,
)
from acr.experiments.f_mix import score as mix_score
from acr.experiments.f_pop import score as pop_score
from acr.experiments.f_rwc import score as rwc_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20300110, 20300120, 20300130, 20300140, 20300150, 20300160]
SONG_WINDOWS = dict(guitarset=740, swd=655, billboard=7837)
# F-LEN-v1's L8, seed 20280110: hash of all song draws, saved by the returned Kaggle run.
L8_DRAWS = "edcdeb53037f223e7ad001cc1153ea152bfad2a1dc1611d6303d6cb45520e3f5"
NOTE = "3cbc7ffd1d5b9facd1db08331505b020276fd53427bdce85f7b6b90c2f6af4d6"
AUDIO = ROOT / "data/raw/aux/aam/unpacked"


class Config(unittest.TestCase):
    def test_locked_choices(self):
        plan = load_plan(PLAN_AAM)
        self.assertEqual(plan["locked"]["protocol_notes"][0]["sha256"], NOTE)
        self.assertEqual((plan["seeds"], plan["order"]), (SEEDS, ["C0", "C1", "A"]))
        self.assertEqual(
            (plan["tag"], plan["data_stage"]["tag"]), ("exp/f-aam-v1", "exp/f-aam-v1-data")
        )
        archive = plan["aam"]["archive"]
        self.assertEqual(archive["bytes"], 14_710_551_938)
        self.assertEqual(archive["md5"], "55feacbd10405191098f1906174c374b")
        self.assertEqual(
            data.song_ids(plan["aam"])[:2] + data.song_ids(plan["aam"])[-1:],
            ["0001", "0002", "1000"],
        )
        self.assertIn("doi 10.5281/zenodo.5794629, CC BY 4.0", plan["aam"]["attribution"])
        stays = load_plan(PLAN_LEN_V2)["decision"]["if_not_adopted"]
        self.assertEqual(plan["decision"]["if_not_adopted"], stays)

    def test_inherited_from_the_base_recipe(self):
        plan, base, clips = (load_plan(p) for p in (PLAN_AAM, PLAN_LEN, PLAN))
        for key in ("normalization", "protected", "tools", "model_config", "frozen_sources"):
            self.assertEqual(plan[key], base[key], key)
        for arm in plan["order"]:
            settings = run.settings_for(plan, False, arm)
            self.assertEqual(settings.pop("extra_windows"), 4)
            self.assertEqual(settings, run.settings_for(base, False, "L8"))
        for key in ("windows_per_update", "song_weight", "extra_weight", "replay_rng_seed_offset"):
            self.assertEqual(plan["extra"][key], clips["extra"][key], key)
        rates = [run.loop.learning_rate(1e-4, step, 8000) for step in (4000, 4001, 6000, 6001)]
        self.assertEqual(rates, [1e-4, 5e-5, 5e-5, 2.5e-5])

    def test_seeds_share_no_generator(self):
        def used(seeds):
            return {s + offset + i for s in seeds for offset in (0, 1000, 2000) for i in range(3)}

        earlier = [s for p in (PLAN, PLAN_V2, PLAN_LEN, PLAN_LEN_V2) for s in load_plan(p)["seeds"]]
        self.assertEqual(len(used(SEEDS)), 54)
        self.assertFalse(used(SEEDS) & used(earlier))

    def test_locked_numbers_are_enforced(self):
        plan = load_plan(PLAN_AAM)
        cases = [
            ("training", "updates", 2000),
            ("caps", "total_seconds", 1),
            ("extra", "extra_weight", 0.5),
        ]
        cases += [("decision", key, 9.0) for key in plan["decision"] if key != "primary"]
        free = {"attribution", "audit_config", "pitch_config", "labels"}
        cases += [("aam", key, 9.0) for key in set(plan["aam"]) - free]
        for section, key, value in cases:
            changed = copy.deepcopy(plan)
            changed[section][key] = value
            self.refused(changed, section, key)
        for key in ("seeds", "order", "pairing", "restart", "pretraining", "auxiliary"):
            self.refused(dict(plan, **{key: ["x"]}), key, key)

    def refused(self, changed, message, key):
        with tempfile.TemporaryDirectory() as folder, self.subTest(message=message, key=key):
            path = Path(folder) / "plan.json"
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, f"F-AAM-v1.*{message}"):
                load_plan(path)

    def test_each_study_has_its_own_scorer(self):
        scorers = {
            PLAN: first_score,
            PLAN_V2: confirm,
            PLAN_LEN: length,
            PLAN_LEN_V2: length_v2,
            PLAN_AAM: score,
            PLAN_RWC: rwc_score,
            PLAN_MIX: mix_score,
            PLAN_POP: pop_score,
        }
        names = sorted(module.__name__ for module in scorers.values())
        self.assertEqual(sorted(first_score.SCORERS.values()), names)
        with tempfile.TemporaryDirectory() as folder:
            for plan, own in scorers.items():
                self.assertEqual(own.evaluate_matrix(folder, plan)["verdict"], "INVALID")
                if own is not score:
                    with self.assertRaisesRegex(ValueError, own.__name__.replace(".", r"\.") + "$"):
                        score.evaluate_matrix(folder, plan)
                    with self.assertRaisesRegex(ValueError, r"f_aam\.score$"):
                        own.evaluate_matrix(folder, PLAN_AAM)

    def test_protected_recordings_are_refused(self):
        plan = load_plan(PLAN_AAM)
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
        # The K3 control opens GuitarSet too: only players 00 to 03 of the train split.
        audit = read_json(ROOT / plan["aam"]["pitch_config"]["path"])
        self.assertEqual(audit["guitarset"]["players"], ["00", "01", "02", "03"])


class Labels(unittest.TestCase):
    """C, E and G unless a case says otherwise; bass and chord roles support, melody never does."""

    def notes(self, start, end, pitches=(48, 64, 67), role="chords"):
        return [(start, end, pitch, "t", role) for pitch in pitches]

    def ids(self, segments, notes, count=60):
        return labels.frames(count, labels.training_spans(segments, notes, 0.5))

    def test_supported_and_unsupported_chords(self):
        segments = [["Cmaj", "C:maj", 0.0, 2.0], ["Cmin", "C:min", 2.0, 4.0]]
        y = self.ids(segments, self.notes(0, 4))
        times = np.arange(60) * FRAME_SECONDS
        self.assertTrue((y[times < 2.0] == labels.encode("C:maj")).all())
        self.assertTrue((y[times >= 2.0] == IGNORE).all())
        # A melody note does not support a chord; an added sixth does not contradict it.
        thin = self.notes(0, 4, (48, 67)) + self.notes(0, 4, (64,), "melody")
        self.assertTrue((self.ids(segments, thin) == IGNORE).all())
        self.assertGreater((self.ids(segments, self.notes(0, 4, (48, 64, 67, 69))) > 0).sum(), 0)

    def test_no_chord_only_while_nothing_pitched_sounds(self):
        segments = [["N", "N", 0.0, 4.0]]
        times = np.arange(60) * FRAME_SECONDS
        for role in ("bass", "melody", "chords"):
            with self.subTest(role=role):
                y = self.ids(segments, self.notes(1.0, 2.0, (40,), role))
                expected = np.where((times < 1.0) | (times >= 2.0) & (times < 4.0), 0, IGNORE)
                self.assertEqual(y.tolist(), expected.tolist())
        drums = self.ids(segments, self.notes(0.0, 4.0, (36,), "drums"))
        self.assertTrue((drums[times < 4.0] == 0).all())

    def test_time_after_the_last_label_is_ignored(self):
        y = self.ids([["Cmaj", "C:maj", 0.0, 1.0]], self.notes(0, 5))
        times = np.arange(60) * FRAME_SECONDS
        self.assertEqual((y != IGNORE).tolist(), (times < 1.0).tolist())

    def test_empty_chroma_hides_chords_but_never_no_chord(self):
        x = np.ones((4, 24), dtype=np.float32)
        x[1] = x[3] = 0
        y = np.array([1, 1, 0, 0])
        self.assertEqual(labels.mask_empty_chords(x, y).tolist(), [1, IGNORE, 0, 0])
        self.assertEqual(data.empty_share(x, [[0.0, 2.5 * FRAME_SECONDS, 1]]), 1 / 3)

    def test_songs_without_a_label_give_no_window(self):
        x = np.ones((230, 24), dtype=np.float32)
        y = np.full(230, IGNORE)
        some = y.copy()
        some[110] = 0
        windows = Windows({"a": dict(x=x, y=y), "b": dict(x=x, y=some)}, 108, 0)
        self.assertEqual(windows.windows, [("b", 108)])
        found = labels.account({"a": y, "b": some})
        self.assertEqual((found["windows_before_dropping"], found["windows"]), (6, 1))
        self.assertEqual(found["songs_without_label"], ["a"])

    @unittest.skipUnless((AUDIO / "tinyAAM").is_dir(), "needs the local AAM annotations and MIDI")
    def test_real_annotations(self):
        """Two of the 1,000 songs: 0001 has no supported chord, 0080 does."""
        spec = load_plan(PLAN_AAM)["aam"]
        songs = labels.read_songs(spec, ["0001", "0080"])
        self.assertEqual(songs["0001"]["spans"], [])
        self.assertGreater(len(songs["0001"]["chords"]), 0)
        y = labels.frames(1400, songs["0080"]["spans"])
        self.assertEqual(int((y >= 0).sum()), 858)
        self.assertNotEqual(labels.digest(songs), spec["labels"]["sha256"])


class Mixes(unittest.TestCase):
    def listing(self, *names):
        rows = [(name, "dir" if name.endswith("/") else "file", 10) for name in names]
        with mock.patch.object(mixes, "members", return_value=rows):
            return mixes.inventory("x.zip", ["0001", "0402"])

    def test_names(self):
        for names in (
            ("0001.flac", "0402.flac"),
            ("a/", "a/0001_mix.wav", "a/0402_mix.WAV", "a/readme.txt"),
            ("a/b/0001-mix.mp3", "a/b/0402 mix.mp3", "__MACOSX/a/b/._0001-mix.mp3"),
        ):
            with self.subTest(names=names):
                found, account = self.listing(*names)
                self.assertEqual(sorted(found), ["0001", "0402"])
                self.assertEqual(account["layout"] + account["problems"], [])

    def test_wrong_names(self):
        for name in (
            "0402_Piano.wav",
            "0402.ogg",
            "../0402.wav",
            "402.wav",
            "00402.wav",
            "C:0402.wav",
        ):
            with self.subTest(name=name):
                self.assertTrue(self.listing("0001.wav", name)[1]["layout"])

    def test_formats(self):
        samples = np.sin(np.arange(9000) / 9)[:, None].repeat(2, axis=1) * 0.5
        for kind, subtype in (("WAV", "PCM_24"), ("FLAC", "PCM_16"), ("MP3", None), ("OGG", None)):
            stream = io.BytesIO()
            sf.write(stream, samples, 44100, format=kind, subtype=subtype)
            with self.subTest(kind=kind):
                if kind == "OGG":
                    with self.assertRaisesRegex(ValueError, "wav, flac or mp3"):
                        mixes.decode(stream.getvalue())
                    continue
                decoded, rate = mixes.decode(stream.getvalue())
                self.assertEqual((decoded.shape[1], rate), (2, 44100))
                facts = mixes.facts(stream.getvalue(), decoded, rate)
                self.assertAlmostEqual(facts["peak"], 0.5, 1)
        for raw in (b"", b"no audio at all"):
            with self.assertRaisesRegex(ValueError, "does not decode"):
                mixes.decode(raw)


class Streams(unittest.TestCase):
    def test_c0_is_l8_and_the_arms_share_their_songs(self):
        plan = load_plan(PLAN_AAM)
        songs = {c: range(n) for c, n in SONG_WINDOWS.items()}
        clips = dict(aam=range(13540))
        settings = run.settings_for(plan, False)
        old = run.planned_streams(plan, "C0", 20280110, songs, clips, settings)
        self.assertEqual(old, dict(songs=L8_DRAWS, extra=None))
        # Fewer updates are enough to compare the arms.
        short = dict(settings, updates=200)
        found = {
            a: run.planned_streams(plan, a, SEEDS[0], songs, clips, short) for a in plan["order"]
        }
        self.assertEqual(len({f["songs"] for f in found.values()}), 1)
        self.assertEqual(len({f["extra"] for f in found.values()}), 3)

    def test_extra_windows(self):
        plan = load_plan(PLAN_AAM)
        songs = {c: range(n) for c, n in SONG_WINDOWS.items()}
        clips = dict(aam=range(13540))
        replayed = run.extra_sampler(plan, "C1", SEEDS[0], songs, clips).draw(4)
        self.assertEqual([c for c, _ in replayed], ["guitarset", "swd", "billboard", "billboard"])
        sampler = run.extra_sampler(plan, "A", SEEDS[0], songs, clips)
        draws = [item for _ in range(8000) for item in sampler.draw(4)]
        self.assertEqual({c for c, _ in draws}, {"aam"})
        expected = np.random.default_rng(SEEDS[0] + 2000).integers(13540, size=4)
        self.assertEqual([i for _, i in draws[:4]], expected.tolist())
        self.assertAlmostEqual(len(draws) / 13540, 2.4, 1)  # the note's 2.4 passes
        self.assertIsNone(run.extra_sampler(plan, "C0", SEEDS[0], songs, clips))


BASE = dict(tetrads=50.0, guitarset=27.0, swd=57.0, maj=77.0, min=56.0, dominant=28.0)
BASE |= dict(sevenths_time=19.0, N=58.0, min7=14.0, false_N=1.5, selected_tetrads=49.0)
BASE |= dict(predicted_sevenths=12.0)


def rows(a=(), c1=(), spread=()):
    """Six equal seeds; `a` and `c1` are changes against C0. spread: {seed index: Tetrads of A}."""
    result = {}
    for index, seed in enumerate(SEEDS):
        arms = dict(C0=dict(BASE), C1=dict(BASE), A=dict(BASE))
        for arm, changes in (("A", dict(a)), ("C1", dict(c1))):
            for key, change in changes.items():
                arms[arm][key] += change
        arms["A"]["tetrads"] += dict(spread).get(index, 0)
        result[seed] = arms
    return result


GAIN = dict(tetrads=1.0, selected_tetrads=0.0)


class Verdict(unittest.TestCase):
    def decide(self, table, interval=(0.1, 2.0)):
        return score.decide(table, list(interval), load_plan(PLAN_AAM)["decision"])

    def test_verdict_table(self):
        cases = (
            # Exact limits pass everywhere.
            ("AAM HELPS", GAIN, {}, (0.1, 2.0)),
            ("AAM HURTS", dict(tetrads=-1.0), {}, (-2.0, -0.1)),
            ("AAM HURTS", dict(tetrads=0.0, dominant=-9), dict(tetrads=1.0), (-2.0, -0.1)),
            ("NO USEFUL GAIN", dict(tetrads=-0.75), {}, (-2.0, 0.5)),
            ("NO USEFUL GAIN", dict(tetrads=0.75), {}, (0.1, 2.0)),
            ("NO USEFUL GAIN", dict(tetrads=2.0, dominant=-9), dict(tetrads=1.5), (0.1, 2.0)),
            ("NOT ADOPTED: LIMIT", dict(GAIN, dominant=-5.25), {}, (0.1, 2.0)),
            ("NOT ADOPTED: CHECKS DISAGREE", GAIN, {}, (0.0, 2.0)),
            (
                "NOT ADOPTED: CHECKS DISAGREE",
                dict(GAIN, tetrads=0.5),
                dict(tetrads=-0.5),
                (0.1, 2.0),
            ),
            ("NOT ADOPTED: CHECKS DISAGREE", dict(GAIN, selected_tetrads=-0.25), {}, (0.1, 2.0)),
            # A failed check comes before a failed limit.
            ("NOT ADOPTED: CHECKS DISAGREE", dict(GAIN, swd=-2.0), {}, (-0.1, 2.0)),
        )
        for expected, a, c1, interval in cases:
            with self.subTest(expected=expected, a=a, c1=c1, interval=interval):
                self.assertEqual(self.decide(rows(a, c1), interval)["verdict"], expected)

    def test_reasons(self):
        found = self.decide(rows(GAIN), (0.0, 2.0))
        self.assertEqual(found["reason"], "failed: E2")
        found = self.decide(rows(dict(tetrads=0.5, selected_tetrads=-1), dict(tetrads=-0.5)))
        self.assertEqual(found["reason"], "failed: E3, E4")
        for high, text in ((1.0, "still reaches +1"), (0.99, "does not reach +1")):
            self.assertIn(text, self.decide(rows(dict(tetrads=0.5)), (0.1, high))["reason"])

    def test_every_limit(self):
        """Exactly the limit passes, a little more fails; a change to the good side never fails."""
        expected = dict(guitarset=1.0, swd=1.0, maj=3.0, min=3.0, N=3.0, false_N=1.0)
        expected |= dict(sevenths_time=2.5, dominant=5.0, min7=2.0)
        rule = load_plan(PLAN_AAM)["decision"]
        self.assertEqual(rule["limits"], expected)
        for key, limit in expected.items():
            sign = 1 if key == "false_N" else -1
            with self.subTest(key=key):
                for change in (sign * limit, -sign * 9):
                    verdict = self.decide(rows(dict(GAIN, **{key: change})))["verdict"]
                    self.assertEqual(verdict, "AAM HELPS")
                found = self.decide(rows(dict(GAIN, **{key: sign * (limit + 0.25)})))
                self.assertEqual(found["verdict"], "NOT ADOPTED: LIMIT")
                self.assertEqual(found["limits_beyond"], [key])
                self.assertIn(f"by luck in {rule['luck_percent'][key]:g}%", found["reason"])
                kind = key in ("sevenths_time", "dominant", "min7")
                self.assertEqual("do not call AAM harmful" in found["reason"], kind)
        both = self.decide(rows(dict(GAIN, min7=-3, swd=-2)))
        self.assertEqual(both["limits_beyond"], ["swd", "min7"])
        self.assertNotIn("do not call AAM harmful", both["reason"])

    def test_one_unlucky_seed_does_not_decide(self):
        found = self.decide(rows(GAIN, spread={0: -1.5, 1: 1.5}))
        self.assertEqual(found["contrasts"]["A-C1"]["per_seed"][0], -0.5)
        self.assertEqual(found["verdict"], "AAM HELPS")

    def test_notes_never_change_the_verdict(self):
        self.assertEqual(self.decide(rows(GAIN))["notes"], [])
        less = rows(dict(GAIN, tetrads=2.0, predicted_sevenths=-0.5), dict(tetrads=1.0))
        found = self.decide(less)
        self.assertEqual(found["notes"], ["Extra training, not AAM", "Drift to plain chords"])
        self.assertEqual(found["verdict"], "AAM HELPS")
        less[SEEDS[3]]["A"]["predicted_sevenths"] = less[SEEDS[3]]["C0"]["predicted_sevenths"]
        self.assertEqual(self.decide(less)["notes"], ["Extra training, not AAM"])

    def test_numbers_come_from_the_last_checkpoint(self):
        def scores(value):
            recall = dict(dict.fromkeys(("maj", "min", "7", "N"), value), min7=value + 1)
            part = dict(
                metrics=dict(tetrads=value),
                recall=recall,
                seventh_chords_tetrads=value,
                predicted_share={"7": value, "maj7": 1.0, "min7": 2.0},
            )
            return {c: part for c in chroma.CORPORA}

        no_chord = {
            k: dict(billboard=dict(false_N=v)) for k, v in (("last", 3.0), ("selected", 9.0))
        }
        result = dict(scores=dict(last=scores(40.0), selected=scores(80.0)), no_chord=no_chord)
        found = score.numbers(result)
        self.assertEqual(found.pop("selected_tetrads"), 80.0)
        self.assertEqual((found.pop("min7"), found.pop("false_N")), (41.0, 3.0))
        self.assertEqual(found.pop("predicted_sevenths"), 43.0)
        self.assertEqual(set(found.values()), {40.0})
        result["no_chord"]["last"]["billboard"]["false_N"] = None
        with self.assertRaisesRegex(ValueError, "missing or non-finite"):
            score.numbers(result)

    def test_model_for_the_next_step(self):
        plan = load_plan(PLAN_AAM)
        with tempfile.TemporaryDirectory() as folder:
            folders = {(SEEDS[0], "A"): Path(folder)}
            write_json(
                Path(folder) / "summary.json",
                dict(last_state_sha256="z", selected_state_sha256="s"),
            )
            chosen = score.next_model(plan, folders, "AAM HELPS")
            self.assertEqual((chosen["seed"], chosen["last_state_sha256"]), (20300110, "z"))
            for verdict in set(score.ACTIONS) - {"AAM HELPS"}:
                chosen = score.next_model(plan, folders, verdict)
                self.assertEqual(chosen, plan["decision"]["if_not_adopted"])


class Notebook(unittest.TestCase):
    path = ROOT / "notebooks/teachers/t06_f_aam.ipynb"

    def cells(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["cells"]

    def test_text_and_order(self):
        cells = self.cells()
        text = ["".join(cell["source"]) for cell in cells]
        plan = load_plan(PLAN_AAM)
        self.assertIn(f'REVISION = "{plan["tag"]}"', text[1])
        self.assertIn(plan["aam"]["attribution"], text[0])
        self.assertIn("**Keep that dataset PRIVATE**", text[0])
        self.assertIn('"test_f_aam*.py"', text[1])
        whole = "\n".join(text)
        for word in ("parity", "input-check.json", "no_new_seed_after_session_seconds"):
            self.assertIn(word, whole)
        self.assertLess(whole.index("parity.json"), whole.index('"--device", "cuda"'))
        for cell in cells:
            self.assertFalse(cell.get("outputs"))
        for word in ("f-len-v2", "PLAN_LEN", "length_v2"):
            self.assertNotIn(word, whole)

    def test_results_archive_holds_this_study(self):
        self.assertIn("notebooks/teachers/t06_f_aam.ipynb", export.STUDY_SOURCES["f-aam-v1"])
        self.assertFalse(any("aux" in Path(p).parts for p in export.STUDY_SOURCES["f-aam-v1"]))


if __name__ == "__main__":
    unittest.main()
