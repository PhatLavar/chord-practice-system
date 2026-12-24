"""AUX-AUDIT-v2.3: the source-note test on simple tones, clip choice, codes, stops, stage order.

The tones and seeds here are the tests' own; no locked world is drawn and no SECD audio is opened.
"""

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import source_pitch, string_mix, string_world
from acr.data.auxaudit.note_tuning import frequency
from acr.experiments.auxaudit import v22_validation, v23_decide, v23_notes, v23_worlds
from acr.experiments.auxaudit.common import load
from acr.experiments.auxaudit.v2_audit import read_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v2.3.json"
RATE = 22050
TEST_SEED = 7
OFFSETS = source_pitch.OFFSETS


def tone(notes, seconds=0.5, moved=None, level=None, noise=1e-5, seed=TEST_SEED):
    """Sum of harmonic tones; `moved` and `level` are per MIDI note, in cents and dB."""
    t = np.arange(int(round(seconds * RATE))) / RATE
    total = np.random.default_rng(seed).normal(0, noise, len(t))
    for midi in notes:
        f = frequency(midi) * 2 ** ((moved or {}).get(midi, 0) / 1200)
        gain = 10 ** ((level or {}).get(midi, 0) / 20)
        for h in range(1, 9):
            total += gain * np.sin(2 * np.pi * h * f * t + h) / h
    return (0.1 * total).astype(np.float32)


def verdict(note, clips, **sound):
    measured = []
    for i, listed in enumerate(clips):
        samples = tone(listed, seed=i, **sound)
        end = len(samples) / RATE
        measured += source_pitch.profiles(samples, RATE, 0.0, end, [note], listed)
    return source_pitch.judge(measured)


class OneNote(unittest.TestCase):
    # Every offset tested below stays open in at least 5 of these; B3 blocks C4 in the last one.
    CLIPS = [[60, 64, 67], [60, 63, 67], [57, 60, 64], [56, 60, 63], [53, 57, 60]]
    CLIPS += [[60, 65, 70], [60, 66, 69], [50, 54, 60], [60, 62, 65], [55, 59, 60]]

    def test_moved_and_correct_note(self):
        right = verdict(60, self.CLIPS)
        self.assertEqual((right["code"], right["conditions"], right["usable_clips"]), ("", [], 9))
        self.assertLessEqual(abs(right["x_star"]), 5)
        self.assertGreater(right["audible_db"], source_pitch.AUDIBLE_DB)
        for cents in (-400, -200, 150, 300):
            wrong = verdict(60, self.CLIPS, moved={60: cents})
            self.assertEqual(wrong["code"], "N1", cents)
            # The open harmonics differ between offsets, so x* can sit beside the true peak.
            self.assertEqual(np.sign(wrong["x_star"]), np.sign(cents))
            self.assertGreater(wrong["margin_db"], source_pitch.FAR_DB)

    def test_offset_is_exact_when_nothing_is_blocked(self):
        for cents in (-450, -400, -150, 0, 45, 70, 200, 400, 450):
            self.assertEqual(verdict(60, [[60]] * 5, moved={60: cents})["x_star"], cents)

    def test_a_wrong_partner_is_suppressed_by_the_median(self):
        # E4 is wrong in the two clips that contain it; C4 stays correct.
        self.assertEqual(verdict(60, self.CLIPS, moved={64: 200})["code"], "")

    def test_tuning_is_against_a440_and_small_offsets_pass(self):
        everything = dict.fromkeys(range(128), 30)
        found = verdict(60, self.CLIPS, moved=everything)
        self.assertEqual((found["x_star"], found["code"]), (30, ""))

    def test_absent_note_is_never_ok(self):
        found = verdict(60, self.CLIPS, level={60: -200}, noise=1e-3)
        self.assertNotEqual(found["code"], "")

    def test_silence_does_not_crash(self):
        found = source_pitch.profiles(np.zeros(RATE), RATE, 0.0, 0.5, [60], [60, 64, 67])
        self.assertEqual(float(np.nanmax(found[0][0])), 0.0)


class Blocking(unittest.TestCase):
    def at(self, mask, cents):
        return bool(mask[np.flatnonzero(OFFSETS == cents)[0]])

    def test_shared_harmonic_is_blocked_and_the_wider_limit_counts(self):
        opened = source_pitch.open_offsets(60, [60, 67], 1.0, RATE)
        self.assertEqual(list(opened), [1, 2, 3, 4])
        self.assertFalse(self.at(opened[3], 0))  # 3 x C4 is 2 x G4
        self.assertTrue(all(self.at(opened[h], 0) for h in (1, 2, 4)))
        # D3 (146.8 Hz) is 200 cents above C3 (130.8 Hz), so 110 cents is 90 cents from it.
        long = source_pitch.open_offsets(48, [48, 50], 10.0, RATE)[1]
        self.assertTrue(self.at(long, 105))
        self.assertFalse(self.at(long, 115))
        # 4 / 0.5 s = 8 Hz there is wider than 90 cents.
        self.assertFalse(self.at(source_pitch.open_offsets(48, [48, 50], 0.5, RATE)[1], 105))

    def test_harmonics_one_to_eight_block_without_a_frequency_limit(self):
        # 8 x C3 = C6, the first harmonic of a listed C6; 9 x C3 blocks nothing.
        self.assertFalse(self.at(source_pitch.open_offsets(84, [48, 84], 1.0, RATE)[1], 0))
        ninth = 48 + 38  # 1200 log2(9) = 3804 cents
        self.assertTrue(self.at(source_pitch.open_offsets(ninth, [48, ninth], 1.0, RATE)[1], 0))

    def test_frequency_range(self):
        self.assertEqual(list(source_pitch.open_offsets(36, [36], 1.0, RATE)), [2, 3, 4])
        self.assertEqual(list(source_pitch.open_offsets(103, [103], 1.0, RATE)), [1, 2, 3])
        top = source_pitch.open_offsets(103, [103], 1.0, RATE)[3]
        self.assertTrue(self.at(top, 50))
        self.assertFalse(self.at(top, 450))  # beyond half the sample rate

    def test_usable_needs_one_whole_window(self):
        window = np.abs(OFFSETS) <= 50
        full = np.ones(len(OFFSETS), dtype=bool)
        broken = full.copy()
        broken[np.flatnonzero(window)[-1]] = False
        self.assertTrue(source_pitch.is_usable({1: broken, 2: window}))
        self.assertFalse(source_pitch.is_usable({1: broken, 2: ~window}))
        self.assertFalse(source_pitch.is_usable({}))
        # An octave below blocks every harmonic of the upper note.
        self.assertEqual(
            source_pitch.profiles(tone([48, 60]), RATE, 0.0, 0.5, [60], [48, 60]), [None]
        )


class Choice(unittest.TestCase):
    def order(self, names):
        return sorted(names, key=lambda c: hashlib.sha256(f"20261226:{c}".encode()).hexdigest())

    def test_least_used_partner_first(self):
        same = {f"a{i}": ["p"] for i in range(5)}
        partners = dict(same, b=["q"], c=["r"])
        chosen = source_pitch.choose_clips(partners, 3)
        self.assertEqual({partners[c][0] for c in chosen}, {"p", "q", "r"})
        self.assertEqual(chosen[0], self.order(partners)[0])
        self.assertEqual(source_pitch.choose_clips(same, 3), self.order(same)[:3])

    def test_the_most_used_partner_decides(self):
        # After one clip with p, a clip with p (used once) loses to one with two unused partners.
        first = source_pitch.choose_clips({"x": ["p", "q"]}, 1)
        self.assertEqual(first, ["x"])
        partners = {"x": ["p"], "y": ["p", "s"], "z": ["t", "u"]}
        chosen = source_pitch.choose_clips(partners)
        self.assertEqual(len(chosen), 3)
        if chosen[0] != "z":
            self.assertEqual(chosen[1], "z")

    def test_limit_and_identical_audio(self):
        names = [f"c{i}" for i in range(30)]
        clips = {n: dict(sha256=n, sources=["s", n]) for n in names}
        self.assertEqual(len(v23_worlds.choose(clips, dict(s=names))["s"]), 24)
        for n in names:
            clips[n]["sha256"] = "same"
        self.assertEqual(v23_worlds.choose(clips, dict(s=names))["s"], ["c0"])


class Codes(unittest.TestCase):
    def judge(self, peaks, clips=5, audible=30.0, floor=-40.0):
        profile = np.full(len(OFFSETS), floor)
        for cents, value in peaks.items():
            profile[OFFSETS == cents] = value
        return source_pitch.judge([(profile, audible)] * clips)

    def test_each_code(self):
        self.assertEqual(self.judge({0: 0.0})["code"], "")
        self.assertEqual(self.judge({0: 0.0}, clips=4)["code"], "N3")
        self.assertEqual(source_pitch.judge([None] * 24)["code"], "N3")
        self.assertEqual(self.judge({0: 0.0, 70: 3.0})["code"], "N1")
        self.assertEqual(self.judge({0: 0.0, -200: 20.0})["code"], "N1")
        self.assertEqual(self.judge({0: 0.0, 70: 2.9})["code"], "N2")
        self.assertEqual(self.judge({0: 0.0, 65: 9.0})["code"], "N2")
        self.assertEqual(self.judge({0: 0.0, 55: 1.0})["code"], "N2")
        self.assertEqual(self.judge({0: -1.0, 50: 0.0})["code"], "")
        self.assertEqual(self.judge({0: 0.0, 100: -3.0})["code"], "N2")
        self.assertEqual(self.judge({0: 0.0, 100: -3.1})["code"], "")
        self.assertEqual(self.judge({0: 0.0, 95: -1.0})["code"], "")
        self.assertEqual(self.judge({0: 0.0}, audible=9.9)["code"], "N4")
        self.assertEqual(self.judge({0: 0.0}, audible=10.0)["code"], "")

    def test_first_match_and_all_conditions(self):
        found = self.judge({0: 0.0, 200: 20.0}, audible=5.0)
        self.assertEqual((found["code"], found["conditions"]), ("N1", ["N1", "N2", "N4"]))

    def test_an_offset_open_in_four_clips_is_not_searched(self):
        good = np.full(len(OFFSETS), -40.0)
        good[OFFSETS == 0] = 0.0
        loud = good.copy()
        loud[OFFSETS == 300] = 30.0
        closed = good.copy()
        closed[OFFSETS == 300] = np.nan
        self.assertEqual(source_pitch.judge([(loud, 30)] * 4 + [(closed, 30)] * 4)["code"], "")
        self.assertEqual(source_pitch.judge([(loud, 30)] * 5 + [(closed, 30)] * 4)["code"], "N1")

    def test_config_repeats_the_constants(self):
        c, s = read_json(CONFIG)["test"], source_pitch
        expected = [
            [int(OFFSETS[0]), int(OFFSETS[-1]), int(OFFSETS[1] - OFFSETS[0])],
            [s.HARMONICS[0], s.HARMONICS[-1]],
            s.LOWEST_HZ,
            s.HIGHEST_FRACTION,
            s.SMOOTH_CENTS,
            [int(s.OTHER_HARMONICS[0]), int(s.OTHER_HARMONICS[-1])],
            s.SHARED_CENTS,
            s.SHARED_BINS,
            s.WINDOW_CENTS,
            s.MAX_CLIPS,
            s.MIN_CLIPS,
            s.TIE_PREFIX,
            s.FAR_CENTS,
            s.FAR_DB,
            s.CENTRE_CENTS,
            s.BORDER_CENTS,
            s.SECOND_CENTS,
            s.SECOND_DB,
            s.AUDIBLE_DB,
            list(s.REMOVING),
        ]
        self.assertEqual(list(c.values())[1:], expected)


class Worlds(unittest.TestCase):
    def test_moves(self):
        names = [f"n{i}" for i in range(100)]
        moves = string_world.draw_moves(names, 5, 12, [100, 150, 200, 300, 400], 12, [60, 80])
        self.assertEqual(len(moves), 72)
        cents = [c for c, _ in moves.values()]
        for distance, count in ((100, 6), (150, 6), (200, 6), (300, 6), (400, 6), (60, 3), (80, 3)):
            self.assertEqual((cents.count(distance), cents.count(-distance)), (count, count))
        self.assertEqual({abs(c) for c, judged in moves.values() if not judged}, {60, 80})
        with self.assertRaisesRegex(ValueError, "STOP"):
            string_world.draw_moves(names[:71], 5, 12, [100, 150, 200, 300, 400], 12, [60, 80])

    def test_a_note_is_drawn_once_and_noise_is_fresh(self):
        note = string_world.draw_note(60, 200, -15, np.random.default_rng(TEST_SEED))
        self.assertLessEqual(abs(note["offset"] - 185), 15)
        a = string_world.render([note], 0.5, np.random.default_rng(1))
        b = string_world.render([note], 0.5, np.random.default_rng(2))
        self.assertEqual((len(a), a.dtype), (11025, np.float32))
        self.assertGreater(np.abs(a - b).max(), 0)
        self.assertLess(np.abs(a - b).max(), 0.1)
        with mock.patch.object(string_mix, "NOISE_DB", -300.0):
            a, b = (string_world.render([note], 0.5, np.random.default_rng(i)) for i in (1, 2))
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_counts_and_cost(self):
        clips = {
            "both": dict(sources=["m", "u"]),
            "unmoved": dict(sources=["u", "k"]),
            "few": dict(sources=["f", "k"]),
            "extra": dict(sources=["r", "f"]),
            "fine": dict(sources=["k", "miss"]),
        }
        moves = dict(m=(200, True), miss=(100, True), r=(60, False))
        codes = dict(m="N1", u="N1", f="N3", k="", miss="N2", r="N1")
        found = {n: dict(code=c) for n, c in codes.items()}
        counts = v23_worlds.count_world(clips, moves, found)
        self.assertEqual((counts["moved"], counts["missed"]), (2, 1))
        self.assertEqual((counts["unmoved"], counts["false_alarms"]), (3, 1))
        self.assertEqual(counts["clips_removed"], 4)
        self.assertEqual(counts["clips_removed_only_for_unmoved_notes"], 2)

    def test_limits(self):
        limits = read_json(CONFIG)["validation"]["limits"]

        def holds(missed=(3, 3), alarms=(5, 5), cost=(536, 536)):
            result = v23_worlds.judge_worlds(
                [
                    dict(
                        moved=60,
                        missed=m,
                        unmoved=1047,
                        false_alarms=a,
                        clips=10727,
                        clips_removed_only_for_unmoved_notes=c,
                    )
                    for m, a, c in zip(missed, alarms, cost)
                ],
                limits,
            )
            return result["missed_holds"], result["false_alarms_hold"], result["cost_holds"]

        self.assertEqual(holds(), (True, True, True))
        self.assertEqual(holds(missed=(6, 0)), (True, True, True))
        self.assertEqual(holds(missed=(6, 1)), (False, True, True))
        self.assertEqual(holds(alarms=(0, 11)), (True, False, True))
        self.assertEqual(holds(cost=(0, 537)), (True, True, False))

    def test_names_must_match_the_listed_notes(self):
        self.assertEqual(v23_worlds.pitch_of("viola_Cs4_05_forte_arco-normal.wav"), 61)
        clip = dict(sources=["cello_A2_15_forte_arco-normal.wav"], notes=[45, 52, 57])
        self.assertEqual(len(v23_worlds.note_table(dict(a=clip))), 1)
        with self.assertRaisesRegex(ValueError, "STOP"):
            v23_worlds.note_table(dict(a=dict(clip, notes=[46, 52, 57])))


class Decision(unittest.TestCase):
    LIMITS = dict(max_removed_share=0.10, min_hours_left=0.5)

    def test_stops(self):
        def outcome(removed, hours):
            return v23_decide.decide(removed, 10727, hours, self.LIMITS)

        self.assertEqual(outcome(1072, 1.3), v23_decide.ADMIT)
        self.assertEqual(outcome(0, 0.5), v23_decide.ADMIT)
        self.assertEqual(outcome(1073, 1.3), v23_decide.TOO_MANY)
        self.assertEqual(outcome(1072, 0.499), v23_decide.TOO_FEW_HOURS)

    def test_only_n1_and_n3_remove(self):
        clips = {code: dict(sources=[code, "ok"]) for code in ("N1", "N2", "N3", "N4")}
        codes = dict({c: c for c in clips}, ok="")
        self.assertEqual(v23_worlds.removed_clips(clips, codes), {"N1", "N3"})

    def test_time_of_overlapping_stages_counts_once(self):
        def run(minute, seconds):
            return dict(started_at_utc=f"2026-01-01T00:{minute:02d}:00+00:00", wall_seconds=seconds)

        self.assertEqual(v23_decide.busy_seconds([run(0, 120), run(1, 90), run(10, 30)]), 180)

    def test_pins_population_and_v22_gates(self):
        cfg = load(CONFIG)
        v22 = v23_worlds.v22_config(cfg)
        for pin in [*v22["receipts"].values(), *cfg["receipts"].values()]:
            self.assertEqual(lf_sha256(ROOT / pin["path"]), pin["sha256_lf"], pin["path"])
        self.assertEqual(len(set(cfg["known_notes"]["names"])), 18)
        gates = v22_validation.inherited(v22)["gates"]
        self.assertTrue(v23_decide.confirmation_scores(cfg, gates, set())["available"])
        wrong = dict(gates, P1_min_win_share=0.99)
        self.assertFalse(v23_decide.confirmation_scores(cfg, wrong, set())["available"])


CHORDS = {
    "C:maj": [48, 64, 67],
    "D:min": [50, 57, 65],
    "E:maj": [52, 68, 71],
    "F:maj": [53, 69, 72],
}
STEP = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")


class Stages(unittest.TestCase):
    """Notes, rescoring and decision on small synthetic clips, without tag, pool or worlds."""

    WRONG = "cello_C3_05_forte_arco-normal.wav"
    RARE = "cello_F3_05_forte_arco-normal.wav"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load(CONFIG)
        self.out = self.root / "reports"
        self.out.mkdir()
        self.cfg["layout"]["reports_root"] = self.out.as_posix()
        self.cfg["stops"] = dict(max_removed_share=0.5, min_hours_left=0.0)
        self.cfg["known_notes"]["names"] = [self.WRONG, "not-there"]
        self.clips = {}
        for i in range(24):
            self.add(i, list(CHORDS)[i % 3])
        self.add(24, "F:maj")  # one clip only: its notes that occur nowhere else are N3
        rows = [
            {k: c[k] for k in ("clip", "source", "label", "component", "part", "sha256")}
            | dict(rule="", start_s=0.0, end_s=c["end"], kept_seconds=c["end"])
            for c in self.clips.values()
        ]
        rows.append(dict(rows[0], clip="x/s3.wav", rule="S3"))
        table = self.root / "v22-clips.csv"
        write_rows(table, rows)
        self.cfg["receipts"]["clips"] = dict(path=table.as_posix())

        def in_process(function, tasks, workers, label):
            return [function(task) for task in tasks]

        def population(cfg):
            return copy.deepcopy(self.clips), v23_worlds.note_table(self.clips)

        def begin(cfg):
            return dict(tag_commit="t", started_at_utc="2026-01-01T00:00:00+00:00")

        self.is_committed = True
        for target, name, value in (
            (v23_worlds, "begin", begin),
            (v23_notes, "begin", begin),
            (v23_decide, "begin", begin),
            (v23_worlds, "load_population", population),
            (v23_notes, "load_population", population),
            (v23_decide, "load_population", population),
            (v23_notes, "pool_map", in_process),
            (v23_worlds, "pool_map", in_process),
            (v23_worlds.v22_secd, "committed", lambda path: self.is_committed),
            (v23_decide, "confirmation_scores", lambda *a: dict(available=False, reason="test")),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def add(self, i, label):
        notes = CHORDS[label]
        name, path = f"x/{i:02d}.wav", self.root / f"{i:02d}.wav"
        samples = tone(notes, moved={48: 200}, seed=i)  # C3 sounds a whole tone too high
        sf.write(path, samples, RATE, subtype="PCM_16")
        self.clips[name] = dict(
            clip=name,
            source=path.as_posix(),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            label=label,
            component="secd-1",
            part="development" if i < 6 else "confirmation",
            root=label.split(":")[0],
            quality=label.split(":")[1],
            inversion=0,
            notes=notes,
            sources=[f"cello_{STEP[n % 12]}{n // 12 - 1}_05_forte_arco-normal.wav" for n in notes],
            start=0.0,
            end=len(samples) / RATE,
            kept_seconds=len(samples) / RATE,
        )

    def worlds(self, missed=0):
        counts = dict(moved=60, missed=missed, unmoved=1000, false_alarms=0)
        counts.update(clips=100, clips_removed=9, clips_removed_only_for_unmoved_notes=0)
        run = dict(started_at_utc="2026-01-01T00:00:00+00:00", wall_seconds=1.0)
        for world in v23_worlds.WORLDS:
            write_json(
                self.out / f"validation-{world}.json", dict(world=world, counts=counts, run=run)
            )

    def rescored(self):
        failing = mock.patch.object(v23_notes, "rescore", side_effect=ValueError("no audio"))
        with failing:
            return v23_notes.rescore_stage(self.cfg)

    def test_order_and_refusals(self):
        stages = (v23_notes.notes_stage, v23_notes.rescore_stage, v23_decide.decide_stage)
        for stage in stages:
            with self.assertRaisesRegex(FileNotFoundError, "v23-world1"):
                stage(self.cfg)
        self.worlds()
        self.is_committed = False
        for stage in stages:
            with self.assertRaisesRegex(ValueError, "Commit"):
                stage(self.cfg)
        self.is_committed = True
        with self.assertRaisesRegex(FileNotFoundError, "v23-notes"):
            v23_decide.decide_stage(self.cfg)
        v23_notes.notes_stage(self.cfg)
        with self.assertRaisesRegex(FileNotFoundError, "v23-rescore"):
            v23_decide.decide_stage(self.cfg)
        self.rescored()
        for stage in stages[:2]:
            with self.assertRaises(FileExistsError):
                stage(self.cfg)
        with self.assertRaises(FileExistsError):
            v23_worlds.world_stage(self.cfg, "1")
        text = (self.out / "notes.csv").read_text(encoding="utf-8")
        (self.out / "notes.csv").write_text(text.replace("N1", "N2"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not the one"):
            v23_decide.decide_stage(self.cfg)
        self.worlds(missed=1)
        with self.assertRaisesRegex(ValueError, "other world receipts"):
            v23_decide.decide_stage(self.cfg)
        self.assertFalse((self.out / "checks.json").exists())

    def test_failed_world_stops_everything(self):
        self.worlds(missed=4)  # 8 of 120
        for stage in (v23_notes.notes_stage, v23_notes.rescore_stage):
            with self.assertRaisesRegex(ValueError, "Stage N failed"):
                stage(self.cfg)
        self.assertEqual(v23_decide.decide_stage(self.cfg)["decision"], v23_decide.INCONCLUSIVE)
        checks = read_json(self.out / "checks.json")
        self.assertEqual((checks["exclusion_applied"], checks["clips_removed"]), (False, 0))
        self.assertFalse((self.out / "clips.csv").exists())
        self.assertFalse((self.out / "notes.csv").exists())

    def run_all(self):
        self.worlds()
        v23_notes.notes_stage(self.cfg)
        self.assertFalse(self.rescored()["reproduced"])
        result = v23_decide.decide_stage(self.cfg)
        rows = {r["clip"]: r for r in read_table(self.out / "clips.csv")}
        return result["decision"], rows, read_json(self.out / "recount.json")

    def test_exclusion_is_applied(self):
        decision, rows, recount = self.run_all()
        notes = {r["note"]: r for r in read_table(self.out / "notes.csv")}
        self.assertEqual(notes[self.WRONG]["code"], "N1")
        self.assertEqual(notes[self.RARE]["code"], "N3")
        self.assertEqual(decision, v23_decide.ADMIT)
        removed = {n for n, r in rows.items() if r["removed"] == "yes"}
        expected = {n for n, c in self.clips.items() if c["label"] in ("C:maj", "F:maj")}
        self.assertEqual(removed, expected)
        self.assertEqual(set(rows), {*self.clips, "x/s3.wav"})  # nothing added, nothing lost
        self.assertEqual((rows["x/s3.wav"]["codes"], rows["x/s3.wav"]["removed"]), ("", ""))
        self.assertEqual(recount["removed"]["clips"], 9)
        self.assertEqual((recount["removed"]["only_N1"]["clips"]), 8)
        self.assertEqual((recount["removed"]["only_N3"]["clips"]), 1)
        self.assertEqual(recount["left"]["clips"], 16)
        self.assertEqual(recount["clips_by_group"]["root"]["C"], dict(before=8, after=0))
        self.assertFalse(recount["development"]["available"])
        self.assertIn("no audio", recount["development"]["reason"])
        self.assertEqual(recount["known_notes"]["by_code"], {"N1": 1, "not in the population": 1})
        with self.assertRaises(FileExistsError):
            v23_decide.decide_stage(self.cfg)

    def test_stops_mark_no_clip(self):
        self.cfg["stops"]["max_removed_share"] = 0.10
        decision, rows, recount = self.run_all()
        self.assertEqual(decision, v23_decide.TOO_MANY)
        self.assertEqual({r["removed"] for r in rows.values()}, {""})
        self.assertIn("N1", {r["codes"] for r in rows.values()})
        self.assertFalse(recount["exclusion_applied"])
        checks = read_json(self.out / "checks.json")
        self.assertEqual((checks["clips_removed"], checks["clips_the_rule_would_remove"]), (0, 9))
        self.assertNotIn("mask", checks)

    def test_too_few_hours_marks_no_clip(self):
        self.cfg["stops"]["min_hours_left"] = 0.5
        decision, rows, _ = self.run_all()
        self.assertEqual(decision, v23_decide.TOO_FEW_HOURS)
        self.assertEqual({r["removed"] for r in rows.values()}, {""})

    def test_known_notes_are_not_read_by_the_measuring_stages(self):
        del self.cfg["known_notes"]
        self.worlds()
        v23_notes.notes_stage(self.cfg)
        self.rescored()
        self.assertTrue((self.out / "notes.csv").exists())

    def test_changed_audio_stops_the_measurement(self):
        self.clips["x/00.wav"]["sha256"] = "0"
        self.worlds()
        with self.assertRaisesRegex(ValueError, "changed"):
            v23_notes.notes_stage(self.cfg)
        self.assertFalse((self.out / "notes.csv").exists())

    def segments(self, wins):
        rows = []
        for name, win in wins.items():
            row = dict(file=name, label="C:maj", quality="maj", inversion=0, tuning="1.0")
            row.update({f"c{pc}": 1 / 12 for pc in range(12)})
            rows.append(dict(row, win=win, first_half_win=win, second_half_win=1))
        return rows

    def test_development_scores_are_filtered_only_when_reproduced(self):
        gates = dict(P1_min_win_share=0.8, P4_min_win_share_each_half=0.8)
        rows = self.segments(dict(a=1, b=0, c=1, d=1))
        rows[2]["tuning"] = "no estimate"  # its stored wins must not count
        found = v23_decide.scores([dict(r, c0=r["c0"]) for r in rows], gates, False)
        self.cfg["rescore"]["expected"] = v23_notes.win_counts(found)
        self.assertEqual(
            self.cfg["rescore"]["expected"],
            dict(segments=4, P1=2, first_half=2, second_half=3),
        )
        self.worlds()
        with mock.patch.object(v23_notes, "rescore", lambda cfg, workers: (rows, found)):
            self.assertTrue(v23_notes.rescore_stage(self.cfg)["reproduced"])
        result = v23_decide.development_scores(self.cfg, gates, {"b"})
        self.assertEqual((result["before"]["P1"]["wins"], result["after"]["P1"]["wins"]), (2, 2))
        self.assertEqual(result["after"]["P1"]["segments"], 3)

    def test_rescoring_runs_the_v22_code_and_its_rows_give_the_same_scores(self):
        clips = [dict(c, latest=0.5, v2_rule="") for c in self.clips.values()]

        def in_process(function, tasks, workers, label):
            return [function(task) for task in tasks]

        with (
            mock.patch.object(v23_notes.v22_secd, "load_clips", lambda cfg: clips),
            mock.patch.object(v23_notes.base, "execute", in_process),
        ):
            rows, gates = v23_notes.rescore(self.cfg, 1)
        self.assertEqual(len(rows), sum(c["part"] == "development" for c in clips))
        write_rows(self.root / "rows.csv", rows)
        limits = dict(P1_min_win_share=0.8, P4_min_win_share_each_half=0.8)
        self.assertEqual(
            v23_decide.scores(read_table(self.root / "rows.csv"), limits, False), gates
        )

    def test_rescore_mismatch_is_unavailable_and_does_not_block(self):
        gates = dict(P1_min_win_share=0.8, P4_min_win_share_each_half=0.8)
        rows = self.segments(dict(a=1))
        found = v23_decide.scores(rows, gates, False)
        self.worlds()
        v23_notes.notes_stage(self.cfg)
        with mock.patch.object(v23_notes, "rescore", lambda cfg, workers: (rows, found)):
            self.assertFalse(v23_notes.rescore_stage(self.cfg)["reproduced"])
        self.assertEqual(v23_decide.decide_stage(self.cfg)["decision"], v23_decide.ADMIT)
        development = read_json(self.out / "recount.json")["development"]
        self.assertFalse(development["available"])
        self.assertIn("not reproduced", development["reason"])

    def test_world_stage_writes_counts(self):
        spec = self.cfg["validation"]
        spec["worlds"] = {"1": dict(seed=99, common_cents=0)}
        spec.update(moved_per_distance=2, moved_cents=[200], reported_only=2)
        spec["reported_only_cents"] = [60]
        v23_worlds.world_stage(self.cfg, "1")
        record = read_json(self.out / "validation-1.json")
        kinds = [r["judged_as"] for r in record["rows"]]
        table = v23_worlds.note_table(self.clips)
        self.assertEqual((kinds.count("moved"), kinds.count("reported")), (2, 2))
        self.assertEqual(len(kinds), len(table))
        moved = [r for r in record["rows"] if r["moved_cents"]]
        self.assertTrue(all(len(table[r["note"]]) >= 5 for r in moved))
        self.assertEqual(record["counts"]["clips"], len(self.clips))


if __name__ == "__main__":
    unittest.main()
