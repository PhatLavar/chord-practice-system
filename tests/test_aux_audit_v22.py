"""AUX-AUDIT-v2.2: estimator on simple tones, cap, split, choice rule, stage order, decision.

The tones and the seed here are the tests' own; neither the locked V2 draw nor the accuracy of
the estimator on the V2 generator is touched.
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
from acr.common.io import read_json, write_json
from acr.data.auxaudit import note_tuning, spans, string_mix
from acr.data.auxaudit.labels import chord_set
from acr.experiments.auxaudit import v2_audit, v22_decide, v22_secd, v22_validation
from acr.experiments.auxaudit.common import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v2.2.json"
RATE = 22050
TEST_SEED = 7


def tone(notes, seconds, cents=0.0, harmonics=6, start=0.0, per_note=None, noise=1e-5):
    t = np.arange(int(round(seconds * RATE))) / RATE
    total = np.random.default_rng(TEST_SEED).normal(0, noise, len(t))
    for i, midi in enumerate(notes):
        own = cents + (per_note[i] if per_note else 0.0)
        f = note_tuning.frequency(midi) * 2 ** (own / 1200)
        gate = np.clip((t - start) / 0.005, 0, 1)
        for h in range(1, harmonics + 1):
            total += gate * np.sin(2 * np.pi * h * f * (t - start)) / h
    return (0.1 * total).astype(np.float32)


def cents_of(samples, notes):
    return note_tuning.estimate(samples, RATE, notes, 0.0, len(samples) / RATE)["cents"]


class Estimator(unittest.TestCase):
    CHORD = [48, 64, 67]

    def test_known_offsets_including_beyond_50_cents(self):
        for seconds in (0.372, 0.5, 1.0):
            for cents in (-60, -49, -30, 0, 20, 49, 55, 70):
                with self.subTest(seconds=seconds, cents=cents):
                    found = cents_of(tone(self.CHORD, seconds, cents), self.CHORD)
                    self.assertIsNotNone(found)
                    self.assertLessEqual(abs(found - cents), 5)

    def test_median_over_notes(self):
        notes = [50, 57, 66]
        found = cents_of(tone(notes, 1.0, 10, per_note=[0, 0, -15]), notes)
        self.assertLessEqual(abs(found - 10), 3)

    def test_shared_partials_are_dropped(self):
        # C4 and G4: 3 x C4 and 2 x G4 are 2 cents apart, so are 6 x C4 and 4 x G4.
        usable = note_tuning.usable_partials([60, 67], 1.0, RATE)
        ratio = {n: [round(f / note_tuning.frequency(n)) for f in p] for n, p in usable.items()}
        self.assertEqual(ratio, {60: [1, 2, 4, 5], 67: [1, 3, 5, 6]})

    def test_close_low_notes_are_unresolved_in_a_short_span(self):
        # C3 (130.8 Hz) and D3 (146.8 Hz) are 200 cents but only 16 Hz apart.
        self.assertIn(note_tuning.frequency(48), note_tuning.usable_partials([48, 50], 1, RATE)[48])
        short = note_tuning.usable_partials([48, 50], 0.2, RATE)[48]
        self.assertNotIn(note_tuning.frequency(48), short)

    def test_range_unison_and_octave(self):
        low = note_tuning.usable_partials([36], 1.0, RATE)[36]  # C2 = 65.4 Hz: harmonics 2-6
        self.assertEqual(len(low), 5)
        high = note_tuning.usable_partials([108], 1.0, RATE)[108]  # C8 = 4186 Hz: 1 and 2
        self.assertEqual(len(high), 2)
        self.assertEqual(list(note_tuning.usable_partials([60, 60], 1.0, RATE)), [60])
        for upper in (72, 84):
            usable = note_tuning.usable_partials([60, upper], 1.0, RATE)
            self.assertEqual(usable[upper], [])
        odd = note_tuning.usable_partials([60, 72], 1.0, RATE)[60]
        base = note_tuning.frequency(60)
        self.assertEqual([round(f / base) for f in odd], [1, 3, 5])

    def test_no_estimate(self):
        def result(samples, notes):
            return note_tuning.estimate(samples, RATE, notes, 0.0, len(samples) / RATE)

        silent = result(np.zeros(RATE, dtype=np.float32), self.CHORD)
        self.assertEqual((silent["cents"], silent["reason"]), (None, "silent span"))
        one = result(tone([60], 1.0), [60])
        self.assertEqual((one["cents"], one["reason"]), (None, "under 2 notes measured"))
        # An octave pair leaves one measurable note.
        self.assertIsNone(result(tone([60, 72], 1.0), [60, 72])["cents"])
        far = result(tone(self.CHORD, 1.0, 79), self.CHORD)
        self.assertEqual((far["cents"], far["reason"]), (None, "offset beyond 75 cents"))

    def test_detuning_moves_the_estimate_past_50(self):
        samples = tone(self.CHORD, 1.0, 30)
        before = cents_of(samples, self.CHORD)
        after = v22_validation.moved_estimate(samples, RATE, self.CHORD, 0.0, 1.0, 30)
        self.assertLessEqual(abs(after - before - 30), 3)
        self.assertGreater(after, 50)

    def test_config_repeats_the_code_constants(self):
        c, n = read_json(CONFIG)["estimator"], note_tuning
        self.assertEqual(
            [c[k] for k in list(c)[1:]],
            [
                n.MIN_FFT,
                [n.HARMONICS[0], n.HARMONICS[-1]],
                n.LOWEST_HZ,
                n.HIGHEST_FRACTION,
                n.SHARED_CENTS,
                n.SHARED_BINS,
                [int(n.COARSE_CENTS[0]), int(n.COARSE_CENTS[-1])],
                n.SMOOTH_CENTS,
                n.FINE_CENTS,
                n.FLOOR_CENTS,
                n.STAND_OUT_DB,
                n.CONVERGED_CENTS,
                n.MAX_PASSES,
                n.MIN_NOTES,
                n.MAX_OFFSET_CENTS,
            ],
        )


class Validation(unittest.TestCase):
    def test_generator_is_seeded_and_reports_the_median_offset(self):
        a, true = string_mix.mix([48, 60, 67], 0.5, np.random.default_rng(TEST_SEED))
        b, again = string_mix.mix([48, 60, 67], 0.5, np.random.default_rng(TEST_SEED))
        self.assertEqual((a.tobytes(), true), (b.tobytes(), again))
        self.assertEqual((len(a), a.dtype), (11025, np.float32))
        self.assertLessEqual(abs(true), 75)

    def test_judge_limits(self):
        limits = read_json(CONFIG)["validation"]

        def holds(good, bad, missing):
            errors = [10.0] * good + [10.1] * bad + [None] * missing
            return v22_validation.judge([dict(error=e) for e in errors], limits)["holds"]

        self.assertTrue(holds(190, 10, 0))
        self.assertFalse(holds(189, 11, 0))
        self.assertTrue(holds(196, 0, 4))
        self.assertFalse(holds(195, 0, 5))
        self.assertIsNone(v22_validation.jazznet_error(None, 1.0, 10))
        self.assertIsNone(v22_validation.jazznet_error(1.0, None, 10))
        self.assertEqual(v22_validation.jazznet_error(30.0, 60.0, 30), 0.0)

    def test_plans_use_only_eligible_clips(self):
        cfg = read_json(CONFIG)
        clips = {f"c{i}": [40, 104] for i in range(200)}
        clips.update(low=[35, 60], high=[60, 105])
        plan = v22_validation.jazznet_plan(cfg, clips)
        self.assertEqual({p["clip"] for p in plan}, {f"c{i}" for i in range(200)})
        self.assertEqual({p["seconds"] for p in plan}, {0.372, 0.5, 0.75, 1.0})
        self.assertEqual({p["cents"] for p in plan}, {-30, -20, -10, 10, 20, 30})
        del clips["c0"]
        with self.assertRaisesRegex(ValueError, "V1"):
            v22_validation.jazznet_plan(cfg, clips)


class CapAndRules(unittest.TestCase):
    def test_cap_shortens_only_long_spans(self):
        samples = tone([60, 64, 67], 1.6, start=0.2)
        whole = v22_secd.capped_span(samples, RATE, 1.5, None)
        self.assertEqual(whole, spans.find_span(samples, RATE, 1.5))
        for cap in (1.0, 0.75, 0.5):
            span = v22_secd.capped_span(samples, RATE, 1.5, cap)
            self.assertEqual(span["start"], whole["start"])
            self.assertLessEqual(span["end"], whole["start"] + cap + 1e-9)
            self.assertGreater(span["end"], whole["start"] + cap - 512 / RATE)
            self.assertGreater(span["seconds"], spans.MIN_SPAN_SECONDS)
        short = v22_secd.capped_span(samples, RATE, 0.7, None)
        self.assertEqual(v22_secd.capped_span(samples, RATE, 0.7, 1.0), short)

    def test_rules(self):
        long, short = dict(seconds=0.5), dict(seconds=0.37)
        cases = [
            (None, None, "S3"),
            (short, None, "S3"),
            (short, 50.0, "S3"),
            (long, None, "S5 no estimate"),
            (long, 33.0, ""),
            (long, -33.1, "S5"),
        ]
        for span, cents, rule in cases:
            self.assertEqual(v22_secd.span_rule(span, cents), rule)

    def test_choice_rule(self):
        def choose(*weaker):
            caps = [None, 1.0, 0.75, 0.5]
            return v22_secd.choose_cap([(c, 0.99, w) for c, w in zip(caps, weaker)], 0.9, 0.5)[0]

        self.assertIsNone(choose(0.9, 0.95, 0.99, 0.99))
        self.assertEqual(choose(0.89, 0.91, 0.99, 0.99), 1.0)
        self.assertEqual(choose(0.5, 0.5, 0.9, 0.8), 0.75)
        self.assertEqual(choose(0.5, 0.95 - 0.06, 0.8, 0.9), 0.5)
        self.assertEqual(choose(0.5, 0.5, 0.5, 0.5), 0.5)
        first_half_weak = [(None, 0.5, 0.99), (1.0, 0.92, 0.91), (0.75, 1, 1), (0.5, 1, 1)]
        self.assertEqual(v22_secd.choose_cap(first_half_weak, 0.9, 0.5)[0], 1.0)

    def test_split(self):
        cfg = read_json(CONFIG)
        parts = [v22_secd.part_of(cfg, f"secd-{i}") for i in range(6)]
        self.assertEqual(parts, ["confirmation"] * 5 + ["development"])

    def test_notes_near_their_maximum(self):
        notes = [60, 64, 67]
        steady = tone(notes, 1.0)
        span = dict(start=0.0, end=1.0)
        self.assertTrue(v22_secd.notes_near_maximum(steady, RATE, notes, span, 0.0))
        faded = steady - tone([64], 1.0, noise=0) * np.linspace(0, 1, RATE).clip(0, 0.5) * 2
        self.assertFalse(v22_secd.notes_near_maximum(faded, RATE, notes, span, 0.0))


GATES = dict(P1_min_win_share=0.8, P4_min_win_share_each_half=0.8)


def scored(name, label="C:maj", win=True):
    vector = np.zeros(12)
    vector[sorted(chord_set(label if win else "F#:maj"))] = 1 / 3
    base = dict(key=name, file=name, type="chord-clip", label=label, set=chord_set(label))
    return dict(base, vector=vector, halves=[vector, vector], duplicate_of=None, cents=0.0)


class Losses(unittest.TestCase):
    def test_no_estimate_counts_as_a_loss(self):
        clips = [scored(str(i)) for i in range(8)]
        lost = [dict(scored(f"n{i}"), cents=None) for i in range(2)]  # its vectors would win
        result = v22_secd.p1_p4(clips, lost, GATES)
        for gate in (result["P1"], result["P4"]["first_half"], result["P4"]["second_half"]):
            self.assertEqual((gate["segments"], gate["wins"], gate["holds"]), (10, 8, True))
        more = v22_secd.p1_p4(clips, lost + [scored("n2")], GATES)
        self.assertFalse(more["P1"]["holds"] or more["P4"]["holds"])

    def test_k4_plain_difference_and_missing_estimates(self):
        plan = dict(a=30, b=30, c=10, d=10)
        before = dict(a=30.0, b=30.0, c=None, d=0.0)
        after = dict(a=58.0, b=-40.0, c=10.0, d=None)
        result = v22_secd.k4(plan, before, after, 10, 0.25)
        self.assertEqual([r["moved"] for r in result["rows"]], [True, False, False, False])
        self.assertEqual((result["no_estimate"], result["valid"]), (2, True))

    def test_k2_needs_all_three_to_fail(self):
        def wrong(first, second):
            clips = []
            for i in range(10):
                good, bad = scored(str(i))["vector"], scored(str(i), win=False)["vector"]
                halves = [good if i < first else bad, good if i < second else bad]
                clips.append(dict(scored(str(i), win=False), halves=halves))
            return clips

        def valid(clips):
            with mock.patch.object(v22_secd.base, "wrong_pairs", lambda s, seed: s):
                return v22_secd.k2(clips, 1, GATES)["valid"]

        self.assertTrue(valid(wrong(7, 7)))
        self.assertFalse(valid(wrong(8, 0)))
        self.assertFalse(valid(wrong(0, 8)))
        self.assertFalse(valid([scored(str(i)) for i in range(10)]))


class Decision(unittest.TestCase):
    def test_every_row_of_the_outcome_table(self):
        def outcome(holds=True, complete=True, k3=True, **controls):
            valid = dict(dict(K1=True, K2=True, K4=True), **controls)
            record = dict(
                gates_hold=holds,
                gates=dict(P3=dict(complete=complete)),
                controls={k: dict(valid=v) for k, v in valid.items()},
            )
            return v22_decide.decide(True, "pass", v22_decide.pitch_outcome(record, dict(valid=k3)))

        self.assertEqual(v22_decide.decide(False), v22_decide.NOT_RUN)
        self.assertTrue(v22_decide.NOT_RUN.startswith("INCONCLUSIVE"))
        self.assertEqual(v22_decide.decide(True, "fail"), "REJECT")
        self.assertEqual(outcome(), v22_decide.ADMIT)
        self.assertEqual(outcome(holds=False), "REJECT")
        for change in (
            dict(K1=False),
            dict(K2=False),
            dict(K4=False),
            dict(complete=False),
            dict(holds=False, complete=False),
            dict(holds=False, K1=False),
            dict(holds=False, K4=False),
            dict(holds=False, k3=False),
        ):
            self.assertEqual(outcome(**change), v22_decide.INCONCLUSIVE, change)
        with self.assertRaises(ValueError):
            v22_decide.decide(True, "pass", None)

    def test_development_clips_need_80_percent_everywhere(self):
        def included(p1, first, second):
            halves = dict(first_half=dict(win_share=first), second_half=dict(win_share=second))
            return v22_decide.development_included(dict(P1=dict(win_share=p1), P4=halves), GATES)

        self.assertTrue(included(0.8, 0.8, 0.8))
        for shares in ((0.79, 1, 1), (1, 0.79, 1), (1, 1, 0.79)):
            self.assertFalse(included(*shares))

    def test_pins_match_this_checkout(self):
        cfg = load(CONFIG)
        for pin in cfg["receipts"].values():
            self.assertEqual(lf_sha256(ROOT / pin["path"]), pin["sha256_lf"], pin["path"])
        self.assertEqual(set(v22_decide.carried_checks(cfg)), set(v22_decide.CARRIED))
        with mock.patch.object(v22_decide.base, "environment", lambda: dict(libraries={})):
            self.assertIn("library versions differ", v22_decide.k3_carries(cfg))


QUALITIES = {"C:maj": [48, 64, 67], "D:min": [50, 65, 69], "E:maj": [52, 68, 71]}


class Stages(unittest.TestCase):
    """Development, confirmation and decision on small synthetic clips, without tag or pool."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load(CONFIG)
        self.out = self.root / "reports"
        self.cfg["layout"]["reports_root"] = self.out.as_posix()
        self.v2 = copy.deepcopy(v22_validation.inherited(self.cfg))
        self.v2["controls"].update(K1_files=4, K4_files=4)
        self.v2["thresholds"]["A5_min_hours_after_masks"] = 0.0
        self.clips = []
        for i in range(18):
            label = list(QUALITIES)[i % 3]
            self.add(
                f"x/{i:02d}.wav", label, QUALITIES[label], 1.3, "secd-5" if i < 6 else "secd-1"
            )
        self.add("x/far.wav", "C:maj", [48, 64, 67], 1.3, "secd-1", cents=45)
        self.add("x/none.wav", "C:maj", None, 1.3, "secd-1")
        self.add("x/short.wav", "C:maj", [48, 64, 67], 0.4, "secd-1")

        def in_process(function, tasks, workers, label):
            return [function(task) for task in tasks]

        for target, name, value in (
            (v22_secd, "begin", lambda cfg: dict(tag_commit="t")),
            (v22_decide, "begin", lambda cfg: dict(tag_commit="t")),
            (v22_validation, "begin", lambda cfg: dict(tag_commit="t")),
            (v22_secd, "inherited", lambda cfg: self.v2),
            (v22_secd, "load_clips", lambda cfg: copy.deepcopy(self.clips)),
            (v22_secd, "check_sources", lambda cfg: len(self.clips)),
            (v22_secd, "pool_map", in_process),
            (v22_secd.base, "execute", in_process),
            (v22_secd, "committed", lambda path: self.is_committed),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.is_committed = True

    def add(self, name, label, notes, seconds, component, cents=0):
        path = self.root / Path(name).name
        if notes is None:  # the listed notes are not there: noise only
            notes = QUALITIES[label]
            samples = np.random.default_rng(TEST_SEED).normal(0, 0.05, int(1.5 * RATE))
            samples[: RATE // 10] *= 1e-4
        else:
            wobble = len(self.clips) * 0.1  # no two files are byte-identical
            samples = tone(notes, 1.5, cents + wobble, start=0.1)
        sf.write(path, samples, RATE, subtype="PCM_16")
        self.clips.append(
            dict(
                clip=name,
                source=path.as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                label=label,
                root=label.split(":")[0],
                quality=label.split(":")[1],
                inversion=0,
                notes=notes,
                latest=seconds,
                v2_rule="",
                component=component,
                part=v22_secd.part_of(self.cfg, component),
            )
        )

    def validated(self, jazznet=True, strings=True):
        self.out.mkdir(exist_ok=True)
        for part, holds in (("jazznet", jazznet), ("strings", strings)):
            write_json(self.out / f"validation-{part}.json", dict(holds=holds))

    def test_order_and_refusals(self):
        for stage in (v22_secd.development_stage, v22_secd.confirmation_stage):
            with self.assertRaisesRegex(FileNotFoundError, "v22-jazznet"):
                stage(self.cfg)
        with self.assertRaises(FileNotFoundError):
            v22_decide.decide_stage(self.cfg)
        self.validated()
        with self.assertRaisesRegex(FileNotFoundError, "development stage first"):
            v22_secd.confirmation_stage(self.cfg)
        v22_secd.development_stage(self.cfg)
        with self.assertRaises(FileExistsError):
            v22_secd.development_stage(self.cfg)
        with self.assertRaisesRegex(FileNotFoundError, "confirmation stage first"):
            v22_decide.decide_stage(self.cfg)
        self.is_committed = False
        with self.assertRaisesRegex(ValueError, "Commit"):
            v22_secd.confirmation_stage(self.cfg)
        self.is_committed = True
        development = read_json(self.out / "development.json")
        write_json(self.out / "development.json", dict(development, edited=1))
        with self.assertRaisesRegex(ValueError, "not the one"):
            v22_secd.confirmation_stage(self.cfg)
        self.assertFalse((self.out / "timing.json").exists())

    def test_failed_validation_stops_everything(self):
        for failed in ("jazznet", "strings"):
            self.validated(**{failed: False})
            for stage in (v22_secd.development_stage, v22_secd.confirmation_stage):
                with self.assertRaisesRegex(ValueError, "SECD may not be run"):
                    stage(self.cfg)
        self.assertEqual(v22_decide.decide_stage(self.cfg)["decision"], v22_decide.NOT_RUN)
        with self.assertRaises(FileExistsError):
            v22_decide.decide_stage(self.cfg)
        with self.assertRaises(FileExistsError):
            v22_validation.validation_stage(self.cfg, "jazznet")

    def test_run_through(self):
        self.validated()
        self.assertIsNone(v22_secd.development_stage(self.cfg)["cap_seconds"])
        rows = read_json(self.out / "development.json")["candidates"]
        self.assertEqual([r["cap_seconds"] for r in rows], [None, 1.0, 0.75, 0.5])
        self.assertTrue(all(r["P1"]["segments"] == 6 for r in rows))
        v22_secd.confirmation_stage(self.cfg)
        rules = {r["clip"]: r["rule"] for r in v2_audit.read_table(self.out / "clips.csv")}
        self.assertEqual(rules["x/far.wav"], "S5")
        self.assertEqual(rules["x/none.wav"], "S5 no estimate")
        self.assertEqual(rules["x/short.wav"], "S3")
        self.assertEqual(sum(r == "" for r in rules.values()), 18)
        result = read_json(self.out / "pitch_check.json")
        # 12 scored clips win; the clip without an estimate is the one loss; S3 and S5 are out.
        halves = [result["gates"]["P4"][h] for h in v22_secd.HALVES]
        for gate in (result["gates"]["P1"], *halves):
            self.assertEqual((gate["segments"], gate["wins"]), (13, 12))
        report = result["report_only"]
        self.assertEqual(report["with_every_S5_clip_lost"]["P1"]["segments"], 14)
        self.assertEqual(report["all_clips"]["P1"], dict(segments=19, wins=18, win_share=18 / 19))
        self.assertTrue(result["controls"]["K1"]["valid"])
        self.assertFalse(result["gates"]["P3"]["complete"])
        table = {r["file"]: r for r in v2_audit.read_table(self.out / "segments.csv")}
        self.assertEqual(
            (table["x/none.wav"]["tuning"], table["x/none.wav"]["win"]), ("no estimate", "0")
        )
        with self.assertRaises(FileExistsError):
            v22_secd.confirmation_stage(self.cfg)
        k3 = (dict(valid=True), "test")
        with mock.patch.object(v22_decide, "k3_record", lambda cfg: k3):
            decided = v22_decide.decide_stage(self.cfg)
        self.assertEqual(decided["decision"], v22_decide.INCONCLUSIVE)  # most P3 groups missing
        checks = read_json(self.out / "checks.json")
        self.assertEqual((checks["status"]["A5"], checks["status"]["A7"]), ("pass", "pass"))

    def test_a5_floor_rejects_without_scoring(self):
        self.validated()
        v22_secd.development_stage(self.cfg)
        self.v2["thresholds"]["A5_min_hours_after_masks"] = 0.5
        self.assertEqual(v22_secd.confirmation_stage(self.cfg)["A5"], "fail")
        self.assertFalse((self.out / "pitch_check.json").exists())
        self.assertEqual(v22_decide.decide_stage(self.cfg)["decision"], "REJECT")

    def test_k4_draw_is_fresh(self):
        names = [f"c{i}" for i in range(9)]
        clips = [dict(file=n, low=40, high=80) for n in names]
        used = self.root / "used.json"
        rows = [dict(file=n) for n in names[:4]]
        write_json(used, dict(controls=dict(K4=dict(rows=rows))))
        self.cfg["receipts"]["pitch_check"] = dict(path=used.as_posix())
        _, plan = v22_secd.control_plans(self.cfg, clips[:8], clips[8:])
        self.assertEqual(len(plan), 4)
        self.assertFalse(set(plan) & set(names[:4]))
        with self.assertRaisesRegex(ValueError, "K4"):
            v22_secd.control_plans(self.cfg, clips[:7], [])

    def test_changed_audio_is_refused(self):
        task = v22_secd.span_tasks(self.clips[:1], [None], False)[0]
        with self.assertRaisesRegex(ValueError, "changed"):
            v22_secd.measure_clip(dict(task, sha256="0"))


if __name__ == "__main__":
    unittest.main()
