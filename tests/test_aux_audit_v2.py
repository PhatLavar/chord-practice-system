"""AUX-AUDIT-v2: known-answer tests of L1-L5, S1-S6, P3, P4, K4, the decision and the stages."""

import copy
import csv
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf

from acr.common.io import read_json, write_json
from acr.data.auxaudit import isolated, pitch, secd, spans
from acr.data.auxaudit.archive import safe_unpack
from acr.data.auxaudit.filter_memo import reused_filters
from acr.data.auxaudit.labels import TONES, chord_set
from acr.data.auxaudit.signal import HOP
from acr.experiments.auxaudit import v2_audit, v2_decide, v2_pitch
from acr.experiments.auxaudit.common import load
from acr.vocabulary import encode

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v2.json"
STEPS = list(secd.STEPS)
RATE = 22050
CODES = {f"{i:02d}": n for i, n in enumerate((f"{s}{o}" for o in range(2, 8) for s in STEPS), 1)}
CODE_OF = {name: code for code, name in CODES.items()}
WORDS = {"maj": "major", "min": "minor", "dim": "diminished", "aug": "augmented", "hdim7": "m7b5"}


def note_name(midi):
    return f"{STEPS[midi % 12]}{midi // 12 - 1}"


def tone(notes, seconds, rate=RATE, cents=0.0, silence=0.0):
    """Harmonic tones: `notes` is a list of MIDI numbers or (MIDI, start, end)."""
    t = np.arange(int(seconds * rate)) / rate
    result = np.zeros(len(t), dtype=np.float64)
    for item in notes:
        midi, start, end = item if isinstance(item, tuple) else (item, silence, seconds)
        frequency = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
        gate = (t >= start) & (t < end)
        fade = np.clip((t - start) / 0.005, 0, 1) * np.clip((end - t) / 0.005, 0, 1)
        for harmonic in (1, 2):
            result += (
                gate * fade * np.sin(2 * np.pi * frequency * harmonic * (t - start)) / harmonic**2
            )
    return (0.15 * result).astype(np.float32)


def wav(samples, rate=RATE):
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def secd_row(root, quality, notes, durations=None, technique="09"):
    """A metadata row whose three or four facts agree. `notes`: MIDI, cello upwards."""
    instruments = ["cello", "viola", "violin2", "violin1"]
    if len(notes) == 3:
        instruments.remove("violin2")
    durations = durations or [1.0] * len(notes)
    named = {"hdim7": "m7b5"}.get(quality, quality)
    codes = "_".join(
        f"{secd.INSTRUMENTS[i]}{CODE_OF[note_name(n)]}1{technique}"
        for i, n in zip(instruments, notes)
    )
    low = TONES[quality].index((min(notes) - secd.STEPS[root]) % 12)
    row = dict(
        chord_name=root + named,
        root_pitch=root,
        inversion=secd.INVERSIONS[low],
        quality=WORDS.get(quality, quality),
        chord_filename=f"{root}{named}{'_' if len(notes) == 4 else ''}{codes}o.wav",
    )
    for i, n, d in zip(instruments, notes, durations):
        row[i + "_pitch"] = note_name(n)
        row[i + "_file"] = f"x/{i}_{note_name(n)}.wav"
        row[i + "_audible_duration"] = str(d)
    return row


def parsed(root, quality, notes, **changes):
    return secd.parse_row(dict(secd_row(root, quality, notes), **changes), "f", CODES)


class SecdLabels(unittest.TestCase):
    def test_l1_every_quality_maps_and_encodes(self):
        self.assertEqual(
            secd.QUALITIES,
            {
                "major": "maj",
                "minor": "min",
                "diminished": "dim",
                "augmented": "aug",
                "7": "7",
                "maj7": "maj7",
                "min7": "min7",
                "m7b5": "hdim7",
            },
        )
        for quality in secd.QUALITIES.values():
            clip = parsed("Fs", quality, [42 + 12 + t for t in TONES[quality]])
            self.assertEqual((clip["label"], clip["disagreements"]), (f"F#:{quality}", []))
            self.assertGreater(encode(clip["label"]), 0)
            self.assertEqual(chord_set(clip["label"]), {(6 + t) % 12 for t in TONES[quality]})

    def test_l2_removes_exactly_the_same_note_chords(self):
        removed = set()
        for quality in dict.fromkeys(secd.QUALITIES.values()):
            for inversion, low in enumerate(TONES[quality]):
                notes = [48 + low] + [60 + t for t in TONES[quality] if t != low]
                clip = parsed("C", quality, notes)
                self.assertEqual(clip["inversion"], inversion)
                if secd.rule(clip) == "L2":
                    removed.add((quality, inversion))
        self.assertEqual(removed, {("aug", 1), ("aug", 2), ("min7", 1), ("hdim7", 1)})

    def test_l3_catches_each_disagreement_and_wins_over_l2(self):
        good = secd_row("C", "maj", [48, 64, 67])
        self.assertEqual(secd.rule(secd.parse_row(good, "f", CODES)), "")
        cases = {
            "root": dict(root_pitch="D"),
            "quality": dict(quality="minor"),
            "pitch": dict(viola_pitch="F4"),
            "chord name": dict(chord_name="Dmaj"),
            "file code": dict(chord_filename=good["chord_filename"].replace("_4", "_2")),
            "file name": dict(chord_filename="Cmaj.wav"),
        }
        for name, change in cases.items():
            with self.subTest(name):
                self.assertEqual(secd.rule(secd.parse_row(dict(good, **change), "f", CODES)), "L3")
        both = parsed("C", "aug", [52, 60, 68], chord_name="Daug")
        self.assertTrue(both["ambiguous"])
        self.assertEqual(secd.rule(both), "L3")

    def test_s6_range_and_shortest_note(self):
        ds = v2_audit.Secd.__new__(v2_audit.Secd)
        self.assertEqual(ds.range_rule(dict(notes=[21, 116])), "")
        self.assertEqual(ds.range_rule(dict(notes=[20, 60])), "S6")
        self.assertEqual(ds.range_rule(dict(notes=[60, 117])), "S6")
        row = secd_row("C", "maj", [48, 64, 67], durations=[1.5, 0.6, 0.9])
        self.assertEqual(secd.parse_row(row, "f", CODES)["shortest_note"], 0.6)

    def test_pitch_codes_and_junk(self):
        guide = (
            "x\n### Pitch Codes\n\n```\n01 = A2\n04 = C2\n15 = Cs3\n```\n### Dynamics\n05 = D9\n"
        )
        self.assertEqual(secd.pitch_codes(guide), {"01": "A2", "04": "C2", "15": "Cs3"})
        self.assertEqual([secd.midi(p) for p in ("C2", "Fs3", "A4")], [36, 54, 69])
        for name in ("__MACOSX/a/._x.wav", "a/._x.wav", "a/.DS_Store"):
            self.assertTrue(secd.is_junk(name))
        self.assertFalse(secd.is_junk("triads_strict/wav/x.wav"))


class IsolatedLabels(unittest.TestCase):
    def test_l1_folder_is_the_label(self):
        cases = {
            "Train/Bm/Hm_acoustic_guitar_fender_fa_series_7.wav": ("B:min", True),
            "Train/A#m/A#m_acoustic_guitar_fender_fa_series_test_3.wav": ("A#:min", True),
            "Test/C/C_acoustic_guitar_fender_fa_series_test_1.wav": ("C:maj", True),
            "Test/C/D_acoustic_guitar_fender_fa_series_test_1.wav": ("C:maj", False),
        }
        for path, (label, agrees) in cases.items():
            clip = isolated.parse_path(path)
            self.assertEqual(
                (clip["label"], clip["name_agrees"], clip["rule"]), (label, agrees, "")
            )
            self.assertGreater(encode(label), 0)

    def test_l4_and_l5(self):
        garage = isolated.parse_path("Train/Am/Am_garage_band_acoustic_1.wav")
        self.assertEqual(garage["rule"], "L4")
        noise = isolated.parse_path("Train/Noise/123_stadium.wav")
        self.assertEqual((noise["rule"], noise["label"]), ("L5", "X"))
        for bad in ("Dev/C/C_x_1.wav", "Train/Crowd/C_x_1.wav"):
            with self.assertRaises(ValueError):
                isolated.parse_path(bad)

    def test_card_slow_numbers(self):
        def slow(split, folder, numbers):
            path = f"{split}/{folder}/{folder}_fender_series_"
            return [n for n in numbers if isolated.card_slow(f"{path}{n}.wav")]

        self.assertEqual(slow("Train", "C", range(1, 26)), [5, 6, 14, 15, 23, 24])
        self.assertEqual(slow("Test", "C", range(1, 7)), [4])
        self.assertEqual(slow("Test", "Bm", (1, 3, 5, 6, 7, 8)), [])


class Spans(unittest.TestCase):
    def test_s1_span_starts_at_the_onset_and_ends_with_the_shortest_note(self):
        samples = tone([(60, 0.3, 2.0), (64, 0.3, 1.2), (67, 0.3, 2.0)], 2.0)
        span = spans.find_span(samples, RATE, latest=1.2)
        self.assertAlmostEqual(span["start"], 0.3, delta=0.05)
        self.assertLessEqual(span["end"], 1.2 + 1e-9)
        self.assertGreater(span["end"], 1.2 - HOP / RATE)
        self.assertAlmostEqual(span["seconds"], span["end"] - span["start"], places=6)
        self.assertAlmostEqual(
            span["window_inside_seconds"], span["seconds"] - 16384 / 44100, places=6
        )

    def test_s1_quiet_frames_are_not_kept(self):
        samples = tone([(60, 0.0, 0.8)], 2.0)
        span = spans.find_span(samples, RATE, latest=2.0)
        self.assertLess(span["end"], 0.95)
        self.assertIsNone(spans.find_span(np.zeros(RATE, dtype=np.float32), RATE))
        self.assertIsNone(spans.find_span(samples, RATE, latest=0.001))

    def test_s2_keeps_a_slow_strum_from_its_first_onset(self):
        # Strings enter one by one; v2.1 keeps the span from the first of them.
        samples = tone([(60, 0.2, 2.0), (64, 0.6, 2.0), (67, 1.0, 2.0)], 2.0)
        span = spans.find_span(samples, RATE)
        self.assertAlmostEqual(span["start"], 0.2, delta=0.05)
        self.assertAlmostEqual(span["end"], 2.0, delta=0.05)
        self.assertAlmostEqual(span["seconds"], span["end"] - span["start"], places=6)

    def test_s3_and_s5_limits(self):
        self.assertEqual(spans.span_rule(dict(seconds=0.3719), 0), "S3")
        self.assertEqual(spans.span_rule(dict(seconds=0.372), 0), "")
        self.assertEqual(spans.span_rule(None, None), "S3")
        cents = {-34: "S5", -33: "", 0: "", 33: "", 34: "S5", -50: "S5"}
        for value, rule in cents.items():
            self.assertEqual(spans.span_rule(dict(seconds=1.0), value), rule)

    def test_s5_estimates_a_known_offset(self):
        for cents in (-30, 0, 20):
            samples = tone([57, 61, 64], 1.5, cents=cents)
            estimate = spans.tuning_cents(samples, RATE, 0.1, 1.4)
            self.assertLessEqual(abs(estimate - cents), 5)

    def test_runs_and_halves(self):
        self.assertEqual(spans.runs(np.array([0, 1, 1, 0, 1], dtype=bool)), [(1, 3), (4, 5)])
        self.assertEqual(spans.halves(1.0, 2.0), [(1.0, 2.0), (1.0, 1.5), (1.5, 2.0)])

    def test_config_repeats_the_code_constants(self):
        cfg = read_json(CONFIG)
        rules, feature = cfg["rules"], cfg["measurement"]
        self.assertEqual(rules["S3_min_span_seconds"], spans.MIN_SPAN_SECONDS)
        self.assertEqual(rules["S5_max_cents"], spans.MAX_CENTS)
        slow = {k: sorted(v) for k, v in isolated.CARD_SLOW.items()}
        self.assertEqual(cfg["report_only"]["card_slow_numbers"], slow)
        self.assertEqual(tuple(rules["midi_range"]), pitch.MIDI_RANGE)
        self.assertEqual(rules["silence_db"], pitch.SILENCE_DB)
        self.assertEqual(
            (feature["edge_seconds"], feature["hop"], feature["fmin_hz"], feature["tie"]),
            (pitch.EDGE_SECONDS, HOP, pitch.FMIN, pitch.TIE),
        )
        numbers = {k: v for k, v in cfg["workers"].items() if k != "note"}
        self.assertLessEqual(sum(numbers.values()), 6)


def scored_clip(name, label, full, first, second, **extra):
    base = dict(
        key=name,
        file=name,
        type="chord-clip",
        label=label,
        set=chord_set(label),
        vector=full,
        halves=[first, second],
        audio=name,
        duplicate_of=None,
    )
    return dict(base, **extra)


def on(label):
    """A chroma vector that lies on the label's pitch classes only."""
    vector = np.zeros(12)
    vector[sorted(chord_set(label))] = 1 / len(chord_set(label))
    return vector


class PitchGates(unittest.TestCase):
    def test_p4_needs_both_halves(self):
        good, bad = on("C:maj"), on("D:maj")

        def share(losses_first, losses_second):
            clips = [
                scored_clip(
                    str(i),
                    "C:maj",
                    good,
                    bad if i < losses_first else good,
                    bad if i < losses_second else good,
                )
                for i in range(10)
            ]
            return v2_pitch.p4(clips, 0.8)

        self.assertTrue(share(2, 2)["holds"])
        for losses in ((3, 0), (0, 3)):
            self.assertFalse(share(*losses)["holds"])
        self.assertEqual(share(3, 0)["first_half"]["wins"], 7)
        self.assertEqual(share(3, 0)["second_half"]["wins"], 10)

    def test_p4_sees_a_label_that_holds_for_half_a_span(self):
        # C major turns into F major half-way.
        early, late = [(48, 0.1, 2), (55, 0.1, 1), (64, 0.1, 1)], [(57, 1, 2), (65, 1, 2)]
        samples = tone(early + late, 2.0)
        vectors = pitch.span_vectors(samples, RATE, spans.halves(0.0, 2.0), True)
        wins = [pitch.judge(v, chord_set("C:maj"))["win"] for v, _ in vectors[1:]]
        self.assertTrue(wins[0])
        self.assertFalse(wins[1])

    def test_card_slow_split_is_report_only(self):
        good, bad = on("C:maj"), on("D:maj")
        names = [f"Train/C/C_fender_series_{n}.wav" for n in range(1, 26)]
        clips = [
            scored_clip(n, "C:maj", good, bad if isolated.card_slow(n) else good, good, cents=0)
            for n in names
        ]
        for clip in clips:
            clip.update(raw="C:maj", quality="maj", stratum="x", start=0.0, end=1.0)
            clip.update(root="C", inversion=None, octave=None, group="C Train", non_vibrato=False)
        split = v2_pitch.card_slow_split(clips)
        self.assertEqual(
            split["card_slow_numbers"],
            dict(clips=6, first_half_win_share=0.0, second_half_win_share=1.0),
        )
        self.assertEqual(split["all_other_numbers"]["clips"], 19)
        self.assertEqual(split["all_other_numbers"]["first_half_win_share"], 1.0)

        # Whatever the split says, gates, controls and the A8 outcome stay the same.
        clips.append(dict(clips[0], key="d", file="Test/D/D_x_1.wav", audio="d", label="D:maj"))
        clips[-1].update(set=chord_set("D:maj"), group="D Test", root="D")
        results = []
        for s in clips:
            vector = on(s["label"])
            first = s["halves"][0]
            results.append((("clip", s["file"]), [(vector, 9), (first, 4), (vector, 4)], 0.0))
        plan, cents = {names[0]: 2}, {names[0]: 20}
        results += [(("K1", names[0]), [(bad, 9)], 0.0), (("K4", names[0]), 20, 0.0)]
        outcomes = []
        for fake in ({"first": 0.0}, {"first": 1.0}):
            with mock.patch.object(v2_pitch, "card_slow_split", lambda scored, value=fake: value):
                result, _ = v2_pitch.evaluate(
                    read_json(CONFIG),
                    "isolated-guitar-chords",
                    [dict(s) for s in clips],
                    [],
                    (plan, cents),
                    results,
                )
            self.assertEqual(result["report_only"].pop("halves_by_card_slow_strum"), fake)
            outcomes.append((result, v2_decide.pitch_outcome(result, dict(valid=True))))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_expected_p3_groups(self):
        groups = v2_pitch.expected_groups("secd")
        self.assertEqual(len(groups), 36)
        self.assertEqual(sum(g.startswith("root") for g in groups), 12)
        self.assertNotIn("quality aug inversion 1", groups)
        self.assertNotIn("quality min7 inversion 1", groups)
        self.assertEqual(len(set(v2_pitch.expected_groups("isolated-guitar-chords"))), 48)

    def test_p3_missing_and_flagged_groups(self):
        def clip(group, vector):
            return scored_clip(group, "C:maj", vector, None, None, group=group)

        names = v2_pitch.expected_groups("isolated-guitar-chords")
        clips = [clip(n, on("C:maj")) for n in names]
        result = v2_pitch.p3("isolated-guitar-chords", clips)
        self.assertTrue(result["holds"] and result["complete"])
        self.assertFalse(v2_pitch.p3("isolated-guitar-chords", clips[1:])["complete"])
        clips[0] = clip(names[0], on("D:maj"))
        self.assertEqual(v2_pitch.p3("isolated-guitar-chords", clips)["flagged_groups"], [names[0]])

    def test_k4_counts_moves_on_the_circle(self):
        moved = spans.cents_moved
        self.assertTrue(moved(5, 25, 20))
        self.assertTrue(moved(5, 15, 20) and moved(5, 35, 20))
        self.assertFalse(moved(5, 36, 20) or moved(5, 5, 20) or moved(5, -15, 20))
        self.assertTrue(moved(30, -40, 30))
        plan = {"a": 30, "b": 10}
        result = v2_pitch.k4(plan, dict(a=30, b=0), dict(a=-40, b=0), 10, 0.9)
        self.assertEqual((result["moved_share"], result["valid"]), (1.0, True))
        self.assertEqual(result["moved_share_without_wraparound_not_gated"], 0.5)
        self.assertFalse(v2_pitch.k4(plan, dict(a=0, b=0), dict(a=0, b=0), 10, 0.9)["valid"])

    def test_k4_measures_a_real_detuning(self):
        samples = tone([57, 61, 64], 1.5)
        for cents in (-20, 20):
            task = dict(id="x", source=wav(samples), spans=[(0.1, 1.4)], cents=cents)
            _, after, _ = v2_pitch.detuned_estimate(task)
            before = spans.tuning_cents(samples, RATE, 0.1, 1.4)
            self.assertTrue(spans.cents_moved(before, after, cents))

    def test_too_few_control_clips_stop_the_run(self):
        cfg = read_json(CONFIG)
        clips = [dict(file=str(i), low=40, high=80) for i in range(200)]
        k1_plan, k4_plan = v2_pitch.control_plans(cfg, clips)
        self.assertEqual((len(k1_plan), len(k4_plan)), (200, 200))
        self.assertEqual(set(k4_plan.values()), {-30, -20, -10, 10, 20, 30})
        clips[0]["high"] = 111
        with self.assertRaisesRegex(ValueError, "K1"):
            v2_pitch.control_plans(cfg, clips)

    def test_reused_filters_change_no_bit(self):
        from librosa.core import constantq

        original = constantq.__dict__["__vqt_filter_fft"]
        for rate in (22050, 44100):
            samples = tone([48, 64, 67], 1.5, rate=rate)
            parts = spans.halves(0.1, 1.3)
            plain = pitch.span_vectors(samples, rate, parts, True)
            with reused_filters():
                for _ in range(2):  # the second pass reads the memo
                    memo = pitch.span_vectors(samples, rate, parts, True)
                    for (a, n), (b, m) in zip(plain, memo, strict=True):
                        self.assertEqual((a.tobytes(), n), (b.tobytes(), m))
        self.assertIs(constantq.__dict__["__vqt_filter_fft"], original)


class Decision(unittest.TestCase):
    SECD = dict.fromkeys((f"A{i}" for i in range(9)), "pass")
    ISOLATED = dict(SECD, A4="not_applicable")

    def test_not_applicable_only_for_isolated_a4(self):
        name = "isolated-guitar-chords"
        self.assertTrue(v2_decide.decide(name, self.ISOLATED).startswith("ADMIT-WITH-MASK"))
        with self.assertRaises(ValueError):
            v2_decide.decide(name, self.SECD)  # A4 may never be recorded as a pass
        with self.assertRaises(ValueError):
            v2_decide.decide("secd", self.ISOLATED)
        for check in self.SECD:
            if check != "A4":
                with self.assertRaises(ValueError):
                    v2_decide.decide(name, dict(self.ISOLATED, **{check: "not_applicable"}))

    def test_pending_is_never_admitted(self):
        for change in (
            dict(A7="pending"),
            dict(A8="pending"),
            dict(A7="pending", A8="fail"),
            dict(A7="pending", A8="inconclusive"),
            dict(A6="not run", A7="not run", A8="not run"),
        ):
            decision = v2_decide.decide("secd", dict(self.SECD, **change))
            self.assertEqual(decision, "pending (not admitted)")

    def test_outcomes(self):
        def decision(**change):
            return v2_decide.decide("secd", dict(self.SECD, **change))

        self.assertTrue(decision(A4="mask").startswith("ADMIT-WITH-MASK"))
        for change in (dict(A8="fail"), dict(A7="fail"), dict(A2="fail", A7="not run")):
            self.assertEqual(decision(**change), "REJECT")
        self.assertTrue(decision(A8="inconclusive").startswith("INCONCLUSIVE"))
        with self.assertRaises(ValueError):
            decision(A1="maybe")

    def test_a8_outcome_table(self):
        def outcome(holds=True, k1=True, k2=True, k3=True, k4=True, complete=True):
            record = dict(
                gates_hold=holds,
                gates=dict(P3=dict(complete=complete)),
                controls=dict(K1=dict(valid=k1), K2=dict(valid=k2), K4=dict(valid=k4)),
            )
            return v2_decide.pitch_outcome(record, dict(valid=k3))

        self.assertEqual(outcome(), "pass")
        self.assertEqual(outcome(k3=False), "pass")
        self.assertEqual(outcome(holds=False), "fail")
        for change in (
            dict(k1=False),
            dict(k2=False),
            dict(k4=False),
            dict(complete=False),
            dict(holds=False, k3=False),
            dict(holds=False, k4=False),
            dict(holds=False, k1=False),
        ):
            self.assertEqual(outcome(**change), "inconclusive", change)


class Unpack(unittest.TestCase):
    def test_skipped_members_are_still_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, extra in (("ok.zip", "__MACOSX/._x.wav"), ("bad.zip", "__MACOSX/../../x")):
                with zipfile.ZipFile(folder / name, "w") as archive:
                    archive.writestr("a/x.wav", b"1")
                    archive.writestr(extra, b"2")
            safe_unpack(folder / "ok.zip", folder / "ok", secd.is_junk)
            files = [p.name for p in (folder / "ok").rglob("*") if p.is_file()]
            self.assertEqual(files, ["x.wav"])
            with self.assertRaises(ValueError):
                safe_unpack(folder / "bad.zip", folder / "bad", secd.is_junk)

    def test_licence_restriction_patterns(self):
        patterns = read_json(CONFIG)["licence_restrictions"]

        def restricted(text):
            return any(re.search(p, text, re.I) for p in patterns)

        self.assertFalse(restricted("Users must give credit when using it in model training."))
        for text in ("for non-commercial use", "CC BY-NC 4.0", "may not be used for AI training"):
            self.assertTrue(restricted(text), text)


def in_process(function, tasks, workers, label):
    return [function(task) for task in tasks]


class Stages(unittest.TestCase):
    """Both datasets end to end on tiny synthetic downloads, without a tag or a process pool."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load(CONFIG)
        self.cfg["v11"] = copy.deepcopy(self.cfg["v11"])
        self.cfg["v11"]["thresholds"]["A3_min_encodable_hours"] = 0.0
        self.cfg["thresholds"]["A5_min_hours_after_masks"] = 0.0
        self.cfg["controls"].update(K1_files=4, K4_files=4)
        self.cfg["a7"]["clips_per_dataset"] = 3
        layout = {
            k: (self.root / v).as_posix()
            for k, v in self.cfg["layout"].items()
            if k != "kaggle_results"
        }
        self.cfg["layout"] = dict(self.cfg["layout"], **layout)
        self.write_secd()
        self.write_isolated()
        for target, name, value in (
            (v2_audit, "begin", lambda cfg: {}),
            (v2_pitch, "begin", lambda cfg: {}),
            (v2_audit, "pool_map", in_process),
            (v2_pitch.base, "execute", in_process),
            (v2_audit, "reference_table", lambda: ({}, {}, {})),
            (v2_decide, "require_tagged_sources", lambda cfg: "c0"),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def receipt(self, dataset):
        base = Path(self.cfg["layout"]["data_root"])
        version = self.cfg["datasets"][dataset]["source_version"]
        files = [
            dict(
                path=p.relative_to(base).as_posix(),
                url=f"https://host/{version}/{p.name}",
                sha256=v2_audit.sha256_file(p),
            )
            for p in sorted((base / dataset / "download").rglob("*"))
            if p.is_file()
        ]
        write_json(base / dataset / "download-receipt.json", dict(files=files))

    def write_secd(self):
        folder = Path(self.cfg["layout"]["download"].format(dataset="secd"))
        folder.mkdir(parents=True)
        (folder / "README.md").write_text(
            "# SECD\n## License\nCreative Commons Attribution 4.0 (CC BY 4.0)\n", "utf-8"
        )
        listing = "\n".join(f"{c} = {n}" for c, n in CODES.items())
        guide = f"### Pitch Codes\n```\n{listing}\n```\n"
        (folder / "SECD_Filename_Encoding_Guide.md").write_text(guide, "utf-8")
        triads = [secd_row(r, "maj", [48 + s, 64 + s, 67 + s]) for r, s in (("C", 0), ("D", 2))]
        triads += [secd_row(r, "min", [48 + s, 63 + s, 67 + s]) for r, s in (("C", 0), ("E", 4))]
        triads += [secd_row("C", "aug", [52, 60, 68])]  # L2
        sevenths = [secd_row("G", "7", [43, 59, 62, 65]), secd_row("C", "maj7", [48, 64, 67, 71])]
        for name, rows in (("triads_strict", triads), ("7th_chords_strict", sevenths)):
            with zipfile.ZipFile(folder / f"{name}.zip", "w") as archive:
                for row in rows:
                    notes = [secd.midi(v) for k, v in row.items() if k in PITCH_COLUMNS]
                    member = f"{name}/wav/{name}_x/{row['chord_filename']}"
                    archive.writestr(member, wav(tone(notes, 1.5)))
                    archive.writestr(f"__MACOSX/{name}/._{row['chord_filename']}", b"junk")
            table = io.StringIO()
            writer = csv.DictWriter(table, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            with zipfile.ZipFile(folder / f"{name}_metadata.zip", "w") as archive:
                archive.writestr(f"{name}_x.csv", table.getvalue())
        counts = {"maj": 2, "min": 2, "aug": 1, "7": 1, "maj7": 1}
        self.cfg["datasets"]["secd"]["expected_counts"] = counts
        self.receipt("secd")

    def write_isolated(self):
        folder = Path(self.cfg["layout"]["download"].format(dataset="isolated-guitar-chords"))
        # High enough that the tuning estimate is steady at 44.1 kHz (2048-point frames).
        chords = dict(C=[60, 64, 67, 72], Cm=[60, 63, 67, 72], A=[57, 64, 69, 73])
        for split, numbers in (("Train", (1, 5)), ("Test", (1, 4))):
            for name, notes in chords.items():
                for number in numbers:
                    path = folder / f"data/{split}/{name}/{name}_fender_series_{number}.wav"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(wav(tone(notes, 1.5 + number / 10, 44100), 44100))
            noise = folder / f"data/{split}/Noise/crowd.wav"
            noise.parent.mkdir()
            samples = np.random.default_rng(len(split)).normal(0, 0.1, 44100).astype(np.float32)
            noise.write_bytes(wav(samples, 44100))
        garage = folder / "data/Train/A/A_garage_band_1.wav"
        garage.write_bytes(wav(tone(chords["A"], 1.0, 44100), 44100))
        (folder / "README.md").write_text("---\nlicense: cc-by-4.0\n---\n", "utf-8")
        self.cfg["datasets"]["isolated-guitar-chords"]["expected_counts"] = dict(
            chord_clips=12, garage_band=1, noise=2
        )
        self.receipt("isolated-guitar-chords")

    def audits(self):
        for dataset in v2_audit.DATASETS:
            summary = v2_audit.audit(self.cfg, dataset)
            self.assertIsNone(summary["stopped_at"], summary)
        self.assertEqual(v2_audit.leakage(self.cfg), dict.fromkeys(v2_audit.DATASETS, "pass"))

    def results_zip(self, packaged, failing=(), commit="c0"):
        """A returned Kaggle ZIP as probe.export writes it."""
        with zipfile.ZipFile(packaged["path"]) as archive:
            text = archive.read(f"{v2_decide.INPUT_NAME}/manifest.json")
        manifest, path = json.loads(text), self.root / "results.zip"
        with zipfile.ZipFile(path, "w") as archive:
            root = v2_decide.RESULTS_ROOT
            archive.writestr(f"{root}/manifest.json", text)
            archive.writestr(f"{root}/run.json", json.dumps(dict(commit=commit)))
            for recipe, tools in (("full", {}), ("rollon1", dict(spectral_rollon_percent=1))):
                for dataset in manifest["datasets"]:
                    rows = [
                        dict(
                            f,
                            extraction_ok=(recipe, f["member"]) not in failing,
                            finite=True,
                            non_negative=True,
                            frame_difference=0,
                        )
                        for f in manifest["files"]
                        if f["dataset"] == dataset
                    ]
                    record = dict(smoke=False, probes=rows, environment=dict(tools=tools))
                    name = f"{root}/{recipe}/out/nnls_probe-{dataset}.json"
                    archive.writestr(name, json.dumps(record))
        return path

    def test_audit_receipts(self):
        self.audits()
        report = Path(self.cfg["layout"]["reports_root"])
        guitar = read_json(report / "isolated-guitar-chords/audit.json")
        self.assertEqual(guitar["status"]["A4"], "not_applicable")
        rules = {r["clip"]: r for r in v2_audit.read_table(report / "secd/clips.csv")}
        self.assertEqual([r["rule"] for r in rules.values()].count("L2"), 1)
        self.assertEqual(len(rules), 7)
        # A3 counts whole clips; A5 only what the span rules leave of the same clips.
        for dataset in v2_audit.DATASETS:
            hours = read_json(report / dataset / "labels.json")
            timing = read_json(report / dataset / "timing.json")
            self.assertLess(timing["remaining_hours"], hours["encodable_hours"])
        self.assertAlmostEqual(
            read_json(report / "secd/labels.json")["encodable_hours"], 6 * 1.5 / 3600, places=6
        )
        guitar_rows = v2_audit.read_table(report / "isolated-guitar-chords/clips.csv")
        by_rule = [r["rule"] for r in guitar_rows]
        self.assertEqual((by_rule.count("L4"), by_rule.count("L5")), (1, 2))
        spans_s = {r["clip"]: float(r["start_s"]) for r in guitar_rows if r["rule"] == ""}
        self.assertLess(spans_s["Train/C/C_fender_series_1.wav"], 0.3)
        self.assertLess(spans_s["Train/C/C_fender_series_5.wav"], 0.3)
        self.assertLess(spans_s["Test/C/C_fender_series_4.wav"], 0.3)
        with self.assertRaises(FileExistsError):
            v2_audit.audit(self.cfg, "secd")
        with self.assertRaises(FileExistsError):
            v2_audit.leakage(self.cfg)

    def test_a3_and_a5_floors_are_separate(self):
        self.cfg["thresholds"]["A5_min_hours_after_masks"] = 0.5
        summary = v2_audit.audit(self.cfg, "secd")
        self.assertEqual((summary["status"]["A3"], summary["stopped_at"]), ("pass", "A5"))
        self.cfg["v11"]["thresholds"]["A3_min_encodable_hours"] = 1.0
        summary = v2_audit.audit(self.cfg, "isolated-guitar-chords")
        self.assertEqual(summary["stopped_at"], "A3")
        v2_audit.leakage(self.cfg)
        decisions = v2_decide.decide_stage(self.cfg)
        self.assertEqual(set(decisions.values()), {"REJECT"})
        with self.assertRaisesRegex(ValueError, "nothing to probe"):
            v2_decide.package(self.cfg)
        with self.assertRaisesRegex(ValueError, "not passed A0-A6"):
            v2_pitch.pitch_stage(self.cfg, "secd")

    def test_changed_download_fails_a0(self):
        folder = Path(self.cfg["layout"]["download"].format(dataset="isolated-guitar-chords"))
        (folder / "data/Test/Noise/crowd.wav").write_bytes(b"changed")
        summary = v2_audit.audit(self.cfg, "isolated-guitar-chords")
        self.assertEqual(summary["stopped_at"], "A0")

    def test_pitch_package_import_and_decision(self):
        self.audits()
        report = Path(self.cfg["layout"]["reports_root"])
        for dataset in v2_audit.DATASETS:
            v2_pitch.pitch_stage(self.cfg, dataset)
            with self.assertRaises(FileExistsError):
                v2_pitch.pitch_stage(self.cfg, dataset)
            record = read_json(report / dataset / "pitch_check.json")
            # Pure synthetic chords: every clip wins, the shifts and the detunings are seen.
            self.assertEqual(record["gates"]["P1"]["win_share"], 1.0)
            self.assertTrue(record["gates"]["P4"]["holds"])
            self.assertTrue(record["controls"]["K1"]["valid"])
            self.assertTrue(record["controls"]["K4"]["valid"])
            self.assertFalse(record["gates"]["P3"]["complete"])
            split = record["report_only"].get("halves_by_card_slow_strum")
            self.assertEqual(split is not None, dataset == "isolated-guitar-chords")
        write_json(report / "k3.json", dict(K3=dict(valid=True)))
        pending = v2_decide.decide_stage(self.cfg)
        self.assertEqual(set(pending.values()), {"pending (not admitted)"})

        packaged = v2_decide.package(self.cfg)
        with self.assertRaises(FileExistsError):
            v2_decide.package(self.cfg)
        with self.assertRaisesRegex(ValueError, "commit"):
            v2_decide.import_results(self.cfg, self.results_zip(packaged, commit="other"))
        good = self.results_zip(packaged, failing=[("rollon1", "secd/01.wav")])
        decisions = v2_decide.import_results(self.cfg, good)
        # The tiny sets miss P3 groups, so they are inconclusive; rollon 1 is report only.
        self.assertTrue(all(d.startswith("INCONCLUSIVE") for d in decisions.values()), decisions)
        self.assertEqual(v2_decide.import_results(self.cfg, good), decisions)
        with self.assertRaises(FileExistsError):
            v2_decide.import_results(
                self.cfg, self.results_zip(packaged, failing=[("full", "secd/01.wav")])
            )

    def test_a_failed_probe_rejects_and_a_final_decision_is_kept(self):
        self.audits()
        packaged = v2_decide.package(self.cfg)
        path = self.results_zip(packaged, failing=[("full", "secd/02.wav")])
        report = Path(self.cfg["layout"]["reports_root"])
        for dataset in v2_audit.DATASETS:
            v2_pitch.pitch_stage(self.cfg, dataset)
        write_json(report / "k3.json", dict(K3=dict(valid=True)))
        self.assertEqual(v2_decide.import_results(self.cfg, path)["secd"], "REJECT")
        write_json(report / "secd/nnls_probe.json", dict(status="pass"))
        with self.assertRaisesRegex(FileExistsError, "final decision"):
            v2_decide.write_checks(self.cfg, "secd")


PITCH_COLUMNS = tuple(name + "_pitch" for name in secd.INSTRUMENTS)


class Leakage(unittest.TestCase):
    def test_only_reference_matches_fail(self):
        rows = [dict(file="a", sha256="1", decoded_sha256="x")]
        rows.append(dict(file="b", sha256="2", decoded_sha256="x"))
        other = [dict(file="c", sha256="2", decoded_sha256="z")]
        clean = v2_audit.leakage_record(rows, other, ({}, {}, {}))
        self.assertEqual(clean["status"], "pass")
        self.assertEqual(clean["matches_with_the_other_v2_dataset"], ["b"])
        self.assertEqual(clean["within_duplicate_groups_decoded"], 1)
        for references in (({"1": "guitarset:x"}, {}, {}), ({}, {"x": "swd:x"}, {})):
            self.assertEqual(v2_audit.leakage_record(rows, other, references)["status"], "fail")

    def test_components_join_through_shared_sources(self):
        groups = v2_audit.components(dict(a=["1", "2"], b=["2", "3"], c=["4"], d=["3", "5"]))
        self.assertEqual(groups["a"], groups["b"])
        self.assertEqual(groups["a"], groups["d"])
        self.assertNotEqual(groups["a"], groups["c"])

    def test_guitarset_player_04_is_refused_for_pitch(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            v2_audit.read_source(["x.zip", "04_BN1_comp_mic.wav"])


if __name__ == "__main__":
    unittest.main()
