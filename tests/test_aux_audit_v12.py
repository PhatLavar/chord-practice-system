"""Known-answer tests for the AUX-AUDIT-v1.2 pitch check (synthetic tones only).

The v1.2.1 range rules have their own tests in test_aux_audit_v121.py.
"""

import contextlib
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from acr.data.auxaudit import pitch
from acr.data.auxaudit.labels import TONES, chord_set
from acr.experiments.auxaudit import pitch_check as pc
from acr.experiments.auxaudit import run as driver
from acr.experiments.auxaudit.common import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v1.2.json"
CURRENT = ROOT / "configs/auxaudit/aux-audit-v1.2.1.json"
RATE = 16000


def tones(pitches, seconds=2.0, cents=0.0):
    """Equal sine tones at MIDI pitches."""
    time = np.arange(int(seconds * RATE)) / RATE
    waves = [np.sin(2 * np.pi * 440 * 2 ** ((p - 69 + cents / 100) / 12) * time) for p in pitches]
    return (0.8 * np.mean(waves, axis=0)).astype(np.float32)


def vector_of(classes):
    result = np.zeros(12)
    result[sorted(classes)] = 1 / len(classes)
    return result


def unit(key, label, audio="a", kind="chord-clip", vector=None, **extra):
    file = key.split("#")[0]
    result = pc.segment(key, file, kind, label, label, 0.0, 2.0, **extra)
    result.update(audio=audio, duplicate_of=None, kept=1, mode=extra.get("mode", "maj-chord"))
    result["vector"] = vector_of(result["set"]) if vector is None else vector
    return result


class FeatureTests(unittest.TestCase):
    def test_every_covered_semitone_lands_on_its_pitch_class(self):
        for note in (21, 22, 33, 60, 69, 107, 115, 116):
            vector, kept = pitch.span_vectors(tones([note]), RATE, [(0, 2)], False)[0]
            self.assertGreater(kept, 0)
            self.assertAlmostEqual(vector.sum(), 1.0)
            self.assertEqual(int(vector.argmax()), note % 12, note)

    def test_tuning_is_fixed_at_a440(self):
        # 30 cents flat still falls in the right bin; nothing re-estimates the tuning.
        with mock.patch("librosa.feature.chroma_cqt", wraps=pitch.librosa.feature.chroma_cqt) as f:
            vector, _ = pitch.span_vectors(tones([60], cents=-30), RATE, [(0, 2)], False)[0]
        self.assertEqual(int(vector.argmax()), 0)
        self.assertEqual(f.call_args.kwargs["tuning"], 0.0)
        self.assertEqual(f.call_args.kwargs["fmin"], 27.5)
        self.assertEqual(f.call_args.kwargs["n_octaves"], 8)
        self.assertIsNone(f.call_args.kwargs["norm"])

    def test_crop_is_trimmed_and_snapped_inward(self):
        lo, hi = pitch.crop_frames(1.0, 2.0, RATE, 10 * RATE)
        self.assertGreaterEqual(lo * 512 / RATE, 1.05)
        self.assertLess((lo - 1) * 512 / RATE, 1.05)
        self.assertLessEqual(hi * 512 / RATE, 1.95)
        self.assertGreater((hi + 1) * 512 / RATE, 1.95)
        self.assertEqual(pitch.crop_frames(0.0, 9.0, RATE, 5 * 512)[1], 5)

    def test_neighbouring_chord_does_not_leak(self):
        c, fsharp = tones([60, 64, 67]), tones([66, 70, 73])
        alone = pitch.span_vectors(np.concatenate([c, c]), RATE, [(0, 2)], False)[0][0]
        beside = pitch.span_vectors(np.concatenate([c, fsharp]), RATE, [(0, 2)], False)[0][0]
        np.testing.assert_allclose(alone, beside, atol=1e-6)

    def test_silence_and_short_spans_have_no_vector(self):
        samples = np.concatenate([tones([60]), np.zeros(2 * RATE, dtype=np.float32)])
        result = pitch.span_vectors(samples, RATE, [(0, 2), (2.2, 4), (1, 1.1)], False)
        self.assertIsNotNone(result[0][0])
        self.assertEqual(result[1:], [(None, 0), (None, 0)])

    def test_chord_clips_drop_frames_before_the_first_onset(self):
        with mock.patch.object(pitch, "onsets", return_value=np.array([1.0, 1.5])):
            keep = pitch.keep_mask(tones([60]), RATE, True)
            everything = pitch.keep_mask(tones([60]), RATE, False)
        first = int(np.flatnonzero(keep)[0])
        self.assertGreaterEqual(first * 512 / RATE, 1.0)
        self.assertLess((first - 1) * 512 / RATE, 1.0)
        self.assertTrue(everything[0])


class ScoreTests(unittest.TestCase):
    def test_real_tones_win_for_the_right_label_only(self):
        vector, _ = pitch.span_vectors(tones([60, 64, 67]), RATE, [(0, 2)], False)[0]
        self.assertTrue(pitch.judge(vector, chord_set("C:maj"))["win"])
        wrong = pitch.judge(vector, chord_set("D:maj"))
        self.assertFalse(wrong["win"])
        self.assertEqual(wrong["best_shift"], 10)
        self.assertEqual(wrong["reason"], "another shift scores higher")

    def test_symmetric_chords_ignore_equal_sets(self):
        for label, distinct in (("C:aug", 4), ("C:dim7", 3), ("C:maj", 12)):
            label_set = chord_set(label)
            self.assertEqual(len({pitch.moved(label_set, k) for k in range(12)}), distinct)
            self.assertTrue(pitch.judge(vector_of(label_set), label_set)["win"], label)
            self.assertFalse(pitch.judge(np.full(12, 1 / 12), label_set)["win"])

    def test_tie_and_missing_vector_are_losses(self):
        tie = pitch.judge(np.full(12, 1 / 12), chord_set("C:maj"))
        self.assertEqual((tie["win"], tie["reason"]), (False, "tie with another shift"))
        near = vector_of({0, 4, 7})
        half = (near + np.roll(near, 2)) / 2
        half[0] += 5e-10
        self.assertFalse(pitch.judge(half, chord_set("C:maj"))["win"])
        half[0] += 1e-6
        self.assertTrue(pitch.judge(half, chord_set("C:maj"))["win"])
        silent = pitch.judge(None, chord_set("C:maj"))
        self.assertEqual((silent["win"], silent["reason"]), (False, "no kept frame"))

    def test_shared_sets_share_a_stratum(self):
        self.assertEqual(chord_set("C:maj6"), chord_set("A:min7"))
        self.assertEqual(chord_set("C:min6"), chord_set("A:hdim7"))
        self.assertEqual(chord_set("C:sus2"), chord_set("G:sus4"))
        ambiguous = set()
        sets = {(q, r): chord_set(f"{r}:{q}") for q, r in product(TONES, "CDEFGAB")}
        for (q, r), value in sets.items():
            same = [
                (other, k)
                for other in TONES
                for k in range(12)
                if frozenset((k + t) % 12 for t in TONES[other]) == value
            ]
            if len(same) > 1:
                ambiguous.add(q)
        self.assertEqual(ambiguous, set(pc.SHARED_SETS))

    def test_flag_and_best_shift(self):
        labels = [chord_set("C:maj"), chord_set("F:maj")]
        good = [vector_of(s) for s in labels]
        self.assertFalse(pitch.flagged(good, labels))
        self.assertEqual(pitch.best_shift(good, labels), 0)
        up = [np.roll(v, 3) for v in good]
        self.assertTrue(pitch.flagged(up, labels))
        self.assertEqual(pitch.best_shift(up, labels), 3)
        # An exact tie is not "larger", and a silent file has no best shift.
        self.assertFalse(pitch.flagged([np.full(12, 1 / 12)] * 2, labels))
        self.assertFalse(pitch.flagged([None, None], labels))
        self.assertIsNone(pitch.best_shift([None, None], labels))
        # All-symmetric file: a shift by 3 names the same dim7 set, so it cannot flag.
        dim = [chord_set("C:dim7")]
        self.assertFalse(pitch.flagged([vector_of(dim[0])], dim))

    def test_shift_composition_modulo_symmetry(self):
        major, dim, aug = [chord_set("C:maj")], [chord_set("C:dim7")], [chord_set("C:aug")]
        self.assertTrue(pitch.moved_by(7, 2, -5, major))
        self.assertTrue(pitch.moved_by(7, 1, 6, major))
        self.assertFalse(pitch.moved_by(0, 3, 6, major))
        self.assertTrue(pitch.moved_by(0, 0, 6, dim))
        self.assertTrue(pitch.moved_by(0, 1, 5, aug))
        self.assertFalse(pitch.moved_by(0, 1, 5, dim + major))
        self.assertFalse(pitch.moved_by(None, 1, 1, major))


class ControlTests(unittest.TestCase):
    def test_k1_resampled_audio_moves_the_best_shift_and_the_label_times(self):
        chords = [chord_set("C:maj"), chord_set("F:min")]
        clip = np.concatenate([tones([60, 64, 67]), tones([65, 68, 72])])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.wav"
            sf.write(path, np.stack([clip, clip], axis=1), RATE)
            for k in (-5, 6):
                task = dict(
                    id="x",
                    source=str(path),
                    spans=[(0.0, 2.0), (2.0, 4.0)],
                    onset_mask=False,
                    shift=k,
                )
                with mock.patch.object(pitch, "span_vectors", wraps=pitch.span_vectors) as measured:
                    _, rows, _ = pc.measure(task)
                ratio = 2 ** (k / 12)
                self.assertAlmostEqual(measured.call_args.args[2][1][0], 2 / ratio)
                self.assertAlmostEqual(len(measured.call_args.args[0]), 4 * RATE / ratio, delta=2)
                after = pitch.best_shift([v for v, _ in rows], chords)
                self.assertEqual(after, k % 12)
            identity, shapes, seconds = pc.timed_only(task)
            self.assertEqual((identity, shapes), ("x", [(12,), (12,)]))
            self.assertIsInstance(seconds, float)

    def test_k1_plan_and_validity(self):
        pool = {f"f{i}": [unit(f"f{i}#0", "C:maj")] for i in range(30)}
        plan = pc.shift_plan(pool, 10, 20261223)
        self.assertEqual(plan, pc.shift_plan(pool, 10, 20261223))
        self.assertEqual(len(plan), 10)
        self.assertEqual(len(pc.shift_plan(pool, 0, 20261223)), 30)
        self.assertTrue(all(k in pc.K1_SHIFTS and k for k in plan.values()))
        shifted = {f: [np.roll(vector_of({0, 4, 7}), k)] for f, k in plan.items()}
        self.assertTrue(pc.k1(plan, pool, None, shifted, 0.9)["valid"])
        broken = dict(shifted)
        for name in list(plan)[:2]:
            broken[name] = [vector_of({0, 4, 7})]
        self.assertFalse(pc.k1(plan, pool, None, broken, 0.9)["valid"])

    def test_k2_always_pairs_a_different_set_from_another_file_of_the_type(self):
        labels = ["C:maj6", "A:min7", "C:dim7", "D#:dim7", "G:maj", "C:maj"]
        segments = [unit(f"c{i}", label) for i, label in enumerate(labels * 5)]
        segments += [
            unit(f"p{i}#{k}", label, kind="progression")
            for i in range(4)
            for k, label in enumerate(("D:min7", "G:7"))
        ]
        wrong = pc.wrong_pairs(segments, 20261223)
        sets = {"chord-clip": set(), "progression": set()}
        for s in segments:
            sets[s["type"]].add(s["set"])
        for before, after in zip(segments, wrong):
            self.assertNotEqual(before["set"], after["set"])
            self.assertIn(after["set"], sets[before["type"]])
            self.assertIs(after["vector"], before["vector"])
        self.assertTrue(pc.k2(segments, 20261223, 0.8)["valid"])
        with self.assertRaises(ValueError):
            pc.wrong_pairs([unit("a", "C:maj"), unit("b", "C:maj")], 1)
        # A differing set exists only inside the same file: refused, never paired.
        with self.assertRaises(ValueError):
            pc.wrong_pairs([unit("a#0", "C:maj"), unit("a#1", "D:maj")], 1)


class GateTests(unittest.TestCase):
    def test_p1_boundary(self):
        rows = [dict(win=True)] * 8 + [dict(win=False)] * 2
        self.assertTrue(pc.p1(rows, 0.8)["holds"])
        self.assertFalse(pc.p1(rows + [dict(win=False)], 0.8)["holds"])
        self.assertFalse(pc.p1([], 0.8)["holds"])

    def test_p2_one_bad_song_of_twenty_fails_and_two_percent_holds(self):
        bad = np.roll(vector_of({0, 4, 7}), 1)
        pool = {f"f{i}": [unit(f"f{i}#0", "C:maj")] for i in range(20)}
        self.assertTrue(pc.p2(pool, 0.02)["holds"])
        pool["f3"] = [unit("f3#0", "C:maj", vector=bad)]
        result = pc.p2(pool, 0.02)
        self.assertEqual((result["holds"], result["flagged_files"]), (False, ["f3"]))
        pool.update({f"g{i}": [unit(f"g{i}#0", "C:maj")] for i in range(30)})
        self.assertTrue(pc.p2(pool, 0.02)["holds"])

    def test_p2_pool_needs_two_scored_chords(self):
        segments = [unit("a#0", "C:maj"), unit("a#1", "G:maj"), unit("b#0", "C:maj")]
        self.assertEqual(list(pc.p2_pool(segments, 2)), ["a"])

    def test_p3_catches_one_transposed_group(self):
        names = ["C", "D", "E"]
        good = [
            unit(f"{r}{i}", f"{r}:maj", audio=f"{r}{i}", root=r, inversion=i, mode="maj-chord")
            for r in names
            for i in range(2)
        ]
        groups = list(pc.p3_groups(good))
        self.assertTrue(pc.p3(good, groups)["holds"])
        for s in good:
            if s["inversion"] == 1:
                s["vector"] = np.roll(s["vector"], 2)
        result = pc.p3(good, groups)
        self.assertFalse(result["holds"])
        self.assertIn("mode maj-chord inversion 1", result["flagged_groups"])
        self.assertNotIn("mode maj-chord inversion 0", result["flagged_groups"])
        self.assertFalse(pc.p3([], [])["holds"])

    def test_duplicates_count_once_and_conflicts_are_listed(self):
        segments = [
            unit("a", "C:aug"),
            unit("b", "E:aug"),  # same audio, same set
            unit("c", "C:maj"),  # same audio, different set
            unit("d", "C:aug"),  # other audio
        ]
        conflicts = pc.deduplicate(segments, dict(a="1", b="1", c="1", d="2"))
        self.assertEqual([s["duplicate_of"] for s in segments], [None, "a", None, None])
        self.assertEqual(conflicts, [["a = C:aug", "b = E:aug", "c = C:maj"]])
        self.assertEqual(len(pc.scored_rows(segments)), 3)
        # Duplicates share one audio task.
        tasks = pc.base_tasks("x", segments, dict(a="A", b="B", c="C", d="D"))
        self.assertEqual(sorted(t["source"] for t in tasks), ["A", "D"])


class OutcomeTests(unittest.TestCase):
    def test_every_row_of_the_outcome_table(self):
        for holds, k1, k2, k3 in product((True, False), repeat=4):
            if holds and k1 and k2:
                expected = "pass"
            elif not holds and k1 and k3:
                expected = "fail"
            else:
                expected = "inconclusive"
            self.assertEqual(pc.a8_outcome(holds, k1, k2, k3), expected)

    def test_decide_never_admits_without_a_pass(self):
        done = {c: "pass" for c in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7")}
        for masks in ([], ["mask"]):
            self.assertEqual(pc.decide(dict(done, A8="fail"), masks), "REJECT")
            text = pc.decide(dict(done, A8="inconclusive"), masks)
            self.assertTrue(text.startswith("INCONCLUSIVE"))
            self.assertNotIn("ADMIT", text)
            for unknown in ("pending", "not run", None, ""):
                with self.assertRaises(ValueError):
                    pc.decide(dict(done, A8=unknown), masks)
        self.assertTrue(pc.decide(dict(done, A8="pass"), []).startswith("ADMIT ("))
        masked = dict(done, A4="mask", A8="pass")
        self.assertTrue(pc.decide(masked, ["mask"]).startswith("ADMIT-WITH-MASK"))
        with self.assertRaises(ValueError):
            pc.decide(dict(done, A7="pending", A8="pass"), [])


class GuardTests(unittest.TestCase):
    def test_config_pins_and_declared_measurement(self):
        cfg = load(CONFIG)
        self.assertEqual(cfg["v11"]["protocol"], "aux-audit-v1.1")
        hashes = [note["sha256"][:8] for note in cfg["locked"]["protocol_notes"]]
        self.assertEqual(hashes, ["6383ee3a", "8c71538e", "b2ce59ee"])
        declared = cfg["measurement"]
        self.assertEqual(
            [declared[k] for k in ("edge_seconds", "hop", "silence_db", "fmin_hz", "n_octaves")],
            [pitch.EDGE_SECONDS, pitch.HOP, pitch.SILENCE_DB, pitch.FMIN, pitch.OCTAVES],
        )
        self.assertEqual(declared["bins_per_octave"], pitch.BINS_PER_OCTAVE)
        self.assertEqual(declared["midi_range"], list(pitch.MIDI_RANGE))
        self.assertEqual((declared["tie"], declared["tuning"]), (pitch.TIE, 0.0))
        self.assertEqual(cfg["controls"]["K1_shifts"], pc.K1_SHIFTS)
        for dataset in cfg["datasets_audited"]:
            checks, masks = pc.carried_checks(cfg, dataset)
            self.assertEqual(list(checks), ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"])
            self.assertEqual(bool(masks), dataset == "aam")

    def test_changed_base_config_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            value = json.loads(CONFIG.read_text(encoding="utf-8"))
            value["base_configs"]["v1"]["sha256_lf"] = "0" * 64
            path = Path(folder) / "c.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(path)

    def test_protected_player_is_never_read(self):
        def row(name, part="train"):
            return dict(id=name, partition=part, mode="comp")

        rows = [row("00_x_comp"), row("04_x_comp", "test"), row("05_x_comp", "validation")]
        players = ["00", "01", "02", "03"]
        self.assertEqual(pc.guitarset_ids(rows, players), ["00_x_comp"])
        with self.assertRaises(ValueError):
            pc.guitarset_ids([row("04_x_comp")], players)
        with self.assertRaises(ValueError):
            pc.guitarset_ids([row("04_x_comp")], ["04"])
        with mock.patch("zipfile.ZipFile", side_effect=AssertionError("opened")):
            with self.assertRaises(ValueError):
                pc.read_audio(["audio.zip", "04_BN1-129-Eb_comp_mic.wav"])

    def test_tag_and_clean_tree_are_required(self):
        self.assertEqual(pc.require_tagged_checkout("t", "a", "a", ""), "a")
        for tagged, changes in (("b", ""), ("", ""), ("a", " M src/x.py")):
            with self.assertRaises(ValueError):
                pc.require_tagged_checkout("t", "a", tagged, changes)

    def test_stage_and_config_must_match(self):
        v1 = str(ROOT / "configs/auxaudit/aux-audit-v1.json")
        cases = [(v1, "pitch"), (str(CURRENT), "audit"), (str(CURRENT), "merge")]
        # v1.2 stopped before its gate, so none of its stages may run.
        cases += [(str(CONFIG), stage) for stage in ("pitch", "pitch-smoke", "pitch-count")]
        for config, stage in cases:
            with mock.patch("sys.argv", ["run", "--config", config, "--stage", stage]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    driver.main()


class EndToEndTests(unittest.TestCase):
    """Synthetic corpora through tasks, scoring, outcome and writing (no pool, no real data)."""

    def corpora(self, folder):
        rng = np.random.default_rng(0)
        roots = ["C", "D", "E", "F", "G", "A"]
        result = {}
        for name, kind in (("aam", "song"), ("jazznet", "chord-clip"), ("guitarset", "recording")):
            segments, files = [], {}
            for root in roots:
                pcs = chord_set(f"{root}:maj")
                clip = tones([48 + p for p in sorted(pcs)], 1.0)
                clip = clip + 1e-4 * rng.standard_normal(len(clip)).astype(np.float32)
                path = Path(folder) / f"{name}-{root}.wav"
                sf.write(path, clip, RATE)
                files[root] = str(path)
                extra = dict(root=root, octave=3, inversion=0)
                s = pc.segment(root, root, kind, "maj", f"{root}:maj", 0.0, 1.0, **extra)
                segments.append(dict(s, mode="maj-chord"))
            hashes = {f: hashlib.sha256(Path(p).read_bytes()).hexdigest() for f, p in files.items()}
            conflicts = pc.deduplicate(segments, hashes)
            result[name] = dict(
                segments=segments,
                files=files,
                conflicts=conflicts,
                pool=pc.p2_pool(segments, 1),
            )
        return result

    def test_good_audio_passes_and_results_are_not_overwritten(self):
        cfg = load(CURRENT)
        with tempfile.TemporaryDirectory() as folder:
            cfg["layout"] = dict(reports_root=str(Path(folder) / "reports"))
            corpora = self.corpora(folder)
            jazznet = corpora["jazznet"]
            excluded = dict(jazznet["segments"][0], key="high", high=118, clip_high=118)
            excluded.update(file="high", rules=["R1"], twin="")
            jazznet.update(excluded=[excluded], account=dict(remaining_hours=2.0))
            jazznet["p3_expected"] = list(pc.p3_groups(jazznet["segments"]))
            shifts = {
                name: dict(
                    corpus=corpora[name.split("-")[0]],
                    pool=corpora[name.split("-")[0]]["pool"],
                    plan=pc.shift_plan(corpora[name.split("-")[0]]["pool"], 0, cfg["seed"]),
                )
                for name in ("aam", "jazznet", "jazznet-chord-clips")
            }
            tasks = pc.all_tasks(corpora, shifts)
            self.assertEqual(len(tasks), 6 * 6)
            results = [pc.measure(task) for task in tasks]
            outcomes, controls = pc.evaluate(cfg, corpora, shifts, results, tasks)
            self.assertEqual(
                {n: o["a8"] for n, o in outcomes.items()}, dict(aam="pass", jazznet="pass")
            )
            decisions = pc.write_results(cfg, corpora, outcomes, controls, dict(commit="x"))
            self.assertTrue(decisions["aam"].startswith("ADMIT-WITH-MASK"))
            # v1.2.1 E3: a jazznet pass carries the note-range mask.
            self.assertTrue(decisions["jazznet"].startswith("ADMIT-WITH-MASK"))
            out = Path(folder) / "reports/jazznet"
            result = json.loads((out / "pitch_check.json").read_text(encoding="utf-8"))
            pessimistic = result["report_only"]["P1_if_every_excluded_segment_lost"]
            self.assertAlmostEqual(pessimistic["win_share"], 6 / 7)
            self.assertEqual(result["gates"]["P1"]["win_share"], 1.0)
            self.assertIn("high,high,C:maj", (out / "range_excluded.csv").read_text())
            self.assertNotIn("high,", (out / "segments.csv").read_text())
            checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
            self.assertIn("range_excluded.csv", checks["segments_excluded_from_later_training"])
            self.assertEqual(checks["status"]["A4"], "pass")
            self.assertTrue(all(p.exists() for p in pc.output_targets(cfg)))
            with self.assertRaises(FileExistsError):
                pc.write_results(cfg, corpora, outcomes, controls, dict(commit="x"))
            with self.assertRaises(FileExistsError):
                pc.run(cfg)


if __name__ == "__main__":
    unittest.main()
