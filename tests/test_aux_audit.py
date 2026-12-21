"""Known-answer tests for the AUX-AUDIT-v1 readers, masks, content classes and stop rule."""

import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

import numpy as np

from acr.data.auxaudit import aam
from acr.data.auxaudit import guitar_techs as gt
from acr.data.auxaudit import jazznet as jn
from acr.data.auxaudit.archive import file_digests, safe_unpack, unsafe_reason
from acr.data.auxaudit.labels import (
    account,
    chord_set,
    content_class,
    content_summary,
    hidden_extension,
)
from acr.data.auxaudit.midi import coverage_grid, grid_classes, parse, sounding_classes
from acr.data.auxaudit.reference import leakage
from acr.data.auxaudit.signal import boundary_hits, clip_mask
from acr.experiments.auxaudit.common import Ledger, sample, stem
from acr.experiments.auxaudit.guitar_techs import best_lag
from acr.experiments.auxaudit.jazznet import template


def midi_bytes(events, division=480, tempo=500000):
    """Format-0 file from (delta_ticks, status, data1, data2) events plus a tempo event."""

    def varlen(value):
        out = [value & 0x7F]
        value >>= 7
        while value:
            out.insert(0, (value & 0x7F) | 0x80)
            value >>= 7
        return bytes(out)

    track = varlen(0) + b"\xff\x51\x03" + tempo.to_bytes(3, "big")
    for delta, status, a, b in events:
        track += varlen(delta) + bytes([status, a, b])
    track += varlen(0) + b"\xff\x2f\x00"
    header = b"MThd" + (6).to_bytes(4, "big") + bytes([0, 0, 0, 1]) + division.to_bytes(2, "big")
    return header + b"MTrk" + len(track).to_bytes(4, "big") + track


class MidiTests(unittest.TestCase):
    def test_parse_tempo_running_status_and_zero_velocity_off(self):
        # 120 bpm, 480 ticks/beat: 480 ticks = 0.5 s. C4 on at 0, off at 480 (velocity-0
        # note-on in running status); E4 on at 480 with explicit note-off at 1440.
        data = midi_bytes(
            [(0, 0x90, 60, 100), (480, 0x90, 60, 0), (0, 0x90, 64, 90), (960, 0x80, 64, 0)]
        )
        notes = parse(data)
        self.assertEqual([(n[2], n[0], n[1]) for n in notes], [(60, 0.0, 0.5), (64, 0.5, 1.5)])

    def test_sounding_classes_union_and_threshold(self):
        notes = [(0.0, 0.3, 60), (0.25, 0.6, 72), (0.0, 0.4, 64), (0.0, 1.0, 67)]
        # C covers [0, 0.6) = 60% of [0, 1): kept; E covers 40%: dropped; G 100%: kept.
        self.assertEqual(sounding_classes(notes, 0.0, 1.0), frozenset({0, 7}))
        grid = coverage_grid(notes, 1.0)
        self.assertEqual(grid_classes(grid, 0.0, 1.0), frozenset({0, 7}))
        self.assertEqual(grid_classes(grid, 0.0, 1.0, fraction=0), frozenset({0, 4, 7}))

    def test_grid_exclusion(self):
        notes = [(0.0, 1.0, 60, "Drums", "drums"), (0.0, 1.0, 64, "Piano", "chords")]
        grid = coverage_grid(notes, 1.0, exclude=lambda n: n[4] == "drums")
        self.assertEqual(grid_classes(grid, 0.0, 1.0), frozenset({4}))


class LabelTests(unittest.TestCase):
    def test_chord_sets_and_classes(self):
        self.assertEqual(chord_set("C:maj"), frozenset({0, 4, 7}))
        self.assertEqual(chord_set("A:hdim7/b3"), frozenset({9, 0, 3, 7}))
        self.assertIsNone(chord_set("N"))
        self.assertIsNone(chord_set("C:9"))
        c = chord_set("C:maj")
        self.assertEqual(content_class(c, frozenset({0, 4, 7})), "exact")
        self.assertEqual(content_class(c, frozenset({0, 4, 7, 10})), "superset")
        self.assertEqual(content_class(c, frozenset({0, 4})), "missing")
        self.assertEqual(content_class(c, frozenset({1, 5})), "disjoint")
        self.assertEqual(content_class(c, frozenset()), "disjoint")

    def test_hidden_extension_only_for_majmin(self):
        self.assertTrue(hidden_extension("G:maj", frozenset({7, 11, 2, 5})))  # G7: F = b7
        self.assertTrue(hidden_extension("A:min", frozenset({9, 0, 4, 6})))  # F# = 6
        self.assertFalse(hidden_extension("A:min", frozenset({9, 0, 4})))
        self.assertFalse(hidden_extension("G:7", frozenset({7, 11, 2, 5})))

    def test_account_counts_n_x_oov_and_keeps_bass_in_reference(self):
        result = account(
            [
                ("Cmaj", "C:maj", 0.0, 2.0),
                ("Amin", "A:min/b3", 2.0, 3.0),
                ("N.C.", "N", 3.0, 4.5),
                ("BNE", "X", 4.5, 5.0),
                ("weird", "OOV:weird", 5.0, 5.25),
            ]
        )
        self.assertEqual(result["totals"]["encodable"], 3.0)
        self.assertEqual(result["totals"]["inverted"], 1.0)
        self.assertEqual(result["totals"]["N"], 1.5)
        self.assertEqual(result["totals"]["X"], 0.5)
        self.assertEqual(result["totals"]["OOV"], 0.25)
        self.assertEqual(result["quality_seconds"], {"maj": 2.0, "min": 1.0})

    def test_content_summary_rates(self):
        rows = [
            ("C:maj", 6.0, "exact", False),
            ("C:maj", 2.0, "superset", True),
            ("C:7", 1.0, "missing", False),
            ("D:min", 1.0, "disjoint", False),
        ]
        summary = content_summary(rows)
        self.assertAlmostEqual(summary["exact_plus_superset_fraction"], 0.8)
        self.assertAlmostEqual(summary["hidden_extension_rate"], 2.0 / 9.0)


class AamReaderTests(unittest.TestCase):
    def test_arff_without_data_line_and_segments(self):
        text = (
            "@RELATION 'x'\n\n@ATTRIBUTE 'Start time in seconds' NUMERIC\n"
            "@ATTRIBUTE 'Bar count' NUMERIC\n@ATTRIBUTE 'Quarter count' NUMERIC\n"
            "@ATTRIBUTE 'Chord name' STRING\n\n0.0,1,1,'Fmaj'\n0.5,1,2,'Fmaj'\n"
            "1.0,1,3,'A#maj'\n1.5,1,4,'N.C.'\n"
        )
        beats = aam.beats(text)
        self.assertEqual(beats[2], (1.0, "A#maj"))
        self.assertEqual(
            aam.chord_segments(beats, 2.0),
            [("Fmaj", 0.0, 1.0), ("A#maj", 1.0, 1.5), ("N.C.", 1.5, 2.0)],
        )
        table = {"N.C.": "N", "BASS NOTE EXCEPTION": "X"}
        self.assertEqual(aam.to_harte("A#maj", table), "A#:maj")
        self.assertEqual(aam.to_harte("Ebmin", table), "Eb:min")
        self.assertEqual(aam.to_harte("N.C.", table), "N")
        self.assertEqual(aam.to_harte("BASS NOTE EXCEPTION", table), "X")
        self.assertEqual(aam.to_harte("X", table), "X")
        self.assertEqual(aam.to_harte("Csus4", table), "OOV:Csus4")

    def test_clean_beats_overrun_agree_conflict_and_after_end(self):
        rows = [
            (0.0, "Cmaj"),
            (1.0, "Cmaj"),
            (2.0, "Dmin"),  # overrun by the next part, agrees
            (3.0, "Emin"),  # overrun, conflicts -> X
            (2.0005, "Dmin"),
            (3.0, "Fmaj"),
            (4.0, "Gmaj"),
            (5.0, "Gmaj"),  # at the end mark: dropped
        ]
        kept, stats = aam.clean_beats(rows, end=5.0)
        self.assertEqual([s for _, s in kept], ["Cmaj", "Cmaj", "Dmin", "X", "Gmaj"])
        self.assertEqual(stats["overrun_rows"], 2)
        self.assertEqual(stats["overrun_agree"], 1)
        self.assertEqual(stats["overrun_conflict_to_x"], 1)
        self.assertEqual(stats["rows_after_end_dropped"], 1)

    def test_roles(self):
        text = "Melody:\n+ Violin [55,96,x]\nChords:\n+ Piano [21,108,y]\nBass:\n"
        text += "+ ElectricBass [28,55,z]\n\n+ Drums [-,-,d]\n"
        self.assertEqual(
            aam.roles(text),
            {"Violin": "melody", "Piano": "chords", "ElectricBass": "bass", "Drums": "drums"},
        )


class JazznetTests(unittest.TestCase):
    TABLE = {
        "maj-chord": "maj",
        "min7b5-chord": "hdim7",
        "dim7-chord": "dim7",
        "sixth-chord": "maj6",
    }

    def test_parse_name_with_hyphenated_modes(self):
        self.assertEqual(jn.parse_name("A-1-aug-chord-2"), ("A", 1, "aug-chord", 2))
        self.assertEqual(jn.parse_name("C#-2-ii#-V#-ii-V-32"), ("C#", 2, "ii#-V#-ii-V", 32))
        self.assertEqual(jn.parse_name("Bb-3-I-VI-ii-V-maj-0")[2], "I-VI-ii-V-maj")

    def test_inversions_become_harte_bass_degrees(self):
        self.assertEqual(jn.chord_harte("C", "maj-chord", 0, self.TABLE), "C:maj")
        self.assertEqual(jn.chord_harte("C", "maj-chord", 1, self.TABLE), "C:maj/3")
        self.assertEqual(jn.chord_harte("Eb", "maj-chord", 2, self.TABLE), "Eb:maj/5")
        self.assertEqual(jn.chord_harte("B", "min7b5-chord", 3, self.TABLE), "B:hdim7/b7")
        self.assertEqual(jn.chord_harte("A", "dim7-chord", 3, self.TABLE), "A:dim7/bb7")
        self.assertEqual(jn.chord_harte("G", "sixth-chord", 3, self.TABLE), "G:maj6/6")
        self.assertEqual(jn.chord_harte("G", "perf5-chord", 1, self.TABLE), "OOV:perf5-chord")
        with self.assertRaises(ValueError):
            jn.bass_degree("maj", 3)

    def test_progression_census_template(self):
        # Dm7 in C: interval 2 above the key, min7; G7 in C: 7:7; a dyad matches nothing.
        self.assertEqual(template(frozenset({2, 5, 9, 0}), "C"), "2:min7")
        self.assertEqual(template(frozenset({7, 11, 2, 5}), "C"), "7:7")
        self.assertEqual(template(frozenset({0, 7}), "C"), "none")
        self.assertEqual(template(frozenset(), "C"), "silent")


class GuitarTechsTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(gt.parse_stem("micamp_Set1_m7b5"), ("Set1", "m7b5"))
        self.assertEqual(gt.parse_stem("midi_Drop3_Maj7"), ("Drop3", "Maj7"))
        with self.assertRaises(ValueError):
            gt.parse_stem("._midi_Set1_m7")

    def test_windows_with_early_onset_and_extent(self):
        notes = [
            (0.008, 0.034, 71),
            (0.041, 3.729, 58),
            (0.113, 3.70, 65),
            (3.987, 7.649, 66),
            (4.192, 7.721, 59),
        ]
        windows = gt.chord_windows(notes, 4.0, 0.5)
        self.assertEqual(sorted(windows), [0, 1])
        self.assertEqual(windows[0][:2], (0.008, 3.729))
        self.assertEqual(windows[1][:2], (3.987, 7.721))

    def test_anchor_and_chromatic_roots(self):
        bb = frozenset({10, 2, 5})
        b = frozenset({11, 3, 6})
        broken = frozenset({0, 7})
        roots, anchor = gt.anchored_roots("maj", [broken, bb, b])
        self.assertEqual((roots, anchor), ([9, 10, 11], 1))
        # Augmented triads are symmetric: three roots fit, so they cannot anchor.
        self.assertEqual(gt.anchored_roots("aug", [frozenset({0, 4, 8})]), (None, None))
        self.assertEqual(gt.harte(10, "maj", 58), "Bb:maj")
        self.assertEqual(gt.harte(11, "maj", 63), "B:maj/3")
        self.assertEqual(gt.harte(0, "min7", 70), "C:min7/b7")
        self.assertEqual(gt.harte(0, "maj", 61), "C:maj")

    def test_best_lag(self):
        rate = 48000
        reference = np.zeros(4000)
        reference[[500, 1500, 2600]] = 1.0
        other = np.roll(reference, 8)  # 8 envelope frames * 128 / 48000 s
        self.assertAlmostEqual(best_lag(reference, other, rate), 8 * 128 / rate)


class ArchiveTests(unittest.TestCase):
    def test_unsafe_names(self):
        self.assertIsNone(unsafe_reason("a/b.wav"))
        self.assertIsNotNone(unsafe_reason("../x"))
        self.assertIsNotNone(unsafe_reason("/abs"))
        self.assertIsNotNone(unsafe_reason("a\\b"))
        self.assertIsNotNone(unsafe_reason("C:/x"))
        self.assertIsNotNone(unsafe_reason("link", "symlink"))

    def test_zip_traversal_refused_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("ok.txt", "fine")
                z.writestr("../evil.txt", "bad")
            with self.assertRaises(ValueError):
                safe_unpack(archive, root / "out")
            self.assertFalse((root / "out").exists())
            self.assertFalse((root / "evil.txt").exists())

    def test_tar_symlink_refused_and_good_tar_unpacked_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "bad.tar.gz"
            with tarfile.open(bad, "w:gz") as t:
                info = tarfile.TarInfo("link")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                t.addfile(info)
            with self.assertRaises(ValueError):
                safe_unpack(bad, root / "bad-out")
            good = root / "good.tar.gz"
            with tarfile.open(good, "w:gz") as t:
                data = b"abc"
                info = tarfile.TarInfo("d/a.txt")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            self.assertEqual(safe_unpack(good, root / "good-out")["files"], 1)
            self.assertEqual((root / "good-out/d/a.txt").read_bytes(), b"abc")
            with self.assertRaises(FileExistsError):
                safe_unpack(good, root / "good-out")
            md5, sha = file_digests(root / "good-out/d/a.txt")
            self.assertEqual(md5, "900150983cd24fb0d6963f7d28e17f72")
            self.assertEqual(
                sha, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            )

    def test_stem(self):
        self.assertEqual(stem("chords.tar.gz"), "chords")
        self.assertEqual(stem("P1_chords.zip"), "P1_chords")


class SignalTests(unittest.TestCase):
    def test_boundary_hits(self):
        hits = boundary_hits([1.0, 2.0, 3.0], [0.97, 2.06, 2.99], 0.05)
        self.assertEqual([h for _, _, h in hits], [True, False, True])
        self.assertAlmostEqual(hits[1][1], 0.06)
        self.assertEqual(boundary_hits([1.0], [], 0.05)[0][2], False)

    def test_clip_mask_turns_silence_and_pre_onset_into_x(self):
        rate = 8000
        tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate).astype(np.float32)
        samples = np.concatenate(
            [np.zeros(rate // 2, np.float32), tone, np.zeros(rate, np.float32)]
        )
        keep, labelled, x, first, last = clip_mask(samples, rate, -40.0)
        total = len(samples) / rate
        self.assertAlmostEqual(labelled + x, total, places=6)
        # The loud second is kept, widened by at most one centred window plus one hop.
        self.assertLess(abs(labelled - 1.0), (2048 + 512) / rate + 1e-6)
        self.assertLess(abs(first - 0.5), 1024 / rate + 1e-6)
        keep2, labelled2, _, first2, _ = clip_mask(samples, rate, -40.0, onset_time=1.0)
        self.assertGreaterEqual(first2, 1.0)
        self.assertLess(labelled2, labelled)


class ProbeInputTests(unittest.TestCase):
    def test_install_verifies_manifest_pin_and_file_hashes(self):
        import hashlib
        import json

        from acr.experiments.auxaudit.probe import INPUT_NAME, expected_frames, install

        audio = b"RIFF-fake-audio"
        manifest = dict(
            files=[dict(dataset="d", member="d/01.wav", sha256=hashlib.sha256(audio).hexdigest())]
        )
        text = (json.dumps(manifest, indent=2) + "\n").encode()
        pin = hashlib.sha256(text).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            with zipfile.ZipFile(root / "input" / (INPUT_NAME + ".zip"), "w") as z:
                z.writestr(f"{INPUT_NAME}/manifest.json", text)
                z.writestr(f"{INPUT_NAME}/d/01.wav", audio)
            folder, loaded = install(root / "input", root / "installed", pin)
            self.assertEqual(loaded, manifest)
            self.assertEqual((folder / "d/01.wav").read_bytes(), audio)
            with self.assertRaises(ValueError):
                install(root / "input", root / "installed", "0" * 64)
            (folder / "d/01.wav").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                install(root / "input", root / "installed", pin)
        # 1 s at 16 kHz -> 44,100 samples -> ceil(44100 / 2048) = 22 NNLS frames.
        frames, seconds = expected_frames(np.zeros(16000, np.float32), 16000)
        self.assertEqual((frames, seconds), (22, 1.0))


class LedgerTests(unittest.TestCase):
    def test_stop_at_first_failure_and_mask(self):
        ledger = Ledger()
        ledger.run("A0", lambda: dict(status="pass"))
        ledger.run("A1", lambda: dict(status="mask", mask="m"))
        ledger.run("A2", lambda: dict(status="fail"))
        called = []
        ledger.run("A3", lambda: called.append(1) or dict(status="pass"))
        self.assertEqual(called, [])
        self.assertFalse(ledger.pending("A7", "x"))
        summary = ledger.summary()
        self.assertEqual(summary["stopped_at"], "A2")
        self.assertEqual(summary["status"]["A3"], "not run")
        self.assertEqual(summary["mechanical_decision_so_far"], "REJECT")

    def test_pending_and_mask_decision(self):
        ledger = Ledger()
        ledger.run("A4", lambda: dict(status="mask", mask="root+triad"))
        ledger.pending("A7", "kaggle")
        self.assertTrue(ledger.summary()["mechanical_decision_so_far"].startswith("pending"))
        ledger.status["A7"] = "pass"
        self.assertEqual(ledger.summary()["mechanical_decision_so_far"], "ADMIT-WITH-MASK")

    def test_seeded_sample_is_fixed_and_sorted(self):
        ids = [f"{i:03d}" for i in range(50)]
        self.assertEqual(sample(ids, 10, 20261221), sample(list(reversed(ids)), 10, 20261221))
        self.assertEqual(len(set(sample(ids, 10, 20261221))), 10)
        self.assertEqual(sample(ids[:4], 10, 1), ids[:4])

    def test_leakage(self):
        result = leakage({"a": "h1", "b": "h2", "c": "h1"}, {"h2": "guitarset:x.wav"})
        self.assertEqual(result["reference_matches"], {"b": "guitarset:x.wav"})
        self.assertEqual(result["within_duplicates"], [["a", "c"]])


if __name__ == "__main__":
    unittest.main()
