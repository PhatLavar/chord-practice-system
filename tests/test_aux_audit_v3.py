"""AUX-AUDIT-v3 (RWC-Pop): meters, readers, song rules and outcomes on made-up songs.

Nothing here opens RWC, Billboard, GuitarSet or SWD data.
"""

from contextlib import redirect_stderr, redirect_stdout
import copy
import csv
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit import meters, rwc
from acr.data.auxaudit.labels import TONES
from acr.experiments.auxaudit import run, v3_audit, v3_common, v3_decide, v3_meters
from acr.experiments.f_aam import run as f_aam_run
from acr.vocabulary import QUALITIES, encode

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/auxaudit/aux-audit-v3.json"
NOTE = "1d4006aee89f398d0c3095a66cc9bbade04c8afba9352f81e41e3b7fe4d38a0b"
FRAME = 2048 / 44100
LIMITS = dict(offset=0.10, drift=0.15)


def chroma(y, late=0.0, noise=0.02, seed=0):
    """24-bin chroma (each half from A) of label frames whose sound comes `late` seconds later."""
    rng = np.random.default_rng(seed)
    source = np.clip(np.arange(len(y)) - round(late / FRAME), 0, len(y) - 1)
    x = rng.uniform(0, noise, (len(y), 12))
    for frame, label in enumerate(y[source]):
        if 0 < label <= 168:
            root, quality = divmod(label - 1, 14)
            x[frame, [(root + t - 9) % 12 for t in TONES[QUALITIES[quality]]]] += 1
    return np.concatenate([x, x], axis=1).astype(np.float32)


def labels(count=60, seconds=2.0, seed=1):
    """Label frames of `count` random plain chords, never two equal ones in a row."""
    rng, names = np.random.default_rng(seed), []
    while len(names) < count:
        label = encode(f"{'CDEFGAB'[rng.integers(7)]}:{('maj', 'min')[rng.integers(2)]}")
        if not names or label != names[-1]:
            names.append(label)
    times = np.arange(int(count * seconds / FRAME)) * FRAME
    return times, np.array(names)[np.minimum((times / seconds).astype(int), count - 1)]


def timed(times, x, y, minimum=5, **options):
    return meters.timing(times, meters.shape(x), y, minimum, **options)


class SoundMeter(unittest.TestCase):
    def test_known_offsets_and_their_sign(self):
        times, y = labels()
        for late in (0.0, 0.186, -0.279, 1.0):
            found = timed(times, chroma(y, late), y)
            self.assertAlmostEqual(found["offset"], late, delta=0.03)  # labels must move later
            self.assertLess(abs(found["drift"]), 0.03)

    def test_put_in_errors_are_caught_and_good_songs_pass(self):
        times, y = labels(120)
        x = chroma(y)
        centre = timed(times, x, y)["offset"]
        self.assertEqual(meters.within(timed(times, x, y), centre, LIMITS), (True, True))
        found = {name: timed(times, x, wrong) for name, wrong in meters.errors(times, y).items()}
        self.assertEqual(len(found), 4)
        for name, value in found.items():
            with self.subTest(error=name):
                self.assertFalse(all(meters.within(value, centre, LIMITS)))
        self.assertAlmostEqual(found["shift 1 s"]["offset"] - centre, -1.0, delta=0.05)
        self.assertAlmostEqual(found["jump 0.5 s"]["drift"], -0.5, delta=0.05)
        self.assertLess(found["stretch 0.2%"]["drift"], -0.15)  # a third of 240 s later

    def test_thirds_are_thirds_of_the_chord_labelled_time(self):
        y = np.full(900, -100)
        y[600:900] = np.repeat(np.arange(1, 31), 10)  # chords only in the last clock third
        times = np.arange(900) * FRAME
        first, last = meters.thirds(times, y)
        self.assertEqual((first.sum(), last.sum()), (100, 100))
        self.assertEqual(np.flatnonzero(first)[[0, -1]].tolist(), [600, 699])
        clock, _ = meters.thirds(times, y, by_clock=True)
        self.assertFalse(clock.any())

    def test_too_few_changes_give_no_drift(self):
        times, y = labels(18, 3.0)  # 6 chords in each third
        found = timed(times, chroma(y), y)
        self.assertEqual(found["changes"][0], 5)
        self.assertIsNotNone(found["drift"])
        y[times < 6.0] = y[0]  # one change less in the first third
        found = timed(times, chroma(y), y)
        self.assertEqual(found["changes"][0], 4)
        self.assertIsNone(found["drift"])
        self.assertEqual(meters.within(found, found["offset"], LIMITS), (True, False))
        nothing = timed(times, chroma(y), np.zeros(len(y), dtype=int))
        self.assertEqual((nothing["offset"], nothing["drift"]), (None, None))

    def test_n_and_gaps_are_no_chord_change(self):
        self.assertEqual(meters.changes(np.array([1, 1, 0, 1, -100, 1, 2, 0, 2, 1])), 2)
        events = [(0, 1, 5), (1, 2, 0), (2, 3, 5), (3, 4, 9), (4, 5, -100), (5, 6, 5)]
        self.assertEqual(meters.change_times(events), [3, 5])

    def test_summary_counts_songs_without_drift_as_not_passing(self):
        good = dict(offset=-0.1, drift=0.0)
        songs = [good, good, good, dict(offset=-0.1, drift=None), dict(offset=0.4, drift=0.0)]
        wrong = [dict(offset=0.5, drift=0.0)] * 4 + [good]
        results = [dict(timing={"as labelled": a, "moved": b}) for a, b in zip(songs, wrong)]
        found = v3_meters.timing_summary(results, LIMITS)
        self.assertAlmostEqual(found["median_offset"], -0.1)
        self.assertAlmostEqual(found["offset_within"], 0.8)
        self.assertAlmostEqual(found["both_within"], 0.6)
        self.assertAlmostEqual(found["errors_caught"]["moved"], 0.8)
        kept = found["errors_caught_among_songs_that_pass_without_error"]
        self.assertAlmostEqual(kept["moved"], 1.0)
        self.assertEqual(found["without_drift_value"], 1)

    def test_the_trial_gave_a_song_without_chords_the_first_step(self):
        nothing = dict(offset=None, first=None, last=None, drift=None)
        half = dict(offset=0.1, first=None, last=0.2, drift=None)
        good = dict(offset=0.1, first=0.1, last=0.2, drift=0.1)
        found = v3_meters.as_in_trial(dict(song="a", timing=dict(x=nothing, y=half, z=good)))
        first = -65 * 0.0464399
        for name, offset, drift in (("x", first, 0), ("y", 0.1, 0.2 - first), ("z", 0.1, 0.1)):
            self.assertAlmostEqual(found["timing"][name]["offset"], offset)
            self.assertAlmostEqual(found["timing"][name]["drift"], drift)
        # By the locked rules it has no value, does not pass and leaves the median alone.
        results = [
            dict(song=str(i), timing={"as labelled": t}) for i, t in enumerate((good, nothing))
        ]
        self.assertEqual(v3_meters.median_offset(results), 0.1)
        self.assertEqual(v3_meters.passing(results, LIMITS), {"0"})


class Beats(unittest.TestCase):
    def test_known_good_and_put_in_shift(self):
        beats = np.arange(0, 60, 0.5)
        events = [(i * 2.0, i * 2.0 + 2, 1 + 14 * (i % 5)) for i in range(20)]
        rules = dict(minimum_beat_seconds=0.4, put_in_shift=0.2)
        fast = np.arange(0, 60, 0.39)
        rows = v3_meters.beat_rows(dict(a=events, b=events), dict(a=beats, b=fast), rules)
        self.assertEqual([r["recording"] for r in rows], ["a"])  # b has a beat below 0.4 s
        found = v3_meters.beat_summary(rows, 1, 0.10)
        self.assertEqual((found["within"], found["shifts_caught"]), (1.0, 1.0))
        rows[0].update(distance=0.2, shifted=0.05)
        found = v3_meters.beat_summary(rows, 1, 0.10)
        self.assertEqual((found["within"], found["shifts_caught"]), (0.0, 0.0))

    def test_a_recording_without_a_chord_change_counts_against_the_meter(self):
        beats = np.arange(0, 60, 0.4)  # exactly the shortest beat, up to rounding
        events = [(i * 2.0, i * 2.0 + 2, 1 + 14 * (i % 5)) for i in range(20)]
        rules = dict(minimum_beat_seconds=0.4, put_in_shift=0.2)
        rows = v3_meters.beat_rows(dict(a=events), dict(a=beats, b=beats), rules)
        found = v3_meters.beat_summary(rows, 0, 0.10)
        self.assertEqual((found["recordings"], found["without_a_chord_change"]), (2, 1))
        self.assertEqual((found["within"], found["shifts_caught"]), (0.5, 0.5))
        self.assertEqual(
            found["among_recordings_with_a_chord_change"], dict(within=1.0, shifts_caught=1.0)
        )

    def test_a_shift_of_a_whole_beat_is_invisible(self):
        beats, changed = np.arange(0, 60, 0.5), np.arange(2.0, 40, 2)
        self.assertEqual(meters.beat_distance(changed + 0.5, beats), 0.0)
        self.assertIsNone(meters.beat_distance([], beats))


class Sevenths(unittest.TestCase):
    def ratios(self, audible=True, quality="min7", plain="min"):
        """One song: four seventh and four plain segments on one root, one second each."""
        rich, bare = encode("E:" + quality), encode("E:" + plain)
        names = np.repeat([rich, bare] * 4, 22)
        x = chroma(names if audible else np.full(len(names), bare), seed=3, noise=0.2)
        found = meters.profiles(meters.energy(x), names, FRAME, 0.5)
        return meters.pairs(found, quality, 2)

    def test_audible_missing_and_shuffled_sevenths(self):
        for quality, (plain, _) in meters.SEVENTHS.items():
            self.assertEqual(meters.separation(self.ratios(True, quality, plain)), 1.0)
        missing = meters.separation(self.ratios(False))
        self.assertTrue(0.0 < missing < 1.0)
        rng = np.random.default_rng(0)
        values = [meters.separation(meters.shuffled(self.ratios(), rng)) for _ in range(60)]
        low, high = meters.interval(values, 2000, 1)["interval"]
        self.assertTrue(low <= 0.5 <= high)

    def test_only_the_same_root_and_enough_long_segments_are_compared(self):
        names = np.repeat([encode(n) for n in ("E:min7", "E:min", "F:min7", "G:min")] * 2, 22)
        found = meters.profiles(meters.energy(chroma(names)), names, FRAME, 0.5)
        self.assertEqual(list(meters.pairs(found, "min7", 2)), [4])
        self.assertEqual(meters.pairs(found, "min7", 3), {})
        self.assertIsNone(meters.separation({}))
        short = np.repeat([encode("E:min7"), encode("E:min")] * 3, 10)  # 0.46 s each
        self.assertEqual(meters.profiles(meters.energy(chroma(short)), short, FRAME, 0.5), {})

    def test_chance_and_interval(self):
        self.assertEqual(meters.chance([1, 2], [1, 0]), 0.875)
        found = meters.interval([0.6] * 20, 100, 5)
        self.assertEqual(found["songs"], 20)
        np.testing.assert_allclose(found["interval"], [0.6, 0.6])
        self.assertIsNone(meters.interval([], 100, 5)["separation"])

    def test_verdicts(self):
        rule = dict(
            pass_separation=0.6, pass_interval_above=0.5, fail_interval_below=0.6, minimum_songs=15
        )

        def sound(separation, low, high, songs=20, blind=False):
            found = dict(songs=songs, separation=separation, interval=[low, high])
            return meters.sound_verdict(found, rule, blind)

        self.assertEqual(sound(0.6, 0.51, 0.7), "pass")
        self.assertEqual(sound(0.6, 0.50, 0.7), "inconclusive")
        self.assertEqual(sound(0.59, 0.55, 0.62), "inconclusive")
        self.assertEqual(sound(0.52, 0.45, 0.599), "fail")
        self.assertEqual(sound(0.9, 0.85, 0.95, songs=14), "inconclusive")
        self.assertEqual(sound(0.9, 0.85, 0.95, blind=True), "inconclusive")
        self.assertEqual(sound(0.4, 0.3, 0.5, blind=True), "inconclusive")
        midi = dict(pass_share=0.7, fail_share=0.5)
        verdicts = [meters.midi_verdict(v, midi) for v in (0.7, 0.69, 0.51, 0.5, None)]
        self.assertEqual(verdicts, ["pass", "inconclusive", "inconclusive", "fail", "inconclusive"])
        self.assertTrue(meters.kept(["inconclusive", "pass"]))
        self.assertFalse(meters.kept(["pass", "fail"]))
        self.assertFalse(meters.kept(["inconclusive", "inconclusive"]))


def midi_file(tracks, division=480):
    """tracks: [(name, channel, [(start_s, end_s, pitch)])] at 120 beats per minute."""

    def length(value):
        data = [value & 0x7F]
        while value := value >> 7:
            data.insert(0, value & 0x7F | 0x80)
        return bytes(data)

    chunks = b""
    for name, channel, notes in tracks:
        events = [
            (round(t * 960), on, p) for a, b, p in notes for t, on, p in ((a, 1, p), (b, 0, p))
        ]
        body, now = b"\x00\xff\x03" + length(len(name)) + name.encode(), 0
        for tick, on, pitch in sorted(events):
            body += length(tick - now) + bytes([(0x90 if on else 0x80) | channel, pitch, 64])
            now = tick
        body += b"\x00\xff\x2f\x00"
        chunks += b"MTrk" + struct.pack(">I", len(body)) + body
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), division) + chunks


class Readers(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def file(self, text, name="RWC_P001.csv"):
        path = self.root / name
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path

    def test_label_rule(self):
        kept = {"C:maj": "maj", "Ab:min7/b7": "min7", "F#:sus4": "sus4", "N": "N", "D:dim7": "dim7"}
        for label, kind in kept.items():
            self.assertEqual(rwc.kind(label), kind)
        self.assertEqual(rwc.target("Ab:min7/b7"), rwc.target("G#:min7"))
        for label in ("C:sus4(b7)", "C:maj(*3)", "C:maj9", "C:9", "C:min7(4)", "C:7(13)", "X", "C"):
            self.assertEqual((rwc.kind(label), rwc.target(label)), ("X", -100), label)
        with self.assertRaisesRegex(ValueError, "Not a chord label"):
            rwc.target("H:maj")

    def test_time_after_the_audio_and_moves(self):
        chords = [(0.0, 2.0, "N"), (2.0, 4.0, "C:maj"), (4.0, 9.0, "C:maj9")]
        c = encode("C:maj")
        self.assertEqual(
            rwc.segments(chords, 5.0), [(0.0, 2.0, 0), (2.0, 4.0, c), (4.0, 5.0, -100)]
        )
        self.assertEqual(rwc.segments(chords, 3.0), [(0.0, 2.0, 0), (2.0, 3.0, c)])
        self.assertEqual(rwc.segments(chords, 5.0, -2.5)[0], (0.0, 1.5, c))
        self.assertEqual(v3_audit.hours_by_kind(chords)["X"], 5.0)

    def test_bass_outside_the_triad(self):
        for label, outside in (
            ("C:maj/3", False),
            ("C:min/b3", False),
            ("C:min/5", False),
            ("C:maj/2", True),
            ("C:min/b7", True),
            ("C:maj/b7", True),
            ("C:min7/b7", False),  # not a plain triad
            ("C:maj", False),
        ):
            self.assertEqual(rwc.bass_outside_triad(label), outside, label)
        with self.assertRaisesRegex(ValueError, "Unknown bass"):
            rwc.bass_outside_triad("C:maj/x")

    def test_broken_text_files(self):
        head = "t_start;t_end;chord\n"
        good = rwc.read_chords(self.file(head + "0.0;1.0;N\n1.0;2.5;C:maj\n"))
        self.assertEqual(good, [(0.0, 1.0, "N"), (1.0, 2.5, "C:maj")])
        for text, reason in (
            (head, "no chord segment"),
            (head + "0.0;1.0;N\n1.5;2.5;C:maj\n", "unbroken"),
            (head + "0.0;1.0;N\n0.5;2.5;C:maj\n", "unbroken"),
            (head + "0.0;nan;N\n", "out of range"),
            (head + "0.0;1e9;N\n", "out of range"),
            (head + "a;1.0;N\n", "not a number"),
            (head + "0.0;1.0;\n", "empty chord"),
            ("a;b;c\n", "unexpected columns"),
            (b"\xff\xfe\x00", "not UTF-8"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                rwc.read_chords(self.file(text))
        with self.assertRaisesRegex(ValueError, "do not increase"):
            rwc.read_beats(self.file("t;beat\n0.5;1\n0.5;2\n"))
        with self.assertRaisesRegex(ValueError, "larger than any"):
            rwc.read_beats(self.file(b"x" * (rwc.MAXIMUM_BYTES + 1)))

    def test_overlap(self):
        ours = dict(a=("Eien no Réplica", "Kazuo Nishi"), b=("Promise", "Eri"), c=("!!", "X"))
        theirs = {
            "1": ("eien no replica", "Someone & KAZUO NISHI"),
            "2": ("Promise", "Eric Clapton"),
            "3": ("Promises", "Eri"),
            "4": ("??", "X"),
        }
        full, title_only = rwc.overlap(ours, theirs)
        self.assertEqual((full, title_only), ([("a", "1")], [("b", "2")]))

    def test_midi_without_drums_and_voice(self):
        data = midi_file(
            [
                ("", 0, []),
                ("PIANO", 0, [(0, 2, 60), (0, 2, 64)]),
                ("MELODY", 1, [(0, 2, 70)]),
                ("DRUMS", 9, [(0, 1, 36)]),
                ("SUB DR", 5, [(0, 1, 37)]),
                ("STEEL DRUM", 6, [(1, 2, 67)]),
            ]
        )
        notes, names = rwc.read_midi(self.file(data, "a.mid"))
        self.assertEqual(names[1:3], ["PIANO", "MELODY"])
        self.assertAlmostEqual(max(n[1] for n in notes), 2.0)
        band = rwc.band_notes(notes, names, [(2, "Melody")])
        self.assertEqual(sorted(n[2] for n in band), [60, 64, 67])
        with self.assertRaisesRegex(ValueError, "not called"):
            rwc.band_notes(notes, names, [(1, "MELODY")])
        table = self.file("RWCID;MIDITrackNo;MIDITrackName\nRWC_P001;2;MELODY\n")
        self.assertEqual(rwc.voice_tracks(table), dict(RWC_P001=[(2, "MELODY")]))

    def test_broken_midi_ends_in_a_clear_error(self):
        data = midi_file([("", 0, []), ("PIANO", 0, [(0, 2, 60), (1, 3, 64)])])
        cases = [b"", b"RIFF" + data[4:], data[:-12], data[:40], b"\x00" * 100]
        cases += [data[:10] + struct.pack(">H", 5000) + data[12:]]  # 5,000 tracks
        cases += [data[:12] + b"\xe7\x28" + data[14:], midi_file([("", 0, [])])]  # SMPTE; no note
        cases += [data[:18] + b"\xff\xff\xff\xff" + data[22:]]  # a track longer than the file
        for number, raw in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError) as caught:
                rwc.read_midi(self.file(raw, "bad.mid"))
            self.assertIn("bad.mid", str(caught.exception))
        rng = np.random.default_rng(0)
        for _ in range(200):  # random damage never ends in another kind of error
            raw = bytearray(data)
            for place in rng.integers(0, len(raw), 3):
                raw[place] = rng.integers(256)
            try:
                rwc.read_midi(self.file(bytes(raw), "bad.mid"))
            except ValueError:
                pass


class SongRules(unittest.TestCase):
    rules = dict(set_margin=0.05, move_seconds=[0.10, 3.0], beat_distance=0.10)
    limits = dict(LIMITS, beat=0.10)

    def plan(self, offset, drift=0.0, whole=0.0, median=-0.1):
        return v3_audit.planned_move(dict(offset=offset, drift=drift), median, whole, self.limits)

    def test_ok_moved_and_inconclusive_songs(self):
        self.assertEqual(self.plan(-0.1), ("OK", 0.0))
        self.assertEqual(self.plan(-0.1, drift=0.151), (None, None))
        self.assertEqual(self.plan(-0.1, drift=None), (None, None))
        self.assertEqual(self.plan(None, drift=None), (None, None))
        result, move = self.plan(0.4)
        self.assertIsNone(result)
        self.assertAlmostEqual(move, 0.5)

        def after(offset, distance, move, drift=0.0):
            found = dict(offset=offset, drift=drift)
            return v3_audit.after_move(found, distance, move, -0.1, self.limits, self.rules)

        self.assertEqual(after(-0.1, 0.05, 0.5), "SHIFTED")
        self.assertEqual(after(-0.1, 0.05, -3.0), "SHIFTED")
        for case in ((-0.1, 0.11, 0.5), (-0.1, None, 0.5), (0.1, 0.05, 0.5), (-0.1, 0.05, 3.01)):
            self.assertEqual(after(*case), "INCONCLUSIVE", case)
        self.assertEqual(after(-0.1, 0.05, 0.5, drift=0.2), "INCONCLUSIVE")
        self.assertEqual(after(-0.1, 0.05, 0.09), "INCONCLUSIVE")

    def test_the_whole_set(self):
        references = [-0.11, -0.05, 0.0]
        for median in (-0.16, -0.1, 0.05):
            self.assertEqual(v3_audit.set_move(median, references, self.rules), 0.0)
        whole = v3_audit.set_move(0.345, references, self.rules)
        self.assertAlmostEqual(whole, 0.4)
        result, move = self.plan(0.35, whole=whole, median=0.345)
        self.assertIsNone(result)  # no song is OK where it is
        self.assertAlmostEqual(move, 0.4)
        self.assertAlmostEqual(self.plan(0.845, whole=whole, median=0.345)[1], 0.9)

    def test_file_rules(self):
        rules = dict(length_seconds=0.1, minimum_peak=0.01, maximum_full_scale_share=0.001)
        good = dict(finite=True, duration=200.05, peak=0.9, full_scale_share=0.001)
        self.assertEqual(v3_audit.file_reasons(good, 200.0, rules), [])
        for change, reason in (
            (dict(duration=200.2), "listed"),
            (dict(peak=0.009), "silent"),
            (dict(full_scale_share=0.0011), "clipped"),
            (dict(finite=False), "non-finite"),
            (dict(error="does not decode"), "does not decode"),
        ):
            self.assertIn(reason, v3_audit.file_reasons(dict(good, **change), 200.0, rules)[0])

    def test_empty_chroma_and_seconds(self):
        x = np.ones((200, 24))
        x[:20] = 0  # 10 of F's frames; 5 of them under N
        frame = v3_audit.FRAME_SECONDS
        segments = [(0, 5 * frame, 0), (5 * frame, 50 * frame, 1), (50 * frame, 60 * frame, -100)]
        kept, y, share = v3_audit.every_second(x, segments)
        self.assertEqual((len(kept), (y == 0).sum(), (y == 1).sum()), (100, 5, 40))
        self.assertAlmostEqual(share, 5 / 45)
        seconds = v3_audit.kept_seconds(y)
        self.assertAlmostEqual(seconds["maj"], 40 * frame)
        self.assertAlmostEqual(sum(seconds.values()), 45 * frame)

    def test_scoring_on_f_chroma(self):
        y = np.repeat([encode(n) for n in ("C:maj", "A:min", "F:maj7", "G:7")], 20)
        self.assertEqual(v3_audit.chroma_wins(chroma(y), y, v3_audit.FRAME_SECONDS), (4, 4))
        wrong = np.where(y > 0, (y - 1 + 14) % 168 + 1, y)
        self.assertEqual(v3_audit.chroma_wins(chroma(y), wrong, v3_audit.FRAME_SECONDS), (4, 0))


class Outcome(unittest.TestCase):
    minimum = dict(songs=50, labelled_hours=3.5, sevenths_hours=0.9)

    def facts(self, ok=60, inconclusive=20, reject=5, **changes):
        states = ["ok"] * ok + ["INCONCLUSIVE"] * inconclusive + ["REJECT"] * reject
        songs = {f"s{i:03d}": state for i, state in enumerate(states)}
        hour = dict.fromkeys(v3_decide.KINDS, 0.0)
        hour.update(maj=160.0, min7=40.0, maj7=20.0, N=5.0, **{"7": 20.0})  # 245 s a song
        types = {q: dict(kept=True, failed=False) for q in v3_decide.SEVENTHS}
        facts = dict(
            stopped=[],
            songs=songs,
            seconds={sid: hour for sid in songs},
            types=types,
            timing_valid=True,
            controls_valid=True,
            P1_holds=True,
            P1_excused=False,
            P2_holds=True,
        )
        return dict(facts, **changes)

    def outcome(self, **changes):
        return v3_decide.decide(self.facts(**changes), self.minimum)

    def types(self, **states):
        result = {q: dict(kept=True, failed=False) for q in v3_decide.SEVENTHS}
        for quality, state in states.items():
            result[quality.strip("_")] = dict(kept=False, failed=state == "fail")
        return result

    def test_admit_and_mask(self):
        found = self.outcome()
        self.assertEqual(found["outcome"], "ADMIT")
        self.assertAlmostEqual(found["left"]["labelled_hours"], 60 * 245 / 3600)
        self.assertAlmostEqual(found["left"]["sevenths_hours"], 60 * 80 / 3600)
        for state in ("fail", "open"):
            found = self.outcome(types=self.types(maj7=state))
            self.assertEqual(
                (found["outcome"], found["masked_types"]), ("ADMIT-WITH-MASK", ["maj7"])
            )
            self.assertAlmostEqual(found["left"]["labelled_hours"], 60 * 225 / 3600)
            self.assertAlmostEqual(found["left"]["sevenths_hours"], 60 * 60 / 3600)

    def test_missed_minimum(self):
        found = self.outcome(ok=45, inconclusive=20)
        self.assertEqual(found["outcome"], "INCONCLUSIVE")
        self.assertIn("songs", found["reasons"][0])
        self.assertEqual(self.outcome(ok=45, inconclusive=4)["outcome"], "REJECT")
        # Without min7 too little is left. It counts as open only when the meter did not fail it.
        self.assertEqual(self.outcome(types=self.types(min7="open"))["outcome"], "INCONCLUSIVE")
        found = self.outcome(inconclusive=0, types=self.types(min7="fail"))
        self.assertEqual(found["outcome"], "REJECT")
        self.assertEqual(found["missed_minimums"], ["labelled_hours", "sevenths_hours"])

    def test_pitch_and_validity(self):
        for changes, expected in (
            (dict(P1_holds=False), "REJECT"),
            (dict(P2_holds=False), "REJECT"),
            (dict(P1_holds=False, P1_excused=True), "INCONCLUSIVE"),
            (dict(timing_valid=False), "INCONCLUSIVE"),
            (dict(controls_valid=False), "INCONCLUSIVE"),
            (dict(controls_valid=False, P1_holds=False), "INCONCLUSIVE"),
            (dict(P1_holds=False, ok=45), "INCONCLUSIVE"),  # first match
            (dict(ok=0, inconclusive=0, controls_valid=None, P1_holds=None), "REJECT"),
            (dict(ok=0, inconclusive=90, controls_valid=None, P1_holds=None), "INCONCLUSIVE"),
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.outcome(**changes)["outcome"], expected)
        found = v3_decide.decide(dict(stopped=["part C: md5"]), self.minimum)
        self.assertEqual(found, dict(outcome="INVALID", reasons=["part C: md5"]))

    def test_exact_minimum_is_enough(self):
        facts = self.facts(ok=50, inconclusive=0, reject=0)
        minimum = dict(songs=50, labelled_hours=50 * 245 / 3600, sevenths_hours=50 * 80 / 3600)
        minimum = {k: v - 1e-12 if k != "songs" else v for k, v in minimum.items()}
        self.assertEqual(v3_decide.decide(facts, minimum)["outcome"], "ADMIT")
        self.assertEqual(v3_decide.decide(facts, dict(minimum, songs=51))["outcome"], "REJECT")


class Config(unittest.TestCase):
    def setUp(self):
        self.cfg = v3_common.load(CONFIG)

    def test_locked_choices(self):
        cfg, parts = self.cfg, self.cfg["parts"]
        self.assertEqual(cfg["locked"]["protocol_notes"][0]["sha256"], NOTE)
        note = ROOT / cfg["locked"]["protocol_notes"][0]["path"]
        if note.is_file():
            self.assertEqual(sha256_file(note), NOTE)
        archive = cfg["shared"]["rwc"]["archive"]
        self.assertEqual(
            (archive["bytes"], archive["md5"]),
            (4_071_840_278, "960a11a2d7fb603ad0dae8428f53d4f0"),
        )
        self.assertEqual((cfg["compute"]["cap_seconds"], cfg["compute"]["workers"]), (7200, 6))
        b = parts["B"]
        self.assertEqual(b["timing_limits"], dict(offset=0.10, drift=0.15))
        self.assertEqual(
            b["minimum"],
            dict(
                offset_within=0.80,
                both_within=0.70,
                errors_caught=0.90,
                separation=0.60,
                known_separation=0.90,
                beat_within=0.90,
                beat_caught=0.90,
            ),
        )
        self.assertEqual((len(set(b["trial"]["songs"])), b["songs"]), (122, 245))
        self.assertEqual(parts["C"]["maximum_full_scale_share"], 0.001)
        self.assertEqual(parts["D"], SongRules.rules)
        e = parts["E"]
        self.assertEqual((e["P1_minimum_win_share"], e["P2_maximum_songs"]), (0.80, 5))
        self.assertEqual((e["K1_songs"], e["K1_minimum_followed"]), (20, 18))
        self.assertEqual((e["maximum_cents"], e["chroma_margin"]), (33, 0.05))
        self.assertEqual(parts["F"]["midi"], dict(pass_share=0.70, fail_share=0.50))
        self.assertEqual(parts["G"]["minimum"], Outcome.minimum)
        self.assertEqual(cfg["guitarset"]["players"], ["00", "01", "02", "03"])
        self.assertFalse(any("aux" in Path(p).parts for p in cfg["layout"].values()))

    def test_trial_songs_are_training_songs(self):
        with (ROOT / "splits/billboard-v1.csv").open(encoding="utf-8") as stream:
            partition = {r["id"]: r["partition"] for r in csv.DictReader(stream)}
        roles = {partition[rid] for rid in self.cfg["parts"]["B"]["trial"]["songs"]}
        self.assertEqual(roles, {"train_labeled"})


class Runner(unittest.TestCase):
    """The command line around the parts; the parts themselves are replaced."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        cfg = v3_common.load(CONFIG)
        cfg["layout"] = dict(reports_root=str(self.root / "r"), work=str(self.root / "w"))
        self.source = mock.Mock()
        for target, name, value in (
            (v3_common, "load", lambda path: cfg),
            (f_aam_run, "require_source", self.source),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def go(self, stage, module, function, effect):
        with mock.patch.object(module, function, side_effect=effect):
            with redirect_stdout(io.StringIO()):
                return run.audit_v3(stage, CONFIG)

    def test_stop_and_too_slow_become_receipts(self):
        found = self.go("v3-a", v3_audit, "labels_part", v3_common.Stopped("pin differs"))
        self.assertEqual(found, dict(status="STOP", reason="pin differs"))
        self.assertEqual(read_json(self.root / "r/a-labels.json")["status"], "STOP")
        self.source.assert_not_called()  # parts A and B run before the tag exists
        slow = v3_common.Halt("TOO SLOW", "3 h predicted")
        found = self.go("v3-c", v3_audit, "features_part", slow)
        self.assertEqual(found, dict(status="TOO SLOW", reason="3 h predicted"))
        self.source.assert_called_once_with("exp/aux-audit-v3")

    def test_rwc_sound_needs_the_tagged_code(self):
        self.source.side_effect = ValueError("src differs from the tag")
        for name, module, function in (
            ("v3-c", v3_audit, "features_part"),
            ("v3-d", v3_audit, "timing_part"),
            ("v3-e", v3_audit, "pitch_part"),
            ("v3-f", v3_audit, "sevenths_part"),
            ("v3-g", v3_decide, "decide_part"),
        ):
            with self.subTest(stage=name), self.assertRaisesRegex(ValueError, "the tag"):
                self.go(name, module, function, AssertionError("the part ran"))

    def test_config_and_stage_go_together(self):
        old = ROOT / "configs/auxaudit/aux-audit-v2.3.json"
        for stage, config in (("v3-a", old), ("v23-decide", CONFIG)):
            arguments = ["run", "--stage", stage, "--config", str(config)]
            with mock.patch.object(sys, "argv", arguments), redirect_stderr(io.StringIO()) as text:
                with self.assertRaises(SystemExit) as caught:
                    run.main()
            self.assertEqual(caught.exception.code, 2, text.getvalue())


class Protected(unittest.TestCase):
    """Fake caches that hold protected or development recordings next to training ones."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = copy.deepcopy(v3_common.load(CONFIG))
        self.split = v3_common.read_table(ROOT / "splits/billboard-v1.csv")
        self.cfg["shared"]["billboard_split"] = str(ROOT / "splits/billboard-v1.csv")

    def songs(self, corpus, roles):
        folder = self.root / corpus
        folder.mkdir(exist_ok=True)
        hashes = {}
        for rid in roles:
            path = folder / f"{rid}.npz"
            np.savez(path, times=np.arange(3.0), x=np.zeros((3, 24)), y=np.zeros(3, dtype=int))
            hashes[path.name] = sha256_file(path)
        meta = dict(artifact_sha256=hashes, identity=dict(roles=roles))
        write_json(folder / "metadata.json", meta)
        spec = self.cfg["shared"]["caches"]
        spec["root"] = str(self.root)
        spec["metadata_sha256"][corpus] = sha256_file(folder / "metadata.json")
        return v3_common.TrainSongs(self.cfg, corpus)

    def first(self, partition):
        return next(r["id"] for r in self.split if r["partition"] == partition)

    def test_only_training_recordings_open(self):
        train, dev = self.first("train_labeled"), self.first("validation")
        songs = self.songs("billboard", {train: "train", dev: "validation"})
        self.assertEqual(songs.ids, [train])
        self.assertEqual(len(songs[train]), 3)
        for rid in (dev, self.first("test"), self.first("train_hidden")):
            with self.assertRaisesRegex(ValueError, "Not a training recording"):
                songs[rid]
        for partition in ("test", "train_hidden", "validation"):
            with self.assertRaisesRegex(ValueError, "non-training"):
                self.songs("billboard", {self.first(partition): "train"})

    def test_guitarset_player_04(self):
        with self.assertRaisesRegex(ValueError, "player 04"):
            self.songs("guitarset", {"04_BN1-129-Eb_comp": "train"})
        with self.assertRaisesRegex(ValueError, "player 04"):
            annotations = self.root / "a.zip"
            v3_audit.mixes.zipfile.ZipFile(annotations, "w").close()
            self.cfg["guitarset"]["annotations"] = str(annotations)
            v3_meters.guitarset_beats(self.cfg, ["04_BN1-129-Eb_comp"])

    def test_changed_song_and_cache(self):
        songs = self.songs("swd", dict(a="train"))
        np.savez(self.root / "swd/a.npz", times=np.arange(2.0))
        with self.assertRaisesRegex(ValueError, "Cached song changed"):
            songs["a"]
        write_json(self.root / "swd/metadata.json", dict(changed=True))
        with self.assertRaisesRegex(ValueError, "differs from its pin"):
            v3_common.TrainSongs(self.cfg, "swd")


if __name__ == "__main__":
    unittest.main()
