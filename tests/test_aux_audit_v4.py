"""AUX-AUDIT-v4: every new rule on made-up data with known answers."""

import copy
import csv
import io
import struct
import unittest
from unittest import mock
import urllib.error
import zlib

import numpy as np

from acr.common.hashing import lf_sha256
from acr.data.auxaudit import bpsd, jazzsamba, meters, played, remote
from acr.experiments.auxaudit import pitch_check, v3_common, v4_audit, v4_common, v4_data
from acr.experiments.auxaudit import v4_decide, v4_download, v4_meters
from acr.vocabulary import QUALITIES, encode

RATE = 22050
CFG = v4_common.load()


def chord_row(root="C", triad="maj", seventh="none", start=0.0, end=2.0, **on):
    row = dict(start_time=start, end_time=end, root=root, triad=triad, seventh=seventh)
    return row | {flag: str(flag in on) for flag in jazzsamba.FLAGS}


def table(rows, delimiter=","):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def midi_bytes(events, division=500):
    """events: [(tick, status, first, second)] at 120 beats a minute: 1000 ticks a second."""
    body, before = b"", 0
    for tick, *message in sorted(events, key=lambda e: e[0]):
        delta, before = tick - before, tick
        parts = [delta & 0x7F]
        while delta := delta >> 7:
            parts.insert(0, (delta & 0x7F) | 0x80)
        body += bytes(parts) + bytes(message)
    body += b"\x00\xff\x2f\x00"
    return (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, division)
        + b"MTrk"
        + struct.pack(">I", len(body))
        + body
    )


class JazzLabels(unittest.TestCase):
    def test_types_extensions_and_half_diminished(self):
        cases = {
            "C:maj": chord_row(),
            "C:7": chord_row(seventh="dom"),
            "C:maj7": chord_row(seventh="maj"),
            "Eb:min7": chord_row("Eb", "min", "min"),
            "C:minmaj7": chord_row(triad="min", seventh="maj"),
            "C:dim7": chord_row(triad="dim", seventh="dim"),
            "C:hdim7": chord_row(triad="dim", seventh="min", alt_b5=1),
            "C:maj6": chord_row(has_6=1),
            "C:min6": chord_row(triad="min", has_6=1),
            "C:sus4": chord_row(triad="sus", is_sus4=1),
            "N": chord_row(root="NA", triad="none", is_no_chord=1),
        }
        for label, row in cases.items():
            self.assertEqual(jazzsamba.chord(row), label)
        ignored = [
            chord_row(seventh="dom", has_9=1),
            chord_row(seventh="dom", has_13=1),
            chord_row(seventh="dom", alt_b5=1),
            chord_row(seventh="dom", alt_b9=1, has_9=1),
            chord_row(triad="dim", seventh="min", alt_b5=1, has_11=1),
            chord_row(triad="dim", seventh="min"),
            chord_row(has_6=1, has_9=1),
            chord_row(triad="sus", seventh="dom", is_sus4=1),
            chord_row(triad="power"),
        ]
        self.assertEqual({jazzsamba.chord(row) for row in ignored}, {"X"})
        with self.assertRaisesRegex(ValueError, "alt_b5"):
            jazzsamba.chord(dict(chord_row(), alt_b5="maybe"))
        with self.assertRaises((ValueError, KeyError)):
            jazzsamba.chord(chord_row("H"))

    def test_order_empty_chords_and_overlap(self):
        rows = [chord_row(start=2, end=4), chord_row("D", start=0, end=2)]
        rows.append(chord_row("G", start=4, end=4))
        found = jazzsamba.read_chords(table(rows))
        self.assertEqual(found, [(0, 2, "D:maj"), (2, 4, "C:maj")])
        rows.append(chord_row("A", start=3, end=5))
        with self.assertRaisesRegex(ValueError, "over each other"):
            jazzsamba.read_chords(table(rows))
        with self.assertRaisesRegex(ValueError, "columns missing"):
            jazzsamba.read_chords("a,b\n1,2\n")

    def test_a_chord_without_piano_is_ignored_and_never_called_no_chord(self):
        chords = [(0, 1, "C:maj"), (1, 2, "D:7"), (2, 3, "N"), (3, 4, "G:7")]
        notes = [(0.5, 0.9, 60, 50), (3.9, 4.5, 60, 50)]
        self.assertEqual(
            [label for *_, label in jazzsamba.silent_piano(chords, notes)],
            ["C:maj", "X", "N", "G:7"],
        )

    def test_sections(self):
        rows = [
            dict(start_time=0, end_time=5, is_head="True", is_solo="False", soloist="NA"),
            dict(start_time=5, end_time=9, is_head="False", is_solo="True", soloist="piano"),
            dict(start_time=9, end_time=12, is_head="False", is_solo="True", soloist="bass"),
        ]
        sections = jazzsamba.read_sections(table(rows))
        found = [jazzsamba.section_of(sections, t) for t in (1, 6, 10, 20)]
        self.assertEqual(found, ["tune", "piano solo", "solo", "other"])


class PianoMidi(unittest.TestCase):
    def test_pedal_strengths_and_repeated_keys(self):
        on, off, control = 0x90, 0x80, 0xB0
        data = midi_bytes(
            [
                (0, on, 60, 40),
                (500, off, 60, 0),
                (1000, control, 64, 127),
                (1100, on, 64, 70),
                (1200, off, 64, 0),
                (1300, on, 67, 71),
                (1400, off, 67, 0),
                (1500, on, 67, 72),  # struck again while the pedal holds it
                (3000, control, 64, 0),
                (3500, off, 67, 0),
            ]
        )
        self.assertEqual(
            jazzsamba.read_piano(data),
            [(0, 0.5, 60, 40), (1.1, 3.0, 64, 70), (1.3, 1.5, 67, 71), (1.5, 3.5, 67, 72)],
        )

    def test_the_tempo_of_the_file_counts_when_faster_and_when_slower(self):
        for tempo, seconds in ((250_000, 0.5), (1_000_000, 2.0)):
            change = (0xFF, 0x51, 3, *tempo.to_bytes(3, "big"))
            data = midi_bytes([(0, *change), (1000, 0x90, 60, 40), (2000, 0x80, 60, 0)])
            self.assertEqual(jazzsamba.read_piano(data), [(seconds, 2 * seconds, 60, 40)])

    def test_broken_files_are_refused(self):
        good = midi_bytes([(0, 0x90, 60, 40), (500, 0x80, 60, 0)])
        for data in (b"RIFF" + good, good[:-6], good[:30], good.replace(b"MTrk", b"XXXX")):
            with self.assertRaises(ValueError):
                jazzsamba.read_piano(data)
        with self.assertRaisesRegex(ValueError, "no notes"):
            jazzsamba.read_piano(midi_bytes([(0, 0xB0, 64, 0)]))


class BeethovenLabels(unittest.TestCase):
    def test_chords_notes_and_measures(self):
        rows = [
            dict(start="000.500", end="001.000", shorthand="C:7/E"),
            dict(start="001.000", end="002.000", shorthand="F:(bb3, b5)"),
            dict(start="002.000", end="003.000", shorthand="Bb:min"),
        ]
        chords = bpsd.read_chords(table(rows, ";"))
        self.assertEqual([c[2] for c in chords], ["C:7", "X", "Bb:min"])
        self.assertEqual(chords[0][:2], (0.5, 1.0))
        with self.assertRaisesRegex(ValueError, "not in order"):
            bpsd.read_chords(table(rows[::-1], ";"))
        notes = [dict(start=1, end=2, pitch=60), dict(start=0, end=2, pitch="064.000")]
        self.assertEqual(bpsd.read_notes(table(notes, ";")), [(0, 2, 64), (1, 2, 60)])
        with self.assertRaisesRegex(ValueError, "not a pitch"):
            bpsd.read_notes(table([dict(start=1, end=2, pitch=60.5)], ";"))
        measures = [dict(time=t, measure=m) for t, m in ((1, 321), (3, 322), (5.5, 323))]
        found = bpsd.read_measures(table(measures, ";"))
        self.assertEqual(bpsd.measure_span(found, 322), (3, 5.5))
        with self.assertRaisesRegex(ValueError, "not listed"):
            bpsd.measure_span(found, 323)

    def test_silence_lies_after_the_copied_passage_and_is_read_from_the_audio(self):
        rows = [
            dict(modification="copy", start=1, end=4, insert_point=1, silence_duration=""),
            dict(modification="silence", start="", end="", insert_point=1, silence_duration=0.5),
        ]
        silences, copied = bpsd.read_changes(table(rows, ";"))
        self.assertEqual((silences, copied), ([(4.0, 0.5)], 3.0))
        samples = np.full((RATE * 6, 1), 0.1)
        samples[RATE * 4 : RATE * 4 + 11025] = 0
        samples[:1000] = 0  # silence elsewhere does not count
        self.assertEqual(bpsd.zero_run(samples, RATE, 4.0), (4.0, 4.5))
        self.assertIsNone(bpsd.zero_run(samples, RATE, 2.0))
        chords = [(0, 4.2, "C:maj"), (4.2, 6, "G:7")]
        self.assertEqual(
            bpsd.without(chords, [(4.0, 4.5)]),
            [(0, 4.0, "C:maj"), (4.0, 4.2, "X"), (4.2, 4.5, "X"), (4.5, 6, "G:7")],
        )

    def test_the_locked_exceptions_become_ignored_time(self):
        data = v4_data.Bpsd(CFG, verify=False)
        texts = {
            "chord": table([dict(start=0, end=10, shorthand="C:maj")], ";"),
            "measure": table([dict(time=6, measure=322), dict(time=8, measure=323)], ";"),
            "modifications": table(
                [
                    dict(
                        modification="silence", start="", end="", insert_point=2, silence_duration=1
                    )
                ],
                ";",
            ),
        }
        with mock.patch.object(v4_data.Bpsd, "text", lambda self, rid, folder: texts[folder]):
            for name, ignored in (("Op002No3-01_FJ62", 3.0), ("Op013-01_FG58", 0.0)):
                chords = data.chords("Beethoven_" + name)
                self.assertEqual(sum(b - a for a, b, label in chords if label == "X"), ignored)
            # The longer of the two readings of the silence counts.
            facts = dict(zero_runs=[(2.0, 3.5)])
            chords = data.chords("Beethoven_Op002No3-01_FJ62", facts=facts)
            self.assertEqual(sum(b - a for a, b, label in chords if label == "X"), 3.5)


def vector(**tones):
    result = np.zeros(12)
    for name, value in tones.items():
        result[int(name[1:])] = value
    return result


class NotesRule(unittest.TestCase):
    def test_third_and_seventh(self):
        seven = vector(n0=9, n4=10, n10=5)
        self.assertTrue(played.third_right(seven, "7") and played.seventh_right(seven, "7"))
        self.assertFalse(played.seventh_right(seven, "maj7"))
        # Exactly half of the third is enough; less is not, and a tie of the sevenths is not.
        self.assertFalse(played.seventh_right(vector(n4=10, n10=4.9), "7"))
        self.assertFalse(played.seventh_right(vector(n4=10, n10=6, n11=6), "7"))
        self.assertFalse(played.third_right(vector(n3=5, n4=5), "min"))
        self.assertTrue(played.seventh_right(vector(n3=10, n10=5, n11=1), "min7"))

    def test_segments_with_fewer_than_three_notes_are_not_judged(self):
        grid = np.zeros((200, 12), dtype=bool)
        grid[:100, [0, 4]] = True
        grid[100:, [2, 6, 9, 0]] = True
        step = played.STEP
        segments = [(0, 100 * step, encode("C:maj")), (100 * step, 200 * step, encode("D:7"))]
        found = played.pool([played.tally(played.note_vectors(grid, segments))])
        self.assertEqual(found["maj", "time"]["share"], 0)
        self.assertNotIn(("maj", "third"), found)
        self.assertEqual(found["7", "third"]["share"], 1)
        self.assertEqual(found["7", "seventh"]["share"], 1)
        self.assertEqual(found["7", "claimed as maj7"]["share"], 0)
        self.assertEqual(found["7", "third flipped"]["share"], 0)

    def test_false_claims_of_plain_triads(self):
        grid = np.zeros((100, 12), dtype=bool)
        grid[:, [0, 4, 7]] = True
        grid[:60, 10] = True
        label = [(0, 100 * played.STEP, encode("C:maj"))]
        found = played.tally(played.note_vectors(grid, label))
        self.assertGreater(found["maj", "claimed as 7"][1], 0)
        self.assertEqual(found["maj", "claimed as maj7"][1], 0)

    def test_recordings_of_one_piece_share_one_weight(self):
        a, b = {("7", "third"): [10, 10]}, {("7", "third"): [10, 0]}
        alone = played.pool([a, a, a, b])["7", "third"]
        by_piece = played.pool([a, a, a, b], ["x", "x", "x", "y"])["7", "third"]
        self.assertEqual((alone["share"], alone["pieces"]), (0.75, 4))
        self.assertAlmostEqual(by_piece["share"], 0.5)
        self.assertEqual(by_piece["pieces"], 2)

    def test_chord_track_and_note_grid(self):
        chords = [(0, 2, p, 0, 1) for p in (60, 64, 67)] + [(0, 0.001, 50, 0, 1)]
        melody = [(0, 4, 72, 0, 0)]
        grid = played.chord_track(chords + melody, 100)
        self.assertEqual(set(np.flatnonzero(grid.any(axis=0))), {0, 2, 4, 7})
        self.assertEqual(grid[:, 2].sum(), 1)

    def test_verdicts_per_type(self):
        rules, sound = CFG["parts"]["F"], CFG["v3"]["parts"]["F"]["sound"]

        def found(third, seventh, judged=0.9, pieces=20, flipped=0.0):
            entry = lambda share: dict(share=share, seconds=1.0, pieces=pieces)  # noqa: E731
            return {
                ("7", "time"): entry(judged),
                ("7", "third"): entry(third),
                ("7", "seventh"): entry(seventh),
                ("7", "third flipped"): entry(flipped),
                ("7", "claimed as maj7"): entry(0.1),
            }

        def seven(*arguments, heard=None, blind=(), **more):
            heard = heard or {}
            return v4_audit.type_verdicts(found(*arguments, **more), heard, blind, rules, sound)[0][
                "7"
            ]

        self.assertTrue(seven(0.7, 0.7)["kept"])
        self.assertEqual(seven(0.9, 0.6)["seventh_by_notes"], "inconclusive")
        self.assertFalse(seven(0.9, 0.6)["kept"] or seven(0.9, 0.6)["failed"])
        self.assertTrue(seven(0.9, 0.5)["failed"])
        self.assertTrue(seven(0.5, 0.9)["failed"])
        self.assertFalse(seven(0.9, 0.9, judged=0.49)["kept"])
        self.assertFalse(seven(0.9, 0.9, pieces=14)["kept"])
        # A false label that is confirmed too often makes the check worthless.
        spoiled = seven(0.9, 0.9, flipped=0.51)
        self.assertEqual((spoiled["third"], spoiled["kept"]), ("inconclusive", False))
        # BPSD: one meter passes and none fails.
        good = {"7": dict(songs=30, separation=0.9, interval=[0.8, 0.95])}
        bad = {"7": dict(songs=30, separation=0.4, interval=[0.3, 0.5])}
        self.assertTrue(seven(0.9, 0.6, heard=good)["kept"])
        self.assertFalse(seven(0.9, 0.9, heard=bad)["kept"])
        self.assertTrue(seven(0.9, 0.9, heard=bad)["failed"])
        self.assertFalse(seven(0.9, 0.6, heard=good, blind=("7",))["kept"])


def song(labels, seconds=2.0, late=0.0, shift=0):
    """(times, chroma from A, label frames) of clean chords; the sound may be higher or late."""
    frames = int(len(labels) * seconds / played.STEP)
    times = np.arange(frames) * played.STEP
    index = np.minimum((times / seconds).astype(int), len(labels) - 1)
    ids = np.array([encode(label) for label in labels])
    heard = ids[np.clip(((times - late) / seconds).astype(int), 0, len(labels) - 1)]
    sound = np.array([[pc in played.chord_set(label) for pc in range(12)] for label in heard])
    x = np.roll(sound.astype(float), shift + 3, axis=1)
    return times, np.c_[x, x], ids[index]


CYCLE = ["C:maj", "A:min", "F:maj7", "G:7", "E:min7", "D:7"] * 4


class WholeRecording(unittest.TestCase):
    def test_own_pitch_with_a_moved_group(self):
        times, x, y = song(CYCLE)
        chroma = meters.shape(x)
        self.assertEqual(played.own_pitch(times, chroma, y, 0.0), 0)
        for shift in (1, 5, 11):
            times, x, y = song(CYCLE, shift=shift)
            self.assertEqual(played.own_pitch(times, meters.shape(x), y, 0.0), shift)
        # The sound comes 0.4 s late: the labels fit after the same move.
        times, x, y = song(CYCLE, late=0.4)
        found = meters.timing(times, meters.shape(x), y, 1)
        self.assertAlmostEqual(found["offset"], 0.4, delta=0.03)
        self.assertEqual(played.own_pitch(times, meters.shape(x), y, found["offset"]), 0)
        self.assertIsNone(played.own_pitch(times, meters.shape(x), np.zeros(len(y), int), 0.0))

    def test_notes_against_the_sound(self):
        notes = [
            (2 * i + j * 0.3, 2 * i + 1.9, 60 + (pc + j) % 12, 40 + j)
            for i, label in enumerate(CYCLE)
            for j, pc in enumerate(sorted(played.chord_set(encode(label))))
        ]
        grid = played.note_grid(notes, 1000)
        sound = grid[:, (np.arange(24) + 9) % 12].astype(float)  # from A, twice
        rules = CFG["parts"]["C"]
        seconds, shift = played.notes_fit(grid, meters.shape(sound))
        self.assertEqual((round(seconds, 2), shift), (0.0, 0))
        self.assertEqual(v4_audit.midi_reasons(10, seconds, shift, rules), [])
        late = np.r_[np.zeros((5, 24)), sound[:-5]]
        seconds, shift = played.notes_fit(grid, meters.shape(late))
        self.assertAlmostEqual(seconds, 5 * played.STEP, delta=0.03)
        self.assertIn("time", v4_audit.midi_reasons(10, seconds, shift, rules)[0])
        high = np.c_[np.roll(sound[:, :12], 2, axis=1), np.roll(sound[:, 12:], 2, axis=1)]
        self.assertEqual(played.notes_fit(grid, meters.shape(high))[1], 2)
        self.assertEqual(len(v4_audit.midi_reasons(9, None, None, rules)), 3)

    def test_strict_grid_is_told_from_free_playing(self):
        bars = np.arange(0, 41, 2.0)
        strict = played.off_grid(np.arange(0, 40, 0.125), bars)
        free = played.off_grid(np.random.default_rng(0).uniform(0, 40, 3000), bars)
        self.assertEqual(strict["on_grid"], 1.0)
        self.assertAlmostEqual(free["on_grid"], free["chance"], delta=0.03)

    def test_tuning_per_third(self):
        def tones(cents):
            time = np.arange(6 * RATE) / RATE
            return sum(
                np.sin(2 * np.pi * f * 2 ** (cents / 1200) * time) for f in (220, 277.18, 329.63)
            )

        rules = CFG["parts"]["C"]
        for cents in ((0, 0, 0), (20, 20, 20), (-40, -40, -40), (0, 0, 40)):
            samples = np.concatenate([tones(c) for c in cents])
            whole, thirds = played.tuning_by_thirds(samples, RATE)
            for found, put_in in zip(thirds, cents):
                self.assertLessEqual(played.apart(found, put_in), 5)
            reason = played.tuning_reason(whole, thirds, rules)
            wanted = {(-40,) * 3: "tuning", (0, 0, 40): "tuning changes"}.get(cents)
            self.assertEqual(reason, wanted)
        self.assertEqual(played.apart(49, -49), 2)
        self.assertIsNone(played.tuning_reason(32, [32, 45, 25], rules))
        self.assertEqual(played.tuning_reason(0, [0, 13, -13], rules), "tuning changes")

    def test_the_stretch_ends_half_a_second_late_in_every_recording(self):
        for labels in (CYCLE, CYCLE * 4):
            times, x, y = song(labels)
            moved = played.timing_errors(times, y, 0.5)
            self.assertNotIn("stretch 0.2%", moved)
            last = lambda v: times[np.flatnonzero(np.diff(v))[-1]]  # noqa: E731
            late = last(moved["stretch 0.5 s"]) - last(y)
            self.assertAlmostEqual(late, 0.5, delta=0.06)
        found = meters.timing(times, meters.shape(x), moved["stretch 0.5 s"], 5)
        self.assertFalse(meters.within(found, 0.0, dict(offset=0.1, drift=0.15))[1])


class GroupMove(unittest.TestCase):
    def test_range_move_and_refusal(self):
        rules = CFG["parts"]["D"]
        move = lambda *a: v4_audit.group_move(*a[:2], rules, a[2])  # noqa: E731
        for median in (-0.161, -0.05, 0.002):
            self.assertEqual(move(median, None, True), ("in range", 0.0))
        # The labels are 0.22 s too late; the notes say 0.20 s.
        state, seconds = move(-0.300, -0.249, True)
        self.assertEqual((state, round(seconds, 3)), ("moved", -0.220))
        self.assertIsNone(move(-0.300, -0.049, True)[1])  # the notes ask for no move
        self.assertIsNone(move(-0.300, None, True)[1])  # no valid timing by notes
        self.assertIsNone(move(-0.300, -0.249, False)[1])  # BPSD
        self.assertIsNone(move(0.010, -0.049, False)[1])
        self.assertEqual(move(None, None, True), ("no offset", None))
        self.assertFalse(CFG["datasets"]["bpsd"]["group_may_move"])


class PitchRules(unittest.TestCase):
    def test_p1_limits(self):
        jazz, classical = (CFG["datasets"][d]["P1"] for d in ("jazzsamba", "bpsd"))
        found = [v4_audit.share_verdict(v, jazz) for v in (0.7, 0.69, 0.51, 0.5, None)]
        self.assertEqual(found, ["pass", "undecided", "undecided", "fail", "undecided"])
        found = [v4_audit.share_verdict(v, classical) for v in (0.8, 0.79)]
        self.assertEqual(found, ["pass", "fail"])

    def test_scoring_and_wrong_labels(self):
        segments = []
        for name, shift in (("a", 0), ("b", 3), ("c", 7)):
            grid = np.zeros((600, 12), dtype=bool)
            labels = [encode(f"{r}:{q}") for r, q in (("C", "maj"), ("F", "7"), ("G", "maj"))]
            spans = []
            for i, label in enumerate(labels):
                root, quality = divmod(label - 1, 14)
                label = (root + shift) % 12 * 14 + quality + 1
                grid[i * 200 : (i + 1) * 200, list(played.chord_set(label))] = True
                spans.append((i * 200 * played.STEP, (i + 1) * 200 * played.STEP, label))
            segments += played.note_segments(name, played.note_vectors(grid, spans))
        self.assertEqual(len(segments), 9)
        self.assertEqual(v4_meters.wins(segments), 1.0)
        shares, without = v4_meters.wrong_wins(segments, [1, 2])
        self.assertEqual((max(shares), without), (0.0, 0))
        alone = [s for s in segments if s["file"] == "a"]
        self.assertEqual(v4_meters.drawable(alone), [])

    def test_chroma_scoring_equals_v3(self):
        from acr.experiments.auxaudit.v3_audit import chroma_wins

        rng = np.random.default_rng(0)
        _, x, y = song(CYCLE)
        x = x + rng.uniform(0, 1.3, x.shape)
        rows = pitch_check.scored_rows(played.chroma_segments("a", x[::2], y[::2], 0.0929))
        self.assertEqual(
            (len(rows), sum(r["win"] for r in rows)), chroma_wins(x[::2], y[::2], 0.0929)
        )

    def test_part_b_limits(self):
        rules = CFG["parts"]["B"]
        good = {(q, c): 0.9 for q in played.THIRD for c in ("third", "seventh")}
        good |= {(q, "third flipped"): 0.1 for q in played.THIRD}
        good |= {(q, "claimed as " + c): 0.5 for q, cs in played.FALSE.items() for c in cs}
        tests = v4_meters.notes_tests(dict(odd=good, even=good), rules)
        self.assertTrue(all(t["holds"] for t in tests))
        self.assertEqual(
            {t["needed_for"] for t in tests},
            {"notes: third", "notes: 7", "notes: min7", "notes: maj7"},
        )
        spoiled = good | {("min", "claimed as min7"): 0.51}
        tests = v4_meters.notes_tests(dict(odd=good, even=spoiled), rules)
        self.assertEqual({t["needed_for"] for t in tests if not t["holds"]}, {"notes: min7"})


def facts(recordings=74, per_piece=1, seconds=300.0, **changes):
    """A dataset without any fault; every recording holds five minutes, a fifth per type."""
    names = [f"{i // per_piece:03d}_{i % per_piece}" for i in range(recordings)]
    share = dict.fromkeys(("N", *QUALITIES), 0.0)
    share |= dict.fromkeys(("maj", "min", "7", "min7", "maj7"), seconds / 5)
    good = dict(kept=True, failed=False, third="pass")
    result = dict(
        stopped=[],
        results=dict.fromkeys(names, "ok"),
        seconds=dict.fromkeys(names, share),
        pieces={name: name[:3] for name in names},
        types={q: dict(good) for q in played.THIRD},
        checks={"meter 'a'": True, "control K1": True},
        P1="pass",
        P2=True,
    )
    return result | changes


def spoil(found, result, count):
    names = list(found["results"])[:count]
    return found | dict(results=found["results"] | dict.fromkeys(names, result))


def types(**changes):
    found = facts()["types"]
    states = dict(
        fail=dict(kept=False, failed=True, third="pass"),
        open=dict(kept=False, failed=False, third="pass"),
        third=dict(kept=False, failed=True, third="fail"),
    )
    return found | {q.strip("_"): states[state] for q, state in changes.items()}


class Outcome(unittest.TestCase):
    def outcome(self, found, dataset="jazzsamba"):
        spec = CFG["datasets"][dataset]
        return v4_decide.decide(found, spec["main_types"], spec["minimum"])

    def test_every_row_of_the_table(self):
        cases = [
            ("ADMIT", facts()),
            ("ADMIT", facts(types=types(min="open"))),  # not a main type
            ("ADMIT-WITH-MASK", facts(types=types(maj7="open"))),
            ("ADMIT-WITH-MASK", facts(types=types(maj7="fail"))),
            ("INVALID", dict(stopped=["part C: size"], results={})),
            ("INCONCLUSIVE", facts(checks={"control K1": False})),
            ("INCONCLUSIVE", facts(P1="undecided")),
            ("INCONCLUSIVE", spoil(facts(), "INCONCLUSIVE", 40)),
            ("INCONCLUSIVE", facts(types=types(_7="open", maj7="open"))),
            ("REJECT", facts(P1="fail")),
            ("REJECT", facts(P2=False)),
            ("REJECT", facts(types=types(maj7="third"))),
            ("REJECT", facts(types=types(_7="fail", maj7="fail"))),
            ("REJECT", spoil(facts(), "REJECT", 40)),
        ]
        for wanted, found in cases:
            self.assertEqual(self.outcome(found)["outcome"], wanted, self.outcome(found))

    def test_the_first_match_wins(self):
        both = facts(P1="fail", checks={"control K2": False})
        self.assertEqual(self.outcome(both)["outcome"], "INCONCLUSIVE")
        self.assertEqual(self.outcome(both | dict(stopped=["pin"]))["outcome"], "INVALID")
        masked = facts(P2=False, types=types(maj7="open"))
        self.assertEqual(self.outcome(masked)["outcome"], "REJECT")

    def test_minimum_missed_for_both_kinds_of_reason(self):
        # 40 songs are rejected, so the undecided ones cannot save the minimum.
        found = spoil(spoil(facts(), "INCONCLUSIVE", 45), "REJECT", 40)
        self.assertEqual(self.outcome(found)["outcome"], "REJECT")

    def test_works_are_counted_once(self):
        found = facts(127, per_piece=4, seconds=500.0)
        left = self.outcome(found, "bpsd")["left"]
        self.assertEqual(left["pieces"], 32)
        self.assertAlmostEqual(left["labelled_hours"], 32 * 500 / 3600)
        self.assertAlmostEqual(left["sevenths_hours"], 32 * 100 / 3600)
        self.assertEqual(self.outcome(found, "bpsd")["outcome"], "ADMIT")
        # One good recording per work is enough; its own length counts, not a quarter of it.
        one = found | dict(
            results={n: "ok" if n.endswith("0") else "REJECT" for n in found["results"]}
        )
        self.assertEqual(self.outcome(one, "bpsd")["left"], left)

    def test_bpsd_without_its_only_main_type(self):
        found = facts(127, per_piece=4, seconds=500.0)
        for state, wanted in (("open", "INCONCLUSIVE"), ("fail", "REJECT")):
            changed = found | dict(types=types(_7=state))
            self.assertEqual(self.outcome(changed, "bpsd")["outcome"], wanted)

    def test_results_come_from_the_first_part_that_stops_a_recording(self):
        row = lambda result: dict(result=result)  # noqa: E731
        tables = dict(
            C=dict(a=row("ok"), b=row("REJECT"), c=row("ok"), d=row("ok")),
            D=dict(a=row("ok"), c=row("INCONCLUSIVE"), d=row("ok")),
            E=dict(a=row("ok"), d=row("REJECT")),
        )
        self.assertEqual(
            v4_decide.recording_results(tables),
            dict(a="ok", b="REJECT", c="INCONCLUSIVE", d="REJECT"),
        )
        del tables["E"]["d"]
        with self.assertRaisesRegex(ValueError, "missing in part E"):
            v4_decide.recording_results(tables)


def packed(name, content, method=8, flags=0, extra=b""):
    """(local header with data, pin) of one ZIP member."""
    squeeze = zlib.compressobj(9, zlib.DEFLATED, -15)
    data = squeeze.compress(content) + squeeze.flush() if method else content
    letters = name.encode()
    crc = zlib.crc32(content)
    raw = remote.HEADER.pack(
        b"PK\3\4", 20, flags, method, 0, 0, crc, len(data), len(content), len(letters), len(extra)
    )
    pin = dict(name=name, size=len(content), packed=len(data), crc=crc, type=method)
    return raw + letters + extra + data, pin


class Answer(io.BytesIO):
    """An HTTP answer that may break off early."""

    def __init__(self, content, status=206, place=""):
        super().__init__(content)
        self.status, self.headers = status, {"Content-Range": place}


class Download(unittest.TestCase):
    RULES = CFG["parts"]["download"]["http"]

    def test_members_are_checked_against_their_pins(self):
        for method in (0, 8):
            raw, pin = packed("a/b.csv", b"chord" * 100, method, extra=b"1234")
            self.assertEqual(remote.unpack(raw + b"next", pin), b"chord" * 100)
            cases = [
                (raw, dict(pin, crc=1), "CRC"),
                (raw, dict(pin, size=499), "CRC"),
                (raw, dict(pin, name="a/c.csv"), "another member"),
                (raw[:-1], pin, "incomplete"),
                (raw, dict(pin, type=8 - method), "packed in another way"),
                (b"\0" * 60, pin, "another member"),
                (raw[:20], pin, "no local header"),
            ]
            for content, wrong, message in cases:
                with self.assertRaisesRegex(remote.Broken, message):
                    remote.unpack(content, wrong)
        with self.assertRaisesRegex(remote.Broken, "encrypted"):
            remote.unpack(*packed("a", b"x", flags=1))
        for name in ("../a", "/a", "C:/a", "a\\b"):
            with self.assertRaises(remote.Broken):
                remote.unpack(*packed(name, b"x"))

    def fetch(self, answers, path, **options):
        """`fetch` of bytes 100 to 110 on a list of answers or errors: (what was asked, waits)."""
        asked, waits = [], []

        def opened(url, headers, timeout):
            asked.append(headers["Range"])
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with mock.patch.object(remote, "opened", opened):
            remote.fetch("http://x", path, 100, 110, self.RULES, sleep=waits.append, **options)
        return asked, waits

    def test_a_broken_line_is_continued_where_it_stopped(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.part"
            answers = [
                Answer(b"0123", place="bytes 100-109/500"),
                urllib.error.HTTPError("x", 429, "busy", {"Retry-After": "7"}, None),
                Answer(b"456789", place="bytes 104-109/500"),
            ]
            asked, waits = self.fetch(answers, path, total=500)
            self.assertEqual(path.read_bytes(), b"0123456789")
            self.assertEqual(asked, ["bytes=100-109", "bytes=104-109", "bytes=104-109"])
            self.assertEqual(waits, [2, 7])
            self.assertEqual(self.fetch([], path), ([], []))  # finished: nothing is asked

            path.unlink()
            for answer, message in (
                (Answer(b"0" * 10, 200), "got 200"),
                (Answer(b"0" * 10, place="bytes 0-9/500"), "asked for"),
                (Answer(b"0" * 10, place="bytes 100-109/499"), "another size"),
                (urllib.error.HTTPError("x", 404, "gone", {}, None), "404"),
            ):
                with self.assertRaisesRegex(remote.Broken, message):
                    self.fetch([answer], path, total=500)
                self.assertFalse(path.exists())
            failing = [urllib.error.URLError("no line")] * self.RULES["attempts"]
            with self.assertRaisesRegex(remote.Broken, "no answer after 8"):
                self.fetch(failing, path)
            path.write_bytes(b"0" * 11)
            with self.assertRaisesRegex(remote.Broken, "longer"):
                self.fetch([], path)

    def test_only_the_wanted_neighbours_share_a_request(self):
        pins = [dict(at=a, until=b) for a, b in ((50, 60), (0, 10), (10, 30))]
        found = [(start, stop, len(group)) for start, stop, group in remote.runs(pins)]
        self.assertEqual(found, [(0, 30, 2), (50, 60, 1)])

    def test_requests_carry_no_project_name(self):
        seen = []
        with mock.patch.object(remote.urllib.request, "urlopen", lambda r, timeout: seen.append(r)):
            remote.opened("https://zenodo.org/x", {"Range": "bytes=0-1"}, 5)
        self.assertEqual(
            dict(seen[0].header_items()), {"User-agent": "dataset-survey", "Range": "bytes=0-1"}
        )

    def test_an_unknown_record_is_refused(self):
        address = CFG["parts"]["download"]["records"] + "25488518"
        entry = dict(key="a.zip", size=5, checksum="md5:1", links=dict(self=address + "/files/a"))
        for change in (dict(checksum="sha1:1"), dict(links=dict(self="https://other.org/a"))):
            record = dict(files=[entry | change])
            with mock.patch.object(remote, "read_json", return_value=record):
                with self.assertRaisesRegex(v3_common.Stopped, "unknown way"):
                    v4_download.zenodo_record(CFG, "bpsd")


class Protected(unittest.TestCase):
    def test_left_out_songs_are_in_no_list(self):
        pins = [pin for d in v4_common.DATASETS for pin in v4_common.members(CFG, d)]
        self.assertFalse([p["name"] for p in pins if v4_data.left_out(CFG, p["name"])])
        for word in ("almost_like", "autumn_leaves", "alternate", "Op057-01_FJ62", "drums"):
            self.assertFalse([p["name"] for p in pins if word in p["name"]])
        jazz, classical = (
            v4_data.open_dataset(CFG, name, verify=False) for name in v4_common.DATASETS
        )
        self.assertEqual((len(jazz.ids), len(classical.ids)), (74, 127))
        self.assertEqual(len({classical.piece(rid) for rid in classical.ids}), 32)
        groups = [jazz.group(sid) for sid in jazz.ids]
        self.assertEqual((groups.count("together"), groups.count("overdubbed")), (25, 49))

    def test_a_list_with_a_left_out_or_unsafe_file_is_refused(self):
        real = v4_common.members

        def extended(name):
            return lambda cfg, dataset: [
                *real(cfg, dataset),
                dict(name=name, size=1, crc=1, packed=1, type=0, at=0, until=1),
            ]

        song_name = "sync/songs/50-almost_like_being_in_love/preferred/mixture.flac"
        for dataset, name in (
            ("jazzsamba", song_name),
            ("jazzsamba", "async/songs/06-autumn_leaves/preferred/piano.mid"),
            ("jazzsamba", "sync/songs/../x/preferred/piano.mid"),
            ("bpsd", "Beethoven_Piano_Sonata_Dataset_v3/1_Audio/Beethoven_Op057-01_FJ62.wav"),
            ("bpsd", "../x.csv"),
        ):
            with mock.patch.object(v4_common, "members", extended(name)):
                with self.assertRaises(ValueError):
                    v4_data.open_dataset(CFG, dataset, verify=False)

    def test_sealed_trusted_songs_are_refused(self):
        for corpus in ("swd", "guitarset"):
            songs = v3_common.TrainSongs(CFG["v3"], corpus)
            self.assertFalse(
                [rid for rid in songs.ids if corpus == "guitarset" and rid[:2] == "04"]
            )
            with self.assertRaisesRegex(ValueError, "Not a training recording"):
                songs["04_BN1-129-Eb_comp"]
        with self.assertRaisesRegex(ValueError, "protected"):
            v4_meters.tuning_task((["x.zip", "04_Rock1-90-C#_comp_mic.wav"], [20]))

    def test_config_repeats_the_locked_numbers(self):
        self.assertEqual(
            CFG["locked"]["protocol_notes"][0]["sha256"],
            "3a03dd49f2f6bd424b803a48e73266811f0af9e20e37437f5be36778ec5bfa3b",
        )
        jazz, classical = (CFG["datasets"][d] for d in v4_common.DATASETS)
        self.assertEqual(
            list(jazz["minimum"].values()) + list(classical["minimum"].values()),
            [40, 3.0, 0.9, 2, 24, 2.5, 0.5, 1],
        )
        self.assertEqual((jazz["P2_maximum"], classical["P2_maximum"]), (4, 6))
        self.assertEqual(classical["bytes"], 2120561609)
        self.assertEqual(CFG["compute"]["cap_seconds"], 4 * 3600)
        self.assertEqual(CFG["members"]["sha256_lf"], lf_sha256(CFG["members"]["path"]))

    def test_a_changed_member_list_is_refused(self):
        cfg = copy.deepcopy(CFG)
        cfg["members"]["sha256_lf"] = "0"
        with self.assertRaisesRegex(ValueError, "differs from its pin"):
            v4_common.members(cfg, "bpsd")


if __name__ == "__main__":
    unittest.main()
