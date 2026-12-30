"""F-POP-v1 labels: the table of 5.1, both readers, and the played-note check of 5.4."""

from fractions import Fraction
import unittest

import numpy as np

from acr.data.auxaudit import played
from acr.data.clip_cache import IGNORE
from acr.experiments.f_pop import labels, relabel, render, song
from acr.vocabulary import encode

PPQ = 480
NAMES = "C C# D D# E F F# G G# A A# B".split()


def varlen_track(name, events):
    """One track with its name first. events: [(tick, message bytes)]."""
    title = b"\xff\x03" + bytes([len(name)]) + name.encode()
    return render._track([(0, title), *events])


def notes(channel, keys):
    """Messages of [(start, end, pitch[, velocity])]; a key that ends goes before one that starts."""
    result = []
    for start, end, pitch, *velocity in keys:
        result.append((start, 1, bytes([0x90 | channel, pitch, *(velocity or [80])])))
        result.append((end, 0, bytes([0x80 | channel, pitch, 0])))
    return [(tick, message) for tick, _, message in sorted(result)]


def pedal(channel, tick, value, controller=64):
    return tick, bytes([0xB0 | channel, controller, value])


def midi(
    melody=(),
    bridge=(),
    piano=(),
    chords=(),
    markers=(),
    meters=((0, 4, 4),),
    extra=(),
    tempos=1,
    ppq=PPQ,
    own=600_000,
):
    """A file as in POP909-CL. The four parts are lists of keys; `extra`: {track number: events}."""
    head = [(0, b"\xff\x51\x03" + own.to_bytes(3, "big"))] * tempos
    head += [
        (t, bytes([0xFF, 0x58, 4, top, low.bit_length() - 1, 24, 8])) for t, top, low in meters
    ]
    head += [(t, b"\xff\x06" + bytes([len(m)]) + m.encode()) for t, m in markers]
    tracks = [varlen_track("TEST", head)]
    for channel, (name, keys) in enumerate(zip(song.TRACKS, (melody, bridge, piano, chords))):
        events = notes(channel, keys) + list(dict(extra).get(name, ()))
        tracks.append(varlen_track(name, sorted(events, key=lambda e: e[0])))
    header = b"MThd" + (6).to_bytes(4, "big") + b"\0\1\0\5" + ppq.to_bytes(2, "big")
    return header + b"".join(tracks)


def chord(start, end, pitches):
    return [(start, end, pitch) for pitch in pitches]


def labelled(raw):
    return [(a, b, labels.written(y), why) for a, b, y, why in labels.segments(song.read(raw))]


class Table(unittest.TestCase):
    def test_every_template_root_and_bass(self):
        made = labels.hand_made()
        self.assertGreaterEqual(len(made), 12 * 40)
        for pitches, answer in made:
            self.assertEqual(
                labels.name({p % 12 for p in pitches}, pitches[0] % 12)[0], answer, pitches
            )

    def test_answers_agree_with_the_vocabulary(self):
        cases = {
            (0, 4, 7): "C:maj", (4, 7, 0): "C:maj", (7, 0, 5): "X", (0, 5, 7): "C:sus4",
            (5, 0, 7): "F:sus2", (3, 0, 7, 10): "X", (0, 3, 7, 10): "C:min7",
            (7, 0, 3, 10): "C:min7", (3, 0, 6, 10): "X", (6, 0, 3, 10): "C:hdim7",
            (4, 0, 8): "E:aug", (3, 0, 6, 9): "D#:dim7", (0, 4, 8, 10): "X",
            (11, 0, 4, 7): "C:maj7", (11, 0, 3, 7): "C:minmaj7", (0, 2, 4, 7): "X", (0, 7): "X",
        }  # fmt: skip
        for (bass, *others), text in cases.items():
            found, reason = labels.name({bass, *others}, bass)
            self.assertEqual(found, IGNORE if text == "X" else encode(text))
            self.assertEqual(bool(reason), text == "X")

    def test_reasons(self):
        self.assertEqual(labels.name({0, 7}, 0)[1], labels.FEW)
        self.assertEqual(labels.name({0, 5, 7}, 7)[1], labels.SUS_FIFTH)
        self.assertEqual(labels.name({0, 3, 7, 10}, 3)[1], labels.SIXTH)
        self.assertEqual(labels.name({0, 1, 2}, 0)[1], labels.UNKNOWN)


class Segments(unittest.TestCase):
    def test_group_ends_with_its_last_note_or_the_next_group(self):
        raw = midi(chords=[(0, 400, 60), (0, 480, 64), (0, 300, 67), (960, 2000, 60), (960, 1920, 63),
                           (960, 1920, 67), (1440, 1920, 62), (1440, 1920, 65), (1440, 1920, 69)],
                   piano=[(480, 700, 50)], melody=[(0, 2400, 72)])  # fmt: skip
        self.assertEqual(
            labelled(raw),
            [
                (0, 480, "C:maj", ""),
                (480, 700, "X", labels.UNCHORDED),
                (700, 960, "N", ""),  # only the melody sounds
                (960, 1440, "C:min", ""),
                (1440, 1920, "D:min", ""),
                (1920, 2400, "N", ""),
            ],
        )

    def test_pedal_keeps_a_note_sounding(self):
        piano = {"PIANO": [pedal(2, 100, 100), pedal(2, 800, 0)]}
        raw = midi(piano=[(0, 200, 50)], melody=[(0, 1000, 72)], extra=piano)
        self.assertEqual(labelled(raw), [(0, 800, "X", labels.UNCHORDED), (800, 1000, "N", "")])

    def test_sus_needs_its_root_in_the_piano_bass(self):
        sus = chord(0, 960, (48, 53, 55))
        for piano, text in (
            ([(0, 600, 36), (600, 960, 41)], "C:sus4"),
            ([(0, 480, 36), (480, 960, 41)], "X"),  # equally long is not longer
            ([(0, 960, 41)], "X"),
            ([], "X"),
            ([(0, 960, 36), (0, 960, 53)], "C:sus4"),
        ):
            found = labelled(midi(chords=sus, piano=piano))
            self.assertEqual(found[0][2:], (text, "" if text != "X" else labels.SUS_BASS))
        # A triad does not need the test.
        self.assertEqual(
            labelled(midi(chords=chord(0, 960, (48, 52, 55)), piano=[(0, 960, 41)]))[0][2], "C:maj"
        )

    def test_dropped_types_become_ignored(self):
        parts = labels.segments(song.read(midi(chords=chord(0, 960, (48, 52, 56)))))
        self.assertEqual(labels.without(parts, ("aug",)), [(0, 960, IGNORE, labels.DROPPED)])
        self.assertEqual(labels.without(parts, ("dim",)), parts)

    def test_frame_takes_the_label_at_its_start(self):
        pace = 750_000  # 80 quarter notes per minute
        parts = [(0, 640, 5, ""), (640, 1280, IGNORE, labels.FEW), (1280, 1920, 0, "")]
        y = labels.frames(40, parts, PPQ, pace)
        for k, value in enumerate(y):
            tick = k * 4096 / 44100 * PPQ * 1e6 / pace
            expected = next((p[2] for p in parts if p[0] <= tick < p[1]), IGNORE)
            self.assertEqual(value, expected, k)
        # A frame that starts exactly on the border belongs to the segment that starts there.
        self.assertEqual(labels.first_frame(0, PPQ, pace), 0)
        self.assertEqual(labels.first_frame(4096 * PPQ, PPQ, 1_000_000), 44100)
        self.assertEqual(labels.first_frame(4096 * PPQ + 1, PPQ, 1_000_000), 44101)

    def test_empty_chroma_and_reasons(self):
        x = np.ones((4, 24))
        x[1] = x[3] = 0
        parts = [(0, 10**6, 1, "")]
        y, why = labels.training_labels(x, parts, PPQ, 600_000)
        self.assertEqual(y.tolist(), [1, IGNORE, 1, IGNORE])
        self.assertEqual(why.tolist(), [-1, labels.REASONS.index(labels.EMPTY)] * 2)
        y, _ = labels.training_labels(x, [(0, 10**6, 0, "")], PPQ, 600_000)
        self.assertEqual(y.tolist(), [0] * 4)  # N stays N

    def test_hours(self):
        parts = [(0, 480 * 100, 1, ""), (48000, 96000, 0, ""), (96000, 144000, IGNORE, labels.FEW)]
        labelled_, ignored = labels.hours([(parts, PPQ, 600_000)] * 60)
        self.assertEqual(list(labelled_), ["N", "maj"])
        self.assertAlmostEqual(labelled_["maj"], 1.0)
        self.assertAlmostEqual(ignored[labels.FEW], 1.0)


class SecondReader(unittest.TestCase):
    def test_no_project_code(self):
        with open(relabel.__file__, encoding="utf-8") as stream:
            lines = [line for line in stream if line.startswith(("import", "from"))]
        self.assertEqual(lines, ["import numpy as np\n"])

    def test_same_table(self):
        for pitches, answer in labels.hand_made():
            piano = [(0, 960, (pitches[0] % 12 if answer < 0 else played.split(answer)[0]) + 24)]
            raw = midi(chords=chord(0, 960, pitches), piano=piano)
            first = labels.frames(20, labels.segments(song.read(raw)), PPQ, 600_000)
            self.assertTrue((first[:5] == answer).all(), pitches)
            self.assertTrue((relabel.frame_labels(raw, 20, 100) == first).all(), pitches)

    def test_same_frames_on_random_songs(self):
        rng = np.random.default_rng(0)
        kinds = set()
        for _ in range(60):
            parts = {}
            for part in ("melody", "bridge", "piano"):
                starts = rng.integers(0, 7000, 14)
                parts[part] = [
                    (int(s), int(s + rng.integers(1, 700)), int(rng.integers(30, 80)))
                    for s in starts
                ]
            chords, tick = [], 0
            while tick < 7000:
                root, shape = int(rng.integers(12)), [
                    (0, 4, 7),
                    (0, 5, 7),
                    (0, 3, 7, 10),
                    (0, 2, 7),
                    (0, 3),
                ]
                shape = shape[int(rng.integers(5))]
                chords += chord(
                    tick, tick + int(rng.integers(200, 900)), [48 + root + s for s in shape]
                )
                parts["piano"].append((tick, tick + 500, 24 + root))
                tick += int(rng.integers(300, 1500))
            extra = {
                name: [
                    pedal(c, int(t), int(v))
                    for t, v in zip(rng.integers(0, 7000, 9), rng.integers(0, 128, 9))
                ]
                for c, name in ((1, "BRIDGE"), (2, "PIANO"))
            }
            raw = midi(chords=chords, extra=extra, **parts)
            found = song.read(raw)
            count = labels.first_frame(found.end, PPQ, 545_455) + 3
            first = labels.frames(count, labels.segments(found), PPQ, 545_455)
            np.testing.assert_array_equal(first, relabel.frame_labels(raw, count, 110))
            kinds |= {min(v, 1) for v in first.tolist()}
        self.assertEqual(kinds, {IGNORE, 0, 1})


class Markers(unittest.TestCase):
    def test_note_sets(self):
        self.assertEqual(labels.marked_set("A#:m7"), {10, 1, 5, 8})
        self.assertEqual(labels.marked_set("C#:sus4/F#"), {1, 6, 8})
        self.assertEqual(labels.marked_set("C#:/o7"), {1, 4, 7, 11})
        self.assertEqual(labels.marked_set("F:+7/A"), {5, 9, 1, 3})
        self.assertEqual(labels.marked_set("Bb:M"), {10, 2, 5})
        with self.assertRaises(ValueError):
            labels.marked_set("C:9")

    def test_differences(self):
        keys = chord(0, 480, (48, 52, 55)) + chord(480, 960, (50, 53, 57))
        good = song.read(midi(chords=keys, markers=[(0, "C:M"), (480, "D:m")]))
        self.assertEqual(labels.marker_differences(good), (2, []))
        bad = song.read(midi(chords=keys, markers=[(0, "C:m"), (490, "D:m")]))
        self.assertEqual(labels.marker_differences(bad), (2, [(0, "C:m"), (490, "D:m")]))


class Claims(unittest.TestCase):
    @staticmethod
    def vector(**seconds):
        v = np.zeros(12)
        for name, value in seconds.items():
            v[int(name[1:])] = value
        return v

    def test_each_claim_and_its_opposite(self):
        v = self.vector
        good = {
            "maj": v(s0=9, s4=5, s7=9, s3=4), "min": v(s0=9, s3=5, s7=9, s4=4),
            "7": v(s0=9, s4=6, s10=3, s11=1), "maj7": v(s0=9, s4=6, s11=3, s10=1),
            "min7": v(s0=9, s3=6, s10=3), "sus4": v(s0=9, s5=2, s7=3, s4=1),
            "sus2": v(s0=9, s2=2, s7=3, s3=1), "dim": v(s0=9, s3=2, s6=2, s4=1, s7=1),
            "aug": v(s0=9, s4=2, s8=2, s3=1, s7=1),
        }  # fmt: skip
        for quality, vector in good.items():
            self.assertIs(bool(labels.holds(vector, quality)), True, quality)
        bad = {
            "maj": v(s0=9, s4=4, s3=4), "7": v(s0=9, s4=6, s10=2.9), "maj7": v(s4=6, s11=3, s10=3),
            "sus4": v(s5=2, s4=2), "sus2": v(s2=2, s3=2), "dim": v(s3=2, s6=1, s7=1),
            "aug": v(s4=2, s8=1, s7=1),
        }  # fmt: skip
        for quality, vector in bad.items():
            self.assertFalse(labels.holds(vector, quality), quality)
        for quality in ("minmaj7", "hdim7", "dim7"):
            self.assertIsNone(labels.holds(np.ones(12), quality))

    def test_shares_and_verdicts(self):
        clear, wrong, thin = (
            self.vector(s0=9, s4=5, s7=9),
            self.vector(s0=9, s3=5, s7=9),
            self.vector(s0=9, s4=9),
        )
        maj = labels.project_id(0, "maj")
        songs = {
            f"{i:03d}": [(0, 100, maj, clear), (100, 125, maj, wrong), (125, 900, maj, thin)]
            for i in range(12)
        }
        found = labels.shares(songs)["maj"]
        self.assertAlmostEqual(found["share"], 0.8)
        self.assertAlmostEqual(found["judged_hours"], 1500 / 3600)
        self.assertEqual(found["songs"], 12)
        rules = dict(minimum_share=0.7, minimum_hours=0.1, minimum_songs=10)
        self.assertEqual(labels.type_verdicts({"maj": found}, rules), {"maj": ""})
        for change in (dict(share=0.699), dict(songs=9), dict(judged_hours=0.099)):
            self.assertTrue(labels.type_verdicts({"maj": dict(found, **change)}, rules)["maj"])
        exact = dict(found, share=0.7, songs=10, judged_hours=0.1)
        self.assertEqual(labels.type_verdicts({"maj": exact}, rules)["maj"], "")

    def test_vectors_leave_the_chords_track_out(self):
        raw = midi(
            chords=chord(0, 960, (48, 52, 55)),
            piano=[(0, 960, 36), (0, 480, 43)],
            melody=[(0, 960, 76)],
        )
        found = song.read(raw)
        ((start, end, label, vector),) = labels.chord_vectors(
            found, labels.segments(found), 600_000
        )
        self.assertEqual((start, labels.written(label)), (0, "C:maj"))
        self.assertAlmostEqual(end, 1.2)
        self.assertEqual(set(np.flatnonzero(vector)), {0, 4, 7})
        self.assertAlmostEqual(vector[7] / vector[0], 0.5, delta=0.02)

    def test_put_in_errors_change_only_what_they_name(self):
        v = np.zeros(12)
        row = lambda name: (0, 1, encode(name), v)  # noqa: E731
        vectors = [row("C:sus4"), row("D:sus2"), row("B:maj")]
        text = lambda rows: [labels.written(r[2]) for r in rows]  # noqa: E731
        swapped = labels.relabelled(vectors, labels.exchange("sus2", "sus4"))
        self.assertEqual(text(swapped), ["C:sus2", "D:sus4"])
        self.assertEqual(text(labels.relabelled(vectors, labels.moved(1)))[2], "C:maj")

    def test_song_at_another_pitch(self):
        rng, right = np.random.default_rng(1), []
        for index in range(12):
            root, quality = int(rng.integers(12)), ("maj", "min")[index % 2]
            tones = [(root + t) % 12 for t in ((0, 4, 7), (0, 3, 7))[index % 2]]
            vector = np.zeros(12)
            vector[tones] = 50
            right.append((index, index + 1, labels.project_id(root, quality), vector))
        self.assertFalse(labels.other_pitch("a", right))
        self.assertTrue(labels.other_pitch("a", labels.relabelled(right, labels.moved(3))))
        self.assertFalse(labels.other_pitch("a", []))


class Beat(unittest.TestCase):
    """The drawn tempo is the speed of the file's 0.6 s beat, not of its quarter notes."""

    FILES = {(480, 600_000): 480, (960, 1_200_000): 480, (320, 400_000): 480}  # ticks of a beat

    def test_pace(self):
        for own, bpm, pace in (
            (600_000, 100, 600_000), (600_000, 125, 480_000), (600_000, 90, 666_667),
            (1_200_000, 100, 1_200_000), (1_200_000, 80, 1_500_000), (1_200_000, 125, 960_000),
            (400_000, 100, 400_000), (400_000, 125, 320_000), (400_000, 90, 444_444),
        ):  # fmt: skip
            raw = midi(own=own)
            self.assertEqual(song.read(raw).pace(bpm), pace)
            self.assertEqual(relabel.quarter(raw, bpm), pace)

    def test_a_beat_lasts_as_long_in_every_kind_of_file(self):
        for (ppq, own), beat in self.FILES.items():
            for bpm in (80, 90, 100, 110, 125):
                found = song.read(midi(ppq=ppq, own=own))
                self.assertAlmostEqual(found.seconds(beat, found.pace(bpm)), 60 / bpm, places=5)

    def test_both_readers_and_the_exact_border(self):
        shapes = [(48, 52, 55), (50, 53, 57), (43, 47, 50, 53)]
        for (ppq, own), beat in self.FILES.items():
            keys = [k for i in range(300) for k in chord(i * beat, (i + 1) * beat, shapes[i % 3])]
            raw = midi(chords=keys, piano=[(0, 300 * beat, 36)], ppq=ppq, own=own)
            found = song.read(raw)
            for bpm in (80, 90, 100, 110, 125):
                pace = found.pace(bpm)
                count = labels.first_frame(found.end, ppq, pace) + 2
                y = labels.frames(count, labels.segments(found), ppq, pace)
                np.testing.assert_array_equal(y, relabel.frame_labels(raw, count, bpm))
                for k in range(0, count - 2, 7):
                    index = Fraction(k * 4096, 44100) / Fraction(beat * pace, ppq * 10**6)
                    root = (0, 2, 7)[int(index) % 3]
                    self.assertEqual(played.split(int(y[k]))[0], root)


class Reader(unittest.TestCase):
    def test_everything_that_rendering_needs(self):
        raw = midi(
            melody=[(0, 480, 72, 33)],
            markers=[(0, "C:M")],
            meters=((0, 4, 4), (1920, 3, 8)),
            extra={"PIANO": [pedal(2, 10, 127)]},
        )
        found = song.read(raw)
        self.assertEqual(found.tracks["MELODY"].notes(), [(0, 480, 72, 33)])
        self.assertEqual(found.tracks["PIANO"].events, [(10, 0xB2, b"\x40\x7f")])
        self.assertEqual(found.meters, [(0, 4, 4), (1920, 3, 8)])
        self.assertEqual((found.tempos, found.markers), ([600000], [(0, "C:M")]))
        self.assertEqual(song.problems(found), [])

    def test_inventory_findings(self):
        self.assertEqual(song.problems(song.read(midi(tempos=2))), ["2 tempo events"])
        raw = midi().replace(b"BRIDGE", b"BRIDGF")
        self.assertEqual(song.problems(song.read(raw)), ["BRIDGE: 0 tracks"])
        with self.assertRaises(ValueError):
            song.read(midi()[:-6])
        with self.assertRaises(ValueError):
            song.read(b"RIFF" + midi())


if __name__ == "__main__":
    unittest.main()
