"""F-POP-v1 rendering: recipes, the MIDI file for FluidSynth, its command line and the level."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from test_f_pop_labels import PPQ, chord, midi, pedal

from acr.experiments.f_pop import render, song
from acr.experiments.f_pop.protocol import LIMITS, differences, load


def rules(plan=None):
    spec = (plan or load())["pop909"]
    fonts = list(spec["tools"]["soundfonts"])
    return dict(spec["rendering"], seed=spec["seed"], soundfonts=fonts)


def example(**changes):
    values = dict(
        melody=[(0, 960, 72, 90)],
        bridge=[(480, 960, 64, 50)],
        piano=[(0, 960, 36, 70), (0, 960, 47, 71), (0, 960, 48, 72)],
        chords=chord(0, 960, (48, 52, 55)),
        markers=[(0, "C:M")],
        extra={"PIANO": [pedal(2, 100, 127), pedal(2, 900, 0)]},
    )
    return song.read(midi(**dict(values, **changes)))


RECIPE = dict(
    song="001", soundfont="fluidr3", bpm=125, melody=52, bridge=11, piano=24, bass=None, drums=None
)


class Config(unittest.TestCase):
    def test_locked_numbers(self):
        plan = load()
        self.assertEqual(differences(plan), [])
        self.assertEqual(plan["pop909"]["seed"], LIMITS["seed"])
        plan["pop909"]["timing"]["within"] = 0.2
        plan["pop909"]["rendering"]["settings"]["options"]["synth.chorus.active"] = 1
        self.assertEqual(differences(plan), ["timing", "effects"])

    def test_no_member_of_the_config_names_a_protected_set(self):
        spec = load()["pop909"]
        self.assertNotIn("player04", str(spec).replace(" ", ""))


class Recipes(unittest.TestCase):
    ids = [f"{i:03d}" for i in range(1, 907)]

    def setUp(self):
        self.found = render.recipes(self.ids, self.ids[:880], rules())

    def test_shares(self):
        rows = list(self.found.values())
        self.assertEqual(sum(r["soundfont"] == "fluidr3" for r in rows), 453)
        self.assertEqual(sum(r["bass"] is not None for r in rows), 453)
        self.assertEqual(sum(r["drums"] is not None for r in rows), 660)
        self.assertTrue(all(self.found[s]["drums"] is None for s in self.ids[880:]))
        family = [r["piano_family"] for r in rows]
        for name, share in dict(
            piano=0.4, electric_piano=0.2, guitar=0.2, strings=0.1, organ=0.1
        ).items():
            self.assertAlmostEqual(family.count(name) / 906, share, delta=0.05)
        tempo = [r["bpm"] for r in rows]
        self.assertEqual(set(tempo), {80, 90, 100, 110, 125})
        self.assertTrue(all(abs(tempo.count(t) / 906 - 0.2) < 0.05 for t in set(tempo)))
        self.assertEqual({r["drums"] for r in rows}, {None, 0, 1, 2})

    def test_programs_come_from_the_lists_and_repeat(self):
        lists = rules()["instruments"]
        for row in self.found.values():
            self.assertIn(row["piano"], lists["PIANO"][row["piano_family"]]["programs"])
        self.assertEqual(self.found, render.recipes(self.ids, self.ids[:880], rules()))
        self.assertEqual(
            {s: r["bpm"] for s, r in self.found.items()}, render.tempos(self.ids, rules())
        )

    def test_drums_only_in_whole_songs_of_four_or_three(self):
        songs = {
            "a": example(),
            "b": example(meters=((0, 3, 4), (1440, 4, 4))),
            "c": example(meters=((0, 6, 8),)),
            "d": example(meters=((0, 4, 4), (960, 5, 4))),
        }
        self.assertEqual(render.drum_songs(songs, ["4/4", "3/4"]), ["a", "b"])


class SongFile(unittest.TestCase):
    def made(self, found=None, **changes):
        raw = render.song_midi(found or example(), dict(RECIPE, **changes), rules())
        chunks, position = [], 14
        while position < len(raw):
            size = int.from_bytes(raw[position + 4 : position + 8], "big")
            chunks.append(song._track(raw[position + 8 : position + 8 + size]))
            position += 8 + size
        return raw, chunks

    def test_the_three_parts_as_they_are_and_no_chords(self):
        raw, (head, melody, bridge, piano) = self.made()
        self.assertNotIn(b"C:M", raw)
        self.assertEqual([kind for _, kind, _ in head.metas], [0x51, 0x2F])
        self.assertEqual(int.from_bytes(head.metas[0][2], "big"), 480000)  # 125 beats per minute
        original = example()
        for part, name, channel, program in (
            (melody, "MELODY", 0, 52),
            (bridge, "BRIDGE", 1, 11),
            (piano, "PIANO", 2, 24),
        ):
            self.assertEqual(part.events[0], (0, 0xC0 | channel, bytes([program])))
            self.assertEqual(part.events[1:], original.tracks[name].events)
            self.assertEqual({s & 15 for _, s, _ in part.events}, {channel})
            self.assertEqual([kind for _, kind, _ in part.metas], [0x2F])

    def test_the_sound_has_the_pace_of_the_labels(self):
        for ppq, own in ((480, 600_000), (960, 1_200_000), (320, 400_000)):
            for bpm in (80, 90, 100, 110, 125):
                found = example(ppq=ppq, own=own)
                raw, (head, *_) = self.made(found, bpm=bpm)
                self.assertEqual(int.from_bytes(raw[12:14], "big"), ppq)
                written = int.from_bytes(head.metas[0][2], "big")
                self.assertEqual(written, found.pace(bpm))
                self.assertAlmostEqual(written / own, 100 / bpm, places=5)

    def test_old_programs_are_replaced_and_other_messages_refused(self):
        found = example(extra={"PIANO": [(0, b"\xc2\x05")]})
        _, chunks = self.made(found)
        self.assertEqual([e for e in chunks[3].events if e[1] == 0xC2], [(0, 0xC2, b"\x18")])
        with self.assertRaises(ValueError):
            self.made(example(extra={"PIANO": [(0, b"\xe2\x00\x50")]}))  # pitch bend

    def test_bass_doubles_low_piano_keys(self):
        _, chunks = self.made(bass=33)
        self.assertEqual(chunks[4].events[0], (0, 0xC3, bytes([33])))
        self.assertEqual(chunks[4].notes(), [(0, 960, 36, 70), (0, 960, 47, 71)])

    def test_drums_only_on_beats_and_bars(self):
        drums = rules()["drums"]
        for top, beats in ((4, 4), (3, 3)):
            for pattern in range(drums["patterns"]):
                bar = drums["bars"][str(top)][pattern]
                self.assertEqual(len(bar), beats)
                found = example(
                    melody=[(PPQ * top, PPQ * top * 3, 72)],
                    bridge=[],
                    piano=[],
                    meters=((0, top, 4),),
                )
                _, chunks = self.made(found, drums=pattern)
                hits = [n for n in chunks[4].notes()]
                self.assertEqual({n[0] % PPQ for n in hits}, {0})
                self.assertEqual((hits[0][0], hits[-1][0]), (PPQ * top, PPQ * (top * 3 - 1)))
                first = sorted(k for t, _, k, _ in hits if t == PPQ * top)
                self.assertEqual(first, sorted(k for k, _ in bar[0]))
                self.assertIn(36, first)
                self.assertEqual({s & 15 for _, s, _ in chunks[4].events}, {9})

    def test_bars_start_again_at_a_new_meter(self):
        found = example(meters=((0, 4, 4), (960, 3, 4)), melody=[(0, 2400, 72)])
        grid = render.beats(found)
        self.assertEqual([n for _, n, _ in grid], [0, 1, 0, 1, 2])
        self.assertEqual([t for t, _, _ in grid], [0, 480, 960, 1440, 1920])


class Sound(unittest.TestCase):
    def test_command_line_names_every_setting(self):
        spec = load()["pop909"]
        tools = dict(fluidsynth="f.exe", soundfonts=dict(a="a.sf2"))
        settings = spec["rendering"]["settings"]
        found = render.arguments(tools, settings, "a", "s.mid", "s.raw", "empty.cfg")
        self.assertTrue(all(isinstance(part, str) for part in found))
        self.assertEqual((found[0], found[-2:]), ("f.exe", ["a.sf2", "s.mid"]))
        for text in (
            "synth.reverb.active=1",
            "synth.chorus.active=0",
            "synth.cpu-cores=1",
            "synth.sample-rate=44100",
        ):
            self.assertIn(text, found)
        self.assertEqual(found[found.index("-T") + 1], "raw")
        self.assertIn("-f", found)

    def test_level(self):
        settings = dict(rms_dbfs=-20.0, maximum_peak=0.99, gain_correction_db=0.0)
        noise = np.random.default_rng(0).normal(size=(9000, 2)).astype(np.float32)
        found = render.leveled(noise, settings)
        self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(found**2.0))), -20, places=3)
        click = np.zeros((9000, 2), np.float32)
        click[5] = 1
        self.assertAlmostEqual(float(np.abs(render.leveled(click, settings)).max()), 0.99, places=5)
        louder = render.leveled(noise, dict(settings, gain_correction_db=3.0))
        self.assertAlmostEqual(float(louder.std() / found.std()), 10 ** (3 / 20), places=3)
        for bad in (np.zeros((9, 2), np.float32), np.full((9, 2), np.nan, np.float32), noise[:0]):
            with self.assertRaises(ValueError):
                render.leveled(bad, settings)

    def test_presets_of_a_soundfont(self):
        def chunk(name, body):
            return name + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)

        rows = [(b"Piano", 0, 0), (b"Kit", 0, 128), (b"EOP", 255, 255)]
        phdr = b"".join(struct.pack("<20sHHHIII", n, p, b, 0, 0, 0, 0) for n, p, b in rows)
        body = (
            chunk(b"LIST", b"INFO" + chunk(b"INAM", b"odd"))
            + chunk(b"LIST", b"sdta" + chunk(b"smpl", b"\0" * 7))
            + chunk(b"LIST", b"pdta" + chunk(b"phdr", phdr))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.sf2"
            path.write_bytes(chunk(b"RIFF", b"sfbk" + body))
            self.assertEqual(render.presets(path), {(0, 0): "Piano", (128, 0): "Kit"})
            path.write_bytes(chunk(b"RIFF", b"WAVE"))
            with self.assertRaises(ValueError):
                render.presets(path)


SPEC = load()["pop909"]
READY = all(
    Path(p).is_file() for p in (SPEC["tools"]["fluidsynth"], *SPEC["tools"]["soundfonts"].values())
)


@unittest.skipUnless(READY, "FluidSynth is not on this PC")
class RealFluidSynth(unittest.TestCase):
    def test_same_bytes_twice_and_no_file_left(self):
        tools = dict(
            fluidsynth=str(Path(SPEC["tools"]["fluidsynth"]).resolve()),
            soundfonts={k: str(Path(v).resolve()) for k, v in SPEC["tools"]["soundfonts"].items()},
        )
        settings = SPEC["rendering"]["settings"]
        raw = render.song_midi(example(), dict(RECIPE, bass=33, drums=1), rules())
        with tempfile.TemporaryDirectory() as folder:
            for font in tools["soundfonts"]:
                first = render.synthesize(raw, font, tools, settings, folder)
                again = render.synthesize(raw, font, tools, settings, folder)
                self.assertEqual(first.tobytes(), again.tobytes())
                self.assertGreater(len(first) / 44100, 0.96)
                self.assertEqual(list(Path(folder).iterdir()), [])
            with self.assertRaises(ValueError):
                render.synthesize(b"no midi", font, tools, settings, folder)


if __name__ == "__main__":
    unittest.main()
