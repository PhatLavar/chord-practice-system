"""F-POP-v1 section 5.2: one seeded recipe per song, its MIDI file, and FluidSynth's sound.

FluidSynth runs as a separate program with an explicit argument list. It renders raw 32-bit floats,
which carry no header and so no date; the level is set here.
"""

from pathlib import Path
import struct
import subprocess

import numpy as np
import soundfile as sf

from acr.experiments.f_pop.song import PEDALS, PLAYED

CHANNELS = dict(MELODY=0, BRIDGE=1, PIANO=2, BASS=3, DRUMS=9)
DRUM_BANK = 128
FULL_PEAK = 0.99
NOTE, CONTROL, PROGRAM = 0x90, 0xB0, 0xC0


# Recipes -------------------------------------------------------------------------------------


def drum_songs(songs, meters):
    """Songs in which every bar has one of the meters that drums are written for."""
    allowed = {tuple(map(int, meter.split("/"))) for meter in meters}
    return [
        sid for sid, song in songs.items() if {(top, low) for _, top, low in song.meters} <= allowed
    ]


def tempos(ids, spec):
    """{song: beats per minute, of the beat that lasts 0.6 s in the file}. A stream of its own, so labels do not wait for the presets."""
    rng = np.random.default_rng([spec["seed"], 0])
    return {sid: int(bpm) for sid, bpm in zip(ids, rng.choice(spec["tempos"], len(ids)))}


def recipes(ids, eligible, spec):
    """{song: everything that is drawn}, in one fixed order of random calls.

    Shares of songs (SoundFont, bass, drums) are exact counts, instruments are drawn by chance.
    `spec["instruments"]` holds the lists that are left after check 5.
    """
    rng, tempo = np.random.default_rng([spec["seed"], 1]), tempos(ids, spec)

    def part(names, share):
        return set(rng.permutation(names)[: round(share * len(names))].tolist())

    fonts, lists = list(spec["soundfonts"]), spec["instruments"]
    first = part(ids, 0.5)
    bass, drums = part(ids, spec["bass"]["share"]), part(eligible, spec["drums"]["share"])
    result = {}
    for sid in ids:
        chosen = {}
        for role, groups in lists.items():
            names, chances = list(groups), [group["share"] for group in groups.values()]
            group = names[int(rng.choice(len(names), p=chances))]
            chosen[role] = group, int(rng.choice(groups[group]["programs"]))
        pattern = int(rng.integers(spec["drums"]["patterns"]))
        result[sid] = dict(
            song=sid,
            soundfont=fonts[0] if sid in first else fonts[1],
            bpm=tempo[sid],
            melody=chosen["MELODY"][1],
            bridge=chosen["BRIDGE"][1],
            piano=chosen["PIANO"][1],
            piano_family=chosen["PIANO"][0],
            bass=chosen["BASS"][1] if sid in bass else None,
            drums=pattern if sid in drums else None,
        )
    return result


# MIDI ----------------------------------------------------------------------------------------


def _varlen(value):
    result = [value & 0x7F]
    while value := value >> 7:
        result.insert(0, value & 0x7F | 0x80)
    return bytes(result)


def _track(events):
    """Bytes of one track. events: [(tick, message)]; equal ticks keep their order."""
    body, before = bytearray(), 0
    for tick, message in sorted(events, key=lambda event: event[0]):
        body += _varlen(tick - before) + message
        before = tick
    body += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_midi(ppq, pace, tracks):
    """Format 1: one tempo track, then the given tracks. pace: microseconds per quarter note."""
    tempo = [(0, b"\xff\x51\x03" + pace.to_bytes(3, "big"))]
    chunks = [_track(tempo), *(_track(events) for events in tracks)]
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq) + b"".join(chunks)


def played_events(track, channel, program):
    """The file's own keys, velocities and pedals on one channel; its program is replaced."""
    result = [(0, bytes([PROGRAM | channel, program]))]
    for tick, status, data in track.events:
        kind = status & 0xF0
        if kind in (0x80, NOTE) or kind == CONTROL and data[0] in PEDALS:
            result.append((tick, bytes([kind | channel]) + data))
        elif kind != PROGRAM:
            raise ValueError(f"Unexpected channel message 0x{status:02x}")
    return result


def bass_events(song, program, below):
    """The low keys of the piano part once more. No pedal: a bass is played key by key."""
    channel, events = CHANNELS["BASS"], [(0, bytes([PROGRAM | CHANNELS["BASS"], program]))]
    keys = []
    for start, end, midi_pitch, velocity in song.tracks["PIANO"].notes():
        if midi_pitch < below:
            keys += [
                (start, 1, bytes([NOTE | channel, midi_pitch, velocity])),
                (end, 0, bytes([NOTE | channel, midi_pitch, 0])),
            ]
    return events + [(tick, message) for tick, _, message in sorted(keys)]


def beats(song):
    """[(tick, number in the bar from 0, beats per bar)] from the file's meters."""
    result = []
    for index, (start, top, low) in enumerate(song.meters):
        stop = song.meters[index + 1][0] if index + 1 < len(song.meters) else song.end
        step = song.ppq * 4 // low
        result += [(t, (t - start) // step % top, top) for t in range(start, stop, step)]
    return result


def drum_events(song, pattern, drums):
    """Hits on the beats only, from the bar of the first played note to the last."""
    channel, step = CHANNELS["DRUMS"], song.ppq // drums["hit_parts_of_a_beat"]
    notes = [note for name in PLAYED for note in song.tracks[name].notes()]
    begin, end = min(note[0] for note in notes), max(note[1] for note in notes)
    grid = beats(song)
    begin = max([tick for tick, number, _ in grid if number == 0 and tick <= begin], default=begin)
    events = [(0, 1, bytes([PROGRAM | channel, drums["program"]]))]
    for tick, number, top in grid:
        if begin <= tick < end:
            for key, velocity in drums["bars"][str(top)][pattern][number]:
                events.append((tick, 1, bytes([NOTE | channel, key, velocity])))
                events.append((tick + step, 0, bytes([NOTE | channel, key, 0])))
    return [(tick, message) for tick, _, message in sorted(events)]


def song_midi(song, recipe, spec):
    """The file that FluidSynth plays. CHORDS and the markers are not in it."""
    programs = dict(MELODY=recipe["melody"], BRIDGE=recipe["bridge"], PIANO=recipe["piano"])
    tracks = [played_events(song.tracks[name], CHANNELS[name], programs[name]) for name in PLAYED]
    if recipe["bass"] is not None:
        tracks.append(bass_events(song, recipe["bass"], spec["bass"]["below_midi"]))
    if recipe["drums"] is not None:
        tracks.append(drum_events(song, recipe["drums"], spec["drums"]))
    return write_midi(song.ppq, song.pace(recipe["bpm"]), tracks)


def probe_midi(program, midi_pitch, spec):
    """One held note for check 5."""
    ppq, beat_count = 480, spec["seconds"]
    start = bytes([NOTE, midi_pitch, spec["velocity"]])
    events = [
        (0, bytes([PROGRAM, program])),
        (0, start),
        (ppq * beat_count, bytes([NOTE, midi_pitch, 0])),
    ]
    return write_midi(ppq, 1_000_000, [events])


# Sound ---------------------------------------------------------------------------------------


def arguments(tools, settings, soundfont, midi, output, config):
    """FluidSynth's command line; every setting that can change the sound is named."""
    options = [
        part for name, value in settings["options"].items() for part in ("-o", f"{name}={value}")
    ]
    return [
        tools["fluidsynth"], "-n", "-i", "-f", str(config), *options,
        "-T", "raw", "-O", "float", "-E", "little", "-F", str(output),
        tools["soundfonts"][soundfont], str(midi),
    ]  # fmt: skip


def synthesize(midi, soundfont, tools, settings, folder):
    """[samples, 2] float32 of one MIDI file. Files stay inside `folder` and are deleted."""
    folder = Path(folder)
    source, output, config = (folder / name for name in ("song.mid", "song.raw", "empty.cfg"))
    source.write_bytes(midi)
    config.write_bytes(b"")  # keeps a user's own FluidSynth settings out
    try:
        done = subprocess.run(
            arguments(tools, settings, soundfont, source, output, config),
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=settings["timeout_seconds"],
        )
        warnings = [line for line in done.stderr.splitlines() if line.strip()]
        if done.returncode or warnings or not output.is_file():
            raise ValueError(f"FluidSynth: exit {done.returncode}: " + " | ".join(warnings[:3]))
        samples = np.frombuffer(output.read_bytes(), dtype="<f4").reshape(-1, 2)
    finally:
        for path in (source, output, config):
            path.unlink(missing_ok=True)
    return samples


def leveled(samples, settings):
    """The song at the wanted loudness; a peak above the limit lowers the whole song."""
    loudness = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if len(samples) else 0
    if not np.isfinite(loudness) or loudness == 0:
        raise ValueError("no sound or a value that is no number")
    wanted = settings["rms_dbfs"] + settings["gain_correction_db"]
    gain = 10 ** (wanted / 20) / loudness
    gain = min(gain, settings["maximum_peak"] / float(np.abs(samples).max()))
    return (samples * gain).astype(np.float32)


def write_wave(path, samples, rate):
    sf.write(path, samples, rate, format="WAV", subtype="PCM_16")


def render(midi, soundfont, tools, settings, folder):
    """Path of the finished 16-bit WAV in `folder`. The caller deletes it."""
    path = Path(folder) / "song.wav"
    samples = leveled(synthesize(midi, soundfont, tools, settings, folder), settings)
    write_wave(path, samples, settings["options"]["synth.sample-rate"])
    return path


# SoundFont -----------------------------------------------------------------------------------


def presets(path):
    """{(bank, program): name} from the preset headers (`phdr`) of a SoundFont 2 file."""
    with Path(path).open("rb") as stream:
        kind, size, form = struct.unpack("<4sI4s", stream.read(12))
        if (kind, form) != (b"RIFF", b"sfbk"):
            raise ValueError("Not a SoundFont 2 file")
        end = stream.tell() - 4 + size
        while stream.tell() < end:
            name, length = struct.unpack("<4sI", stream.read(8))
            if name == b"LIST" and stream.read(4) == b"pdta":
                continue  # its chunks follow
            if name == b"phdr":
                rows = struct.iter_unpack("<20sHHHIII", stream.read(length))
                # The last row only marks the end of the list.
                return {
                    (bank, program): raw.split(b"\x00")[0].decode("latin-1")
                    for raw, program, bank, *_ in list(rows)[:-1]
                }
            stream.seek(length + length % 2 - (4 if name == b"LIST" else 0), 1)
    raise ValueError("The SoundFont has no preset list")
