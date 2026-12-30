"""One POP909-CL MIDI file with everything that `midi.parse` drops: velocities, pedals, markers.

All times are ticks of the file, so they are exact and hold for every tempo that we render.
"""

from dataclasses import dataclass, field
from fractions import Fraction

TRACKS = ("MELODY", "BRIDGE", "PIANO", "CHORDS")
PLAYED = TRACKS[:3]
SUSTAIN = 64
PEDALS = (SUSTAIN, 66, 67)
BEAT = 600_000  # microseconds: POP909-CL plays every beat in 0.6 s, whatever note it is
PEDAL_DOWN = 64  # controller value from which General MIDI and FluidSynth hold the notes


@dataclass
class Track:
    name: str = ""
    events: list = field(default_factory=list)  # (tick, status, data bytes), channel messages
    metas: list = field(default_factory=list)  # (tick, kind, bytes)

    def notes(self):
        """[(start, end, pitch, velocity)] of keys that are down; file order decides ties."""
        result, down, last = [], {}, 0
        for tick, status, data in self.events:
            kind, last = status & 0xF0, tick
            if kind == 0x90 and data[1] > 0:
                down.setdefault(data[0], []).append((tick, data[1]))
            elif kind in (0x80, 0x90) and down.get(data[0]):
                start, velocity = down[data[0]].pop(0)
                result.append((start, tick, data[0], velocity))
        for pitch, starts in down.items():
            result += [(start, last, pitch, velocity) for start, velocity in starts]
        return sorted(note for note in result if note[1] > note[0])

    def held(self, end):
        """[(start, end)] of the time in which released notes sound on because of the pedal."""
        result, pedal, released = [], False, None
        for tick, status, data in self.events:
            kind = status & 0xF0
            if kind == 0xB0 and data[0] == SUSTAIN:
                pedal = data[1] >= PEDAL_DOWN
                if not pedal and released is not None:
                    result.append((released, tick))
                    released = None
            elif pedal and released is None and (kind == 0x80 or kind == 0x90 and not data[1]):
                released = tick
        return result + ([(released, end)] if released is not None and released < end else [])


@dataclass
class Song:
    ppq: int
    tracks: dict
    names: list
    tempos: list  # microseconds per quarter note
    meters: list  # (tick, beats, beat unit)
    markers: list  # (tick, text)

    @property
    def end(self):
        """The last release of a key in any of the four tracks."""
        return max(note[1] for track in self.tracks.values() for note in track.notes())

    def pace(self, bpm):
        """Microseconds per quarter note when the file's beat of 0.6 s is played at `bpm`.

        The whole number that the rendered MIDI file holds; labels use the same one.
        """
        return round(Fraction(60_000_000 * self.tempos[0], bpm * BEAT))

    def seconds(self, tick, pace):
        return tick * pace / (self.ppq * 1_000_000)


def _varlen(data, position):
    value = 0
    while True:
        byte = data[position]
        position += 1
        value = value << 7 | byte & 0x7F
        if byte < 0x80:
            return value, position


def _track(data):
    track, position, tick, status = Track(), 0, 0, None
    while position < len(data):
        delta, position = _varlen(data, position)
        tick += delta
        if data[position] >= 0x80:
            status = data[position]
            position += 1
        elif status is None or status >= 0xF0:
            raise ValueError("Running status without a status byte")
        if status >= 0xF0:
            if status not in (0xF0, 0xF7, 0xFF):
                raise ValueError("Unexpected system message")
            kind = data[position] if status == 0xFF else None
            size, position = _varlen(data, position + (status == 0xFF))
            body = bytes(data[position : position + size])
            position += size
            if status == 0xFF:
                track.metas.append((tick, kind, body))
                if kind == 0x2F:
                    break
        else:
            size = 1 if status & 0xF0 in (0xC0, 0xD0) else 2
            track.events.append((tick, status, bytes(data[position : position + size])))
            position += size
    names = [body for _, kind, body in track.metas if kind == 0x03]
    track.name = names[0].decode("utf-8", "replace") if names else ""
    return track


def read(data):
    """`Song` of the bytes of one file; ValueError when it is not a file of this kind."""
    if data[:4] != b"MThd" or int.from_bytes(data[4:8], "big") != 6:
        raise ValueError("Not a Standard MIDI File")
    count, ppq = (int.from_bytes(data[i : i + 2], "big") for i in (10, 12))
    if ppq & 0x8000 or not ppq:
        raise ValueError("Time division is not ticks per quarter note")
    tracks, position = [], 14
    try:
        for _ in range(count):
            if data[position : position + 4] != b"MTrk":
                raise ValueError("Missing MTrk chunk")
            size = int.from_bytes(data[position + 4 : position + 8], "big")
            if position + 8 + size > len(data):
                raise ValueError("Truncated track")
            tracks.append(_track(data[position + 8 : position + 8 + size]))
            position += 8 + size
    except IndexError as error:
        raise ValueError("Truncated event") from error
    metas = sorted((meta for track in tracks for meta in track.metas), key=lambda m: m[0])
    names = [track.name for track in tracks]
    return Song(
        ppq=ppq,
        tracks={track.name: track for track in tracks if track.name in TRACKS},
        names=names,
        tempos=[int.from_bytes(body, "big") for _, kind, body in metas if kind == 0x51],
        meters=[(tick, body[0], 2 ** body[1]) for tick, kind, body in metas if kind == 0x58],
        markers=[
            (tick, body.decode("utf-8", "replace")) for tick, kind, body in metas if kind == 0x06
        ],
    )


def problems(song):
    """Check 2 for one file: the four named tracks, each once, and one tempo event."""
    found = [
        f"{name}: {song.names.count(name)} tracks" for name in TRACKS if song.names.count(name) != 1
    ]
    if len(song.tempos) != 1:
        found.append(f"{len(song.tempos)} tempo events")
    return found
