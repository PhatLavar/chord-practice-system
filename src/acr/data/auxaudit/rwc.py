"""RWC-Pop's published annotations: chord labels, beats, titles and aligned MIDI (AUX-AUDIT-v3).

Files come from github.com/rwc-music/rwc-annotations (CC BY-NC 4.0). They are downloads and are
treated as untrusted: sizes and counts are bounded and a broken file ends in a ValueError.
"""

import csv
import hashlib
import io
import math
from pathlib import Path
import re
import struct
import unicodedata

from acr.data.auxaudit import midi
from acr.data.auxaudit.labels import TONES
from acr.vocabulary import encode, mapping

IGNORE = -100
MAXIMUM_BYTES = 4_000_000  # the largest real file has 0.15 MB
MAXIMUM_TRACKS = 128
MAXIMUM_SECONDS = 3600.0
DRUM_CHANNEL = 9  # channel 10, counted from 0
DRUM_NAME = re.compile(
    r"(?<!steel )drum|dram|perc|^per\b|\bdr\b|cym|cim|cyn"
    r"|hi-?hat|^tom$|tambourine|shaker|kick|bd&sd",
    re.IGNORECASE,
)
DEGREES = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 9: 14, 10: 16, 11: 17, 13: 21}


def read_bytes(path):
    path = Path(path)
    if path.stat().st_size > MAXIMUM_BYTES:
        raise ValueError(f"{path.name}: larger than any annotation file")
    return path.read_bytes()


def table(path, columns):
    """Rows of a semicolon-separated file with exactly these leading columns."""
    try:
        text = read_bytes(path).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{Path(path).name}: not UTF-8") from error
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    if (reader.fieldnames or [])[: len(columns)] != list(columns):
        raise ValueError(f"{Path(path).name}: unexpected columns")
    return list(reader)


def number(text, name):
    try:
        value = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}: not a number") from error
    if not math.isfinite(value) or not 0 <= value <= MAXIMUM_SECONDS:
        raise ValueError(f"{name}: time out of range")
    return value


def folder_digest(folder, pattern):
    """One hash over the sorted names and hashes of the matching files, and their number."""
    files = sorted(Path(folder).glob(pattern))
    lines = [f"{p.name} {hashlib.sha256(read_bytes(p)).hexdigest()}\n" for p in files]
    return dict(files=len(files), sha256=hashlib.sha256("".join(lines).encode()).hexdigest())


# Labels --------------------------------------------------------------------------------------


def read_metadata(path):
    """{song: row} of the Popular collection."""
    rows = table(path, ("RWCID", "CollID", "PieceNo"))
    result = {}
    for row in rows:
        if row["CollID"] == "P":
            if row["RWCID"] in result:
                raise ValueError("A song is listed twice: " + row["RWCID"])
            seconds = number(row["duration"], row["RWCID"])
            result[row["RWCID"]] = dict(row, duration=seconds)
    return result


def read_chords(path):
    """[(start, end, label as written)], in order and without gaps or overlaps."""
    result, name = [], Path(path).stem
    for row in table(path, ("t_start", "t_end", "chord")):
        start, end = number(row["t_start"], name), number(row["t_end"], name)
        if end <= start or (result and abs(start - result[-1][1]) > 1e-9):
            raise ValueError(f"{name}: chord segments are not in one unbroken row")
        if not row["chord"]:
            raise ValueError(f"{name}: empty chord label")
        result.append((start, end, row["chord"]))
    if not result:
        raise ValueError(f"{name}: no chord segment")
    return result


def read_beats(path):
    """Beat times in seconds, increasing."""
    name = Path(path).stem
    times = [number(row["t"], name) for row in table(path, ("t", "beat"))]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{name}: beat times do not increase")
    return times


def target(label):
    """Project id. N stays N; one of F's 14 types drops its bass; everything else is ignored."""
    if label == "N":
        return 0
    try:
        return encode(label)
    except (KeyError, IndexError) as error:
        raise ValueError("Not a chord label: " + repr(label)) from error


def segments(chords, duration, move=0.0):
    """[(start, end, id)] moved by `move` seconds; time outside the audio is removed."""
    result = []
    for start, end, label in chords:
        start, end = max(start + move, 0.0), min(end + move, duration)
        if end > start:
            result.append((start, end, target(label)))
    return result


def kind(label):
    """N, X or one of the 14 types; for the account of hours."""
    value = target(label)
    return "N" if value == 0 else mapping(label)[0] if value > 0 else "X"


def bass_outside_triad(label):
    """True for a plain major or minor chord whose written bass is not one of its three notes."""
    quality = mapping(label)[0]
    if quality not in ("maj", "min") or "/" not in label:
        return False
    found = re.fullmatch(r"([b#]*)(\d+)", label.split("/")[1])
    if not found or int(found[2]) not in DEGREES:
        raise ValueError("Unknown bass note: " + label)
    note = DEGREES[int(found[2])] + found[1].count("#") - found[1].count("b")
    return note % 12 not in TONES[quality]


# Overlap -------------------------------------------------------------------------------------


def plain(text):
    """Lower-case letters and digits only, accents removed."""
    text = unicodedata.normalize("NFKD", text).lower()
    return "".join(c for c in text if c.isalnum() and not unicodedata.combining(c))


def names(artist):
    """Every single artist of a credit line, normalized; the whole line counts as well."""
    parts = re.split(r",|;|/|&|\+| and | with | feat\.? | featuring ", artist, flags=re.IGNORECASE)
    return {plain(p) for p in (*parts, artist)} - {""}


def overlap(songs, others):
    """(matches in title and artist, matches in title only) as pairs of ids.

    songs and others: {id: (title, artist)}.
    """
    by_title = {}
    for other, (title, artist) in others.items():
        by_title.setdefault(plain(title), []).append((other, names(artist)))
    full, title_only = [], []
    for song, (title, artist) in sorted(songs.items()):
        for other, artists in sorted(by_title.get(plain(title), []) if plain(title) else []):
            (full if names(artist) & artists else title_only).append((song, other))
    return full, title_only


# MIDI ----------------------------------------------------------------------------------------


def track_names(data):
    """Name of every track ('' when it has none), read from the track's first events."""
    result, position = [], 8 + int.from_bytes(data[4:8], "big")
    while position + 8 <= len(data):
        size = int.from_bytes(data[position + 4 : position + 8], "big")
        if data[position : position + 4] == b"MTrk":
            result.append(_first_name(data[position + 8 : position + 8 + size]))
        position += 8 + size
    return result


def _length(body, position):
    value = 0
    while True:
        byte = body[position]
        position += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, position


def _first_name(body):
    """The first track-name event before the first event that is not a meta or system event."""
    position = 0
    while position < len(body):
        _, position = _length(body, position)
        status = body[position]
        if status == 0xFF:
            size, start = _length(body, position + 2)
            if body[position + 1] == 0x03:
                return body[start : start + size].decode("latin-1").strip("\0 ")
        elif status in (0xF0, 0xF7):
            size, start = _length(body, position + 1)
        else:
            break
        position = start + size
    return ""


def read_midi(path):
    """(notes, track names). Notes: (start_s, end_s, pitch, channel, track), track 0 = first."""
    name, data = Path(path).name, read_bytes(path)
    if len(data) < 14 or data[:4] != b"MThd" or int.from_bytes(data[4:8], "big") != 6:
        raise ValueError(f"{name}: not a Standard MIDI File")
    form, tracks, division = struct.unpack(">HHH", data[8:14])
    if form not in (0, 1) or not 0 < tracks <= MAXIMUM_TRACKS or not 0 < division < 0x8000:
        raise ValueError(f"{name}: unsupported MIDI header")
    try:
        notes, listed = midi.parse(data), track_names(data)
    except (IndexError, ValueError) as error:
        raise ValueError(f"{name}: broken MIDI data: {error}") from error
    if len(listed) != tracks:
        raise ValueError(f"{name}: number of tracks differs from the header")
    if not notes or any(n[2] > 127 or not 0 <= n[0] <= n[1] <= MAXIMUM_SECONDS for n in notes):
        raise ValueError(f"{name}: no notes, or a note out of range")
    return notes, listed


def voice_tracks(path):
    """{song: [(track number from 0, track name)]} of the sung tracks."""
    result = {}
    for row in table(path, ("RWCID", "MIDITrackNo", "MIDITrackName")):
        if not re.fullmatch(r"\d{1,3}", row["MIDITrackNo"] or ""):
            raise ValueError("Voice track without a number: " + row["RWCID"])
        found = int(row["MIDITrackNo"]), row["MIDITrackName"].strip()
        result.setdefault(row["RWCID"], []).append(found)
    return result


def band_notes(notes, listed, voices):
    """Notes of the band: without the drum channel, drum tracks and the listed voice tracks."""
    for track, name in voices:
        if track >= len(listed) or listed[track].lower() != name.lower():
            raise ValueError(f"Voice track {track} is not called {name}")
    drums = {track for track, name in enumerate(listed) if DRUM_NAME.search(name)}
    out = drums | {track for track, _ in voices}
    return [n for n in notes if n[3] != DRUM_CHANNEL and n[4] not in out]
