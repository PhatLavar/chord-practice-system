"""The downloaded files of JazzSAMBA and BPSD v3, read one at a time after a check of every pin.

Callers pass the gate of part B first (`v4_common.gate`). Left-out songs have no name here: the
lists come from the pinned member table, which does not hold them.
"""

from pathlib import Path, PurePosixPath
import re
import zipfile

from acr.data.auxaudit import bpsd, jazzsamba, remote, rwc
from acr.data.auxaudit.archive import members as listing
from acr.data.auxaudit.archive import unsafe_reason
from acr.experiments.auxaudit import v4_common as common
from acr.experiments.auxaudit.v3_common import Stopped
from acr.vocabulary import encode

NO_LIMIT = float("inf")
SONG = re.compile(
    r"(sync|async)/songs/(\d{2}-[a-z0-9_]+)/preferred/((?:annotations/)?[a-z_]+\.\w+)"
)


def target(label):
    """Project id: N is 0, X is ignored."""
    return rwc.IGNORE if label == "X" else 0 if label == "N" else encode(label)


def moved(chords, move, duration):
    """The chords moved by `move` seconds and cut to the audio."""
    result = [(max(a + move, 0.0), min(b + move, duration), label) for a, b, label in chords]
    return [item for item in result if item[1] > item[0]]


def check_pins(pins):
    """The pinned names are safe and unique, and no left-out recording is among them."""
    names = [pin["name"] for pin in pins]
    if len(names) != len(set(names)) or any(unsafe_reason(name) for name in names):
        raise ValueError("Unsafe or double names in the member list")


class JazzSamba:
    """74 songs: mixture, the pianist's MIDI and five tables each, as single files on disk."""

    name = "jazzsamba"

    def __init__(self, cfg, verify=True):
        spec = cfg["datasets"][self.name]
        self.root, self.pins = Path(spec["folder"]) / "files", common.members(cfg, self.name)
        self.groups, places = spec["groups"], {}
        check_pins(self.pins)
        for pin in self.pins:
            place = SONG.fullmatch(pin["name"])
            if not place or left_out(cfg, pin["name"]):
                raise ValueError("Not a listed file: " + pin["name"])
            places.setdefault(place[2], place[1])
        self.places, self.ids = places, sorted(places)
        if len(self.ids) != spec["recordings"]:
            raise ValueError(f"{len(self.ids)} songs in the member list")
        if verify:
            self.verify()

    def path(self, pin):
        return self.root / PurePosixPath(pin["name"])

    def verify(self):
        wrong = [pin["name"] for pin in self.pins if not remote.intact(self.path(pin), pin)]
        wanted = {self.path(pin) for pin in self.pins}
        extra = [p.name for p in self.root.rglob("*") if p.is_file() and p not in wanted]
        if wrong or extra:
            raise Stopped(f"files differ from their pins: {(wrong + extra)[:5]}")

    def file(self, sid, leaf):
        return self.root / self.places[sid] / "songs" / sid / "preferred" / leaf

    def text(self, sid, leaf):
        return self.file(sid, "annotations/" + leaf).read_text(encoding="utf-8-sig")

    def group(self, sid):
        return self.groups[self.places[sid]]

    def piece(self, sid):
        return sid

    def title(self, sid):
        return sid.split("-", 1)[1].replace("_", " ")

    def source(self, sid):
        return str(self.file(sid, "mixture.flac"))

    def notes(self, sid):
        return jazzsamba.read_piano(self.file(sid, "piano.mid").read_bytes(), sid)

    def written(self, sid):
        """Chords as listed, before the piano rule."""
        return jazzsamba.read_chords(self.text(sid, "chords.csv"), sid)

    def sections(self, sid):
        return jazzsamba.read_sections(self.text(sid, "sections.csv"), sid)

    def bars(self, sid):
        columns = ("start_time",)
        found = jazzsamba.rows(self.text(sid, "bars.csv"), columns, sid)
        return sorted({rwc.number(row["start_time"], sid) for row in found})

    def chords(self, sid, move=0.0, duration=NO_LIMIT, facts=None):
        """[(start, end, label)] at their final place; X where the piano is silent."""
        return jazzsamba.silent_piano(moved(self.written(sid), move, duration), self.notes(sid))

    def segments(self, sid, move=0.0, duration=NO_LIMIT, facts=None):
        chords = self.chords(sid, move, duration, facts)
        return [(a, b, target(label)) for a, b, label in chords]


class Bpsd:
    """127 recordings of 32 works, read from the closed ZIP."""

    name = "bpsd"

    def __init__(self, cfg, verify=True):
        spec = self.spec = cfg["datasets"][self.name]
        self.archive = Path(spec["folder"]) / spec["archive"]
        self.pins = common.members(cfg, self.name)
        check_pins(self.pins)
        self.known = {pin["name"] for pin in self.pins}
        audio = [pin["name"] for pin in self.pins if pin["name"].endswith(".wav")]
        self.ids = sorted(PurePosixPath(name).stem for name in audio)
        if len(self.ids) != spec["recordings"] or any(left_out(cfg, name) for name in self.known):
            raise ValueError(f"{len(self.ids)} recordings in the member list")
        if verify:
            self.verify(cfg)

    def verify(self, cfg):
        """The ZIP directory: safe names, the pinned entries, and no recording beyond the list."""
        try:
            found = listing(self.archive)
            with zipfile.ZipFile(self.archive) as archive:
                entries = {i.filename: (i.file_size, i.CRC) for i in archive.infolist()}
        except (OSError, zipfile.BadZipFile) as error:
            raise Stopped(f"the ZIP does not open: {error}") from error
        bad = [name for name, kind, _ in found if unsafe_reason(name, kind)]
        bad += [p["name"] for p in self.pins if entries.get(p["name"]) != (p["size"], p["crc"])]
        audio = {name for name in entries if name.endswith(".wav")} - self.known
        bad += [name for name in audio if not left_out(cfg, name)]
        if bad or len(found) != len(entries):
            raise Stopped(f"the ZIP directory differs from its pins: {bad[:5]}")

    def member(self, rid, folder):
        root = self.spec["root"]
        if folder == "audio":
            return f"{root}/1_Audio/{rid}.wav"
        return f"{root}/2_Annotations/ann_audio_{folder}/{rid}.csv"

    def text(self, rid, folder):
        name = self.member(rid, folder)
        if name not in self.known:
            raise ValueError("Not a listed file: " + name)
        with zipfile.ZipFile(self.archive) as archive:
            return archive.read(name).decode("utf-8-sig")

    def group(self, rid):
        return rid.rsplit("_", 1)[1]

    def piece(self, rid):
        return rid.rsplit("_", 1)[0]

    def title(self, rid):
        return self.piece(rid).replace("_", " ")

    def source(self, rid):
        return str(self.archive), self.member(rid, "audio")

    def notes(self, rid):
        return bpsd.read_notes(self.text(rid, "note"), rid)

    def written(self, rid):
        return bpsd.read_chords(self.text(rid, "chord"), rid)

    def changes(self, rid):
        """(silences as [(place, listed seconds)], seconds of copied passages)."""
        if self.member(rid, "modifications") not in self.known:
            return [], 0.0
        return bpsd.read_changes(self.text(rid, "modifications"), rid)

    def missing_measure(self, rid):
        """[(start, end)] of the measure without score notes, for the one work that has it."""
        rule = self.spec["missing_measure"]
        if self.piece(rid) != rule["work"]:
            return []
        measures = bpsd.read_measures(self.text(rid, "measure"), rid)
        return [bpsd.measure_span(measures, rule["measure"])]

    def silence_spans(self, rid, facts):
        """Inserted silence as read from the audio, together with the length in the table."""
        listed, _ = self.changes(rid)
        found = facts["zero_runs"] if facts else [None] * len(listed)
        spans = []
        for (place, seconds), run in zip(listed, found, strict=True):
            start, end = place, place + seconds
            spans.append((min(start, run[0]), max(end, run[1])) if run else (start, end))
        return spans

    def chords(self, rid, move=0.0, duration=NO_LIMIT, facts=None):
        """[(start, end, label)]; X in inserted silence and in the measure without notes.

        Silence is a fact of the audio, so it stays where it is when labels move.
        """
        chords = bpsd.without(self.written(rid), self.missing_measure(rid))
        return bpsd.without(moved(chords, move, duration), self.silence_spans(rid, facts))

    def segments(self, rid, move=0.0, duration=NO_LIMIT, facts=None):
        chords = self.chords(rid, move, duration, facts)
        return [(a, b, target(label)) for a, b, label in chords]


def left_out(cfg, name):
    """True for a file of a recording that the protocol leaves out."""
    spec = cfg["datasets"]
    songs, recordings = spec["jazzsamba"]["left_out"], spec["bpsd"]["left_out"]
    return any(f"-{song}/" in name for song in songs) or any(r in name for r in recordings)


def open_dataset(cfg, name, verify=True):
    return {"jazzsamba": JazzSamba, "bpsd": Bpsd}[name](cfg, verify)
