"""AUX-AUDIT-v4 from the download to the outcome on made-up recordings, in the locked order.

A small web server on this machine stands in for Zenodo, and a small spectrum for the NNLS plugin.
Range requests, ZIP and MIDI reading, decoding, meters, receipts and decisions are the real ones.
"""

from contextlib import redirect_stdout
import copy
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf

from acr.common.hashing import lf_sha256
from acr.common.io import read_json, write_json
from acr.data.auxaudit import remote
from acr.data.auxaudit.archive import file_digests
from acr.data.auxaudit.labels import TONES
from acr.experiments.auxaudit import v3_audit, v4_audit, v4_common, v4_data, v4_decide, v4_download
from acr.experiments.auxaudit import run as driver
from acr.experiments.auxaudit.v3_common import Halt, Stopped
from test_aux_audit_v4 import RATE, chord_row, midi_bytes, table

HOP = 1024  # 2048 samples at 44.1 kHz
NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
PATTERN = ((0, "maj"), (0, "7"), (5, "maj"), (5, "maj7"), (9, "min"), (9, "min7"))
PATTERN += ((7, "maj"), (7, "7"), (5, "maj"), (2, "min7"), (9, "min7"), (0, "maj7"))
WRITTEN = {
    "maj": dict(),
    "min": dict(triad="min"),
    "7": dict(seventh="dom"),
    "maj7": dict(seventh="maj"),
    "min7": dict(triad="min", seventh="min"),
}
LATE = 0.06  # labels a little later than the sound, as in F's own sets
JAZZ = ("sync/00-one", "sync/01-two", "sync/02-three", "sync/03-four", "sync/04-five")
JAZZ += ("async/05-six", "async/06-seven", "async/07-eight", "async/08-nine")
VERSIONS = ("FG58", "WK64")
WORKS = ("Beethoven_Op002No3-01", "Beethoven_Op010No1-01", "Beethoven_Op013-01")


def chords(key, rounds=2):
    """[(start, end, root, type)], one chord a second from 0.5 s on."""
    return [
        (0.5 + i, 1.5 + i, (key + step) % 12, quality)
        for i, (step, quality) in enumerate(PATTERN * rounds)
    ]


def tones(root, quality):
    return [57 + (root + tone - 9) % 12 for tone in TONES[quality]]


def sound(key, shift=0):
    samples = np.zeros(RATE * 26, dtype=np.float32)
    for start, end, root, quality in chords(key):
        lo, hi = round(start * RATE), round(end * RATE)
        time = np.arange(hi - lo) / RATE
        for midi_pitch in tones(root, quality):
            frequency = 440 * 2 ** ((midi_pitch + shift - 69) / 12)
            samples[lo:hi] += 0.2 * np.sin(2 * np.pi * frequency * time).astype(np.float32)
    return samples


def audio(samples, kind):
    stream = io.BytesIO()
    sf.write(stream, samples, RATE, format=kind, subtype="PCM_16")
    return stream.getvalue()


def spectrum(waves, tools, stride=2):
    """Stands in for the NNLS plugin: 12 pitch-class energies from 150 to 1200 Hz, twice."""
    result = []
    for name, samples, rate in waves:
        padded = np.pad(samples, (2048, 4096))
        frames = np.lib.stride_tricks.sliding_window_view(padded, 4096)[::HOP]
        frames = frames[: int(np.ceil(len(samples) / HOP))]
        power = np.abs(np.fft.rfft(frames * np.hanning(4096), axis=1)) ** 2
        frequency = np.fft.rfftfreq(4096, 1 / rate)
        use = (frequency > 150) & (frequency < 1200)
        bins = np.round(12 * np.log2(frequency[use] / 440)).astype(int) % 12
        x = np.stack([power[:, use][:, bins == pc].sum(axis=1) for pc in range(12)], axis=1)
        x = np.log1p(np.where(power.sum(axis=1, keepdims=True) > 1e-3, x, 0))
        result.append((name, np.concatenate([x, x], axis=1).astype(np.float32)[::stride]))
    return result


def piano(key, shift=0, strengths=12):
    events = []
    for i, (start, end, root, quality) in enumerate(chords(key)):
        for j, midi_pitch in enumerate(tones(root, quality)):
            struck = 40 + (5 * i + j) % strengths
            events.append((round(1000 * start), 0x90, midi_pitch + shift, struck))
            events.append((round(1000 * end) - 5, 0x80, midi_pitch + shift, 0))
    return midi_bytes(events)


def jazz_files(name, key, late=LATE, shift=0, strengths=12, level=1.0, labels_up=0):
    """The published files of one song; labels and playing can be made to differ."""
    rows = [
        chord_row(NAMES[(root + labels_up) % 12], start=a + late, end=b + late, **WRITTEN[quality])
        for a, b, root, quality in chords(key)
    ]
    part = dict(is_head="True", is_solo="False", soloist="NA")
    solo = dict(is_head="False", is_solo="True", soloist="piano")
    where = f"{name.split('/')[0]}/songs/{name.split('/')[1]}/preferred/"
    return {
        where + "drums_left.flac": b"never asked for" * 50,
        where + "mixture.flac": audio(level * sound(key, shift), "FLAC"),
        where + "piano.mid": piano(key, shift, strengths),
        where + "annotations/bars.csv": table([dict(start_time=t) for t in range(26)]),
        where + "annotations/chords.csv": table(rows),
        where
        + "annotations/sections.csv": table(
            [dict(start_time=0, end_time=12, **part), dict(start_time=12, end_time=26, **solo)]
        ),
        where + "annotations/section_musicians.csv": "section_index\n0\n",
        where + "annotations/soloists.csv": "solo_index\n1\n",
    }


def beethoven_files(root, work, version, key, shift=0):
    """One recording; the second version of the first work holds inserted silence."""
    samples, rid = sound(key, shift), f"{work}_{version}"
    note_rows, chord_rows = [], []
    for start, end, pc, quality in chords(key):
        name = f"{NAMES[pc]}:{quality}" + ("/3" if quality == "7" else "")
        chord_rows.append(dict(start=start + LATE, end=end + LATE, shorthand=name))
        note_rows += [dict(start=start, end=end, pitch=p) for p in tones(pc, quality)]
    where, files = f"{root}/2_Annotations/ann_audio_", {}
    if work == WORKS[0]:
        measures = [dict(time=20, measure=322), dict(time=21, measure=323)]
        files[f"{where}measure/{rid}.csv"] = table(measures, ";")
        if version == "WK64":
            samples[10 * RATE : round(10.5 * RATE)] = 0
            files[f"{where}modifications/{rid}.csv"] = (
                "modification;start;end;insert_point;silence_duration\nsilence;;;10;0.4\n"
            )
    files[f"{root}/1_Audio/{rid}.wav"] = audio(samples, "WAV")
    files[f"{where}chord/{rid}.csv"] = table(chord_rows, ";")
    files[f"{where}note/{rid}.csv"] = table(note_rows, ";")
    return files


def zipped(path, files, method):
    with zipfile.ZipFile(path, "w", method) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def entries(path, dataset, wanted):
    """Pins as the survey wrote them down."""
    with zipfile.ZipFile(path) as archive:
        found = sorted(archive.infolist(), key=lambda i: i.header_offset)
        ends = [i.header_offset for i in found[1:]] + [archive.start_dir]
    return [
        dict(
            dataset=dataset,
            name=i.filename,
            size=i.file_size,
            packed=i.compress_size,
            crc=i.CRC,
            at=i.header_offset,
            type=i.compress_type,
            until=end,
        )
        for i, end in zip(found, ends)
        if wanted(i.filename)
    ]


class Zenodo:
    """Records and files with range requests. The first long answer breaks off half-way."""

    def __init__(self, files):
        self.files, self.asked, self.agents, self.broken = files, [], set(), False
        world = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def do_GET(self):  # noqa: N802
                world.answer(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_port}/api/records/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, request):
        self.agents.add(request.headers["User-Agent"])
        parts = request.path.split("/")
        number, rest = int(parts[3]), parts[4:]
        if not rest:
            listed = [
                dict(
                    key=path.name,
                    size=path.stat().st_size,
                    checksum="md5:" + file_digests(path)[0],
                    links=dict(self=f"{self.address}{number}/files/{path.name}/content"),
                )
                for path in self.files[number]
            ]
            record = json.dumps(dict(files=listed, metadata=dict(license=dict(id="cc")))).encode()
            request.send_response(200)
            request.end_headers()
            request.wfile.write(record)
            return
        path = next(p for p in self.files[number] if p.name == rest[1])
        content = path.read_bytes()
        lo, hi = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["Range"]).groups())
        self.asked.append((path.name, lo, hi))
        body = content[lo : hi + 1]
        request.send_response(206)
        request.send_header("Content-Range", f"bytes {lo}-{hi}/{len(content)}")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        if len(body) > 100_000 and not self.broken:
            self.broken = True
            body = body[: len(body) // 2]
        request.wfile.write(body)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class World:
    def __init__(self, root):
        self.root, self.cfg = root, copy.deepcopy(v4_common.load())
        cfg = self.cfg
        cfg["layout"] = dict(reports_root=str(root / "reports"), work=str(root / "work"))
        cfg["compute"]["trial_recordings"] = 2
        cfg["parts"]["E"].update(K1_recordings=3, K1_minimum_followed=3)
        cfg["parts"]["F"]["minimum_pieces"] = 3
        cfg["parts"]["download"]["http"].update(first_wait_seconds=0.01, attempts=3)
        cfg["v3"]["parts"]["F"]["sound"]["minimum_songs"] = 3
        jazz, classical = cfg["datasets"]["jazzsamba"], cfg["datasets"]["bpsd"]
        jazz.update(folder=str(root / "jazz"), recordings=len(JAZZ), P2_maximum=1)
        jazz["minimum"].update(pieces=5, labelled_hours=5 * 20 / 3600, sevenths_hours=5 * 10 / 3600)
        classical.update(folder=str(root / "bpsd"), recordings=6)
        classical["minimum"].update(pieces=3, labelled_hours=60 / 3600, sevenths_hours=6 / 3600)

        special = {
            "sync/01-two": dict(strengths=5),
            "sync/02-three": dict(level=0.001),
            "sync/03-four": dict(labels_up=3),
            "sync/04-five": dict(late=0.4),
        }
        zips = {"sync": {}, "async": {}}
        for key, name in enumerate(JAZZ):
            part = name.split("/")[0]
            # The whole overdubbed group is labelled late, and its pianist says the same.
            options = special.get(name, dict(late=0.4 if part == "async" else LATE))
            zips[part].update(jazz_files(name, key, **options))
        zips["sync"].update(jazz_files("sync/50-almost_like_being_in_love", 0))
        zips["async"].update(jazz_files("async/06-autumn_leaves", 0))
        files = []
        for part, content in zips.items():
            content = {f"{part}/splits/train.txt": b"a list", **content}
            files.append(root / f"jazz-{len(files)}.zip")
            zipped(files[-1], content, zipfile.ZIP_STORED)
        titles = tuple(name.split("/")[1] for name in JAZZ)
        pins = []
        for path in files:
            pins += entries(
                path, "jazzsamba", lambda n: any(t in n for t in titles) and "drums" not in n
            )
        content, base = {}, classical["root"]
        for key, work in enumerate(WORKS):
            for version in VERSIONS:
                content.update(beethoven_files(base, work, version, key))
        content.update(beethoven_files(base, "Beethoven_Op057-01", "FJ62", 0))
        self.whole = root / "published.zip"
        zipped(self.whole, content, zipfile.ZIP_DEFLATED)
        classical["bytes"] = self.whole.stat().st_size
        pins += entries(self.whole, "bpsd", lambda n: "Op057" not in n)
        listed = root / "members.csv"
        with listed.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(pins[0]))
            writer.writeheader()
            writer.writerows(pins)
        self.pins = pins
        cfg["members"] = dict(path=str(listed), sha256_lf=lf_sha256(listed))
        self.zenodo = Zenodo({jazz["record"]: files, classical["record"]: [self.whole]})
        cfg["parts"]["download"]["records"] = self.zenodo.address

    def meters(self, **changes):
        """A finished part B, as if every meter had been tested."""
        names = {n for d in self.cfg["datasets"].values() for n in d["needs"]} | {"timing: notes"}
        path = v4_common.receipt_path(self.cfg, "B")
        path.unlink(missing_ok=True)
        valid = dict.fromkeys(names, True) | changes
        v4_common.write_receipt(self.cfg, "B", "complete", valid=valid)

    def part(self, function, dataset):
        with redirect_stdout(io.StringIO()):
            return function(self.cfg, dataset, v4_common.clock(self.cfg, dataset), 1)

    def receipt(self, dataset, part):
        return read_json(v4_common.receipt_path(self.cfg, part, dataset))

    def rows(self, dataset, part):
        return v4_common.table_rows(self.receipt(dataset, part))


PARTS = (
    v4_audit.labels_part,
    v4_audit.features_part,
    v4_audit.timing_part,
    v4_audit.pitch_part,
    v4_audit.played_part,
    v4_decide.decide_part,
)


def private(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Path(folder)


class WholeAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        plan = dict(normalization=dict(mean=0.0, std=1.0))
        for target, name, value in (
            (v4_audit, "extract_waves", spectrum),
            (v3_audit, "recipe", lambda cfg: (plan, {})),
            (v3_audit, "allowed_level", lambda *a: [0.01, 1e6]),
            (v4_download, "private", private),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.world = world = World(Path(folder.name))
        cls.addClassCleanup(world.zenodo.close)

        # Nothing is asked for before part B is there and valid for the dataset.
        cls.refused = []
        with redirect_stdout(io.StringIO()):
            for prepare in (lambda: None, lambda: world.meters(**{"notes: min7": False})):
                prepare()
                try:
                    world.part(v4_download.download_part, "jazzsamba")
                except ValueError as error:
                    cls.refused.append((str(error), list(world.zenodo.asked)))
            world.meters()
            for dataset in v4_common.DATASETS:
                world.part(v4_download.download_part, dataset)
                for function in PARTS:
                    world.part(function, dataset)

    def test_no_byte_is_asked_for_before_part_b_is_valid(self):
        (first, asked), (second, still) = self.refused
        self.assertIn("no receipt yet", first)
        self.assertIn("Part B is not valid for jazzsamba: notes: min7", second)
        self.assertEqual((asked, still), ([], []))

    def test_download_asks_only_for_the_listed_members(self):
        world = self.world
        self.assertTrue(world.zenodo.broken)
        self.assertEqual(world.zenodo.agents, {"dataset-survey"})
        wanted = {}
        for pin in world.pins:
            if pin["dataset"] == "jazzsamba":
                name = "jazz-0.zip" if pin["name"].startswith("sync") else "jazz-1.zip"
                wanted.setdefault(name, []).append((pin["at"], pin["until"]))
        for name, lo, hi in world.zenodo.asked:
            if name in wanted and hi > 200:
                touched = [(a, b) for a, b in wanted[name] if a <= hi and b > lo]
                self.assertEqual(max(b for _, b in touched), hi + 1)
                self.assertLessEqual(min(a for a, _ in touched), lo)
                length = sum(min(b, hi + 1) - max(a, lo) for a, b in touched)
                self.assertEqual(length, hi + 1 - lo)
        found = [p for p in Path(world.cfg["datasets"]["jazzsamba"]["folder"]).rglob("*.*")]
        text = " ".join(p.as_posix() for p in found)
        for word in ("almost", "autumn", "drums", ".part"):
            self.assertNotIn(word, text)
        self.assertEqual(world.receipt("jazzsamba", "download")["files"], 7 * len(JAZZ))

    def test_jazzsamba_song_by_song(self):
        world, states = self.world, {}
        for part in "CDE":
            for sid, row in world.rows("jazzsamba", part).items():
                states.setdefault(sid, []).append(row["result"])
        self.assertEqual(states["00-one"], ["ok"] * 3)
        self.assertEqual(states["01-two"], ["INCONCLUSIVE"])
        self.assertEqual(states["02-three"], ["REJECT"])
        self.assertEqual(states["03-four"], ["ok", "ok", "REJECT"])
        self.assertEqual(states["04-five"], ["ok", "INCONCLUSIVE"])
        reasons = {s: r["reasons"] for s, r in world.rows("jazzsamba", "C").items()}
        self.assertEqual(reasons["01-two"], "MIDI: few key strengths")
        self.assertEqual(reasons["02-three"], "silent")
        self.assertEqual(world.rows("jazzsamba", "E")["03-four"]["best_pitch"], "9")

    def test_a_late_group_moves_because_the_notes_agree(self):
        groups = self.world.receipt("jazzsamba", "D")["groups"]
        self.assertEqual(groups["together"]["state"], "in range")
        self.assertEqual(groups["overdubbed"]["state"], "moved")
        self.assertAlmostEqual(groups["overdubbed"]["move"], -0.32, delta=0.06)
        for row in self.world.rows("jazzsamba", "D").values():
            if row["group"] == "overdubbed":
                self.assertAlmostEqual(float(row["residual"]), -0.08, delta=1e-5)

    def test_jazzsamba_types_controls_and_outcome(self):
        world = self.world
        pitch, played = (world.receipt("jazzsamba", part) for part in "EF")
        self.assertEqual(pitch["P2"], dict(wrong=["03-four"], maximum=1, holds=True))
        self.assertEqual(pitch["P1"]["verdict"], "pass")
        self.assertTrue(pitch["controls"]["K1"]["valid"] and pitch["controls"]["K2"]["valid"])
        for quality in ("7", "min7", "maj7", "maj"):
            self.assertTrue(played["types"][quality]["kept"], quality)
            self.assertNotIn("seventh_by_sound", played["types"][quality])
        self.assertIn("piano solo", played["reported_only"]["by_part"])
        found = world.receipt("jazzsamba", "G")
        self.assertEqual(found["outcome"], "ADMIT")
        self.assertEqual(found["recordings"], dict(ok=5, REJECT=2, INCONCLUSIVE=2))
        self.assertEqual(found["left"]["pieces"], 5)

    def test_bpsd_counts_works_and_masks_silence(self):
        world = self.world
        labels, files = (world.receipt("bpsd", part) for part in "AC")
        self.assertEqual((labels["recordings"], labels["pieces"]), (6, 3))
        silence = files["inserted_silence"]
        self.assertEqual(len(silence), 1)
        self.assertEqual(silence[0]["listed_seconds"], 0.4)
        start, end = silence[0]["in_the_audio"]
        self.assertAlmostEqual(end - start, 0.5, delta=0.01)
        rows = world.rows("bpsd", "D")
        time = {rid: sum(float(row[k]) for k in v3_audit.KINDS) for rid, row in rows.items()}
        self.assertAlmostEqual(time[WORKS[1] + "_WK64"], 24, delta=0.3)
        self.assertAlmostEqual(time[WORKS[0] + "_FG58"], 23, delta=0.3)
        self.assertAlmostEqual(time[WORKS[0] + "_WK64"], 22.5, delta=0.3)
        found = world.receipt("bpsd", "G")
        self.assertEqual(found["outcome"], "ADMIT", found)
        self.assertEqual(found["left"]["pieces"], 3)
        self.assertAlmostEqual(
            found["left"]["labelled_hours"], (24 + 24 + 22.75) / 3600, delta=2e-4
        )
        self.assertEqual(world.receipt("bpsd", "E")["P1"]["view"], "chroma")
        self.assertIn("v3_sound_measurement", world.receipt("bpsd", "E")["reported_only"])
        self.assertEqual(world.receipt("bpsd", "F")["types"]["7"]["seventh_by_sound"], "pass")

    def test_receipts_are_bound_to_code_rules_and_each_other(self):
        world = self.world
        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            world.part(v4_audit.labels_part, "bpsd")
        with mock.patch.dict(v4_common.SOURCES, C=("src/acr/data/auxaudit/remote.py",)):
            with self.assertRaisesRegex(ValueError, "other rules or other code"):
                v4_common.require(world.cfg, "C", "bpsd")
        cfg = copy.deepcopy(world.cfg)
        cfg["parts"]["B"]["minimum"]["notes_true"] = 0.6
        with self.assertRaisesRegex(ValueError, "Part B was made with other rules"):
            v4_common.require(cfg, "B")
        for dataset in v4_common.DATASETS:
            for part in ("download", *"ACDEFG"):
                self.assertIn("B", world.receipt(dataset, part)["needs"])

    def test_changed_files_end_as_invalid(self):
        world = self.world
        data = v4_data.JazzSamba(world.cfg)
        path = data.file("00-one", "annotations/chords.csv")
        content = path.read_bytes()
        path.write_bytes(content[:-2] + b"9\n")
        try:
            with self.assertRaisesRegex(Stopped, "differ from their pins"):
                v4_data.JazzSamba(world.cfg)
        finally:
            path.write_bytes(content)
        extra = path.with_name("extra.csv")
        extra.write_bytes(b"1")
        try:
            with self.assertRaisesRegex(Stopped, "extra.csv"):
                v4_data.JazzSamba(world.cfg)
        finally:
            extra.unlink()
        cfg = copy.deepcopy(world.cfg)
        cfg["layout"]["reports_root"] = str(world.root / "stopped")
        with redirect_stdout(io.StringIO()):
            v4_common.write_receipt(cfg, "C", "STOP", "bpsd", reason="size")
            clock = v4_common.clock(cfg, "bpsd")
            found = v4_decide.decide_part(cfg, "bpsd", clock)
        self.assertEqual((found["outcome"], found["reasons"]), ("INVALID", ["part C: size"]))
        self.assertEqual(found["status"], "STOP")

    def test_kept_work_of_other_code_is_not_used(self):
        world = self.world
        receipts = dict(download=world.receipt("bpsd", "download"))
        v4_audit.same_work(world.cfg, "bpsd", receipts, {})
        with self.assertRaisesRegex(ValueError, "move it away"):
            v4_audit.same_work(world.cfg, "bpsd", receipts, dict(plugin="another"))

    def test_a_damaged_download_is_refused(self):
        world = self.world
        pins = [p for p in world.pins if p["name"].endswith("05-six/preferred/mixture.flac")]
        pin = dict(pins[0], crc=pins[0]["crc"] ^ 1)
        path = world.root / "jazz-1.zip"
        folder = world.root / "damaged"
        url = f"{world.zenodo.address}{world.cfg['datasets']['jazzsamba']['record']}/files/"
        rules = world.cfg["parts"]["download"]["http"]
        task = (url + "jazz-1.zip/content", path.stat().st_size, pin["at"], pin["until"], [pin])
        before = len(world.zenodo.asked)
        with self.assertRaisesRegex(remote.Broken, "CRC"):
            v4_download.fetch_run((*task, folder / "a.part", folder / "files", rules))
        self.assertEqual(len(world.zenodo.asked) - before, 2)  # once more, then refused
        self.assertEqual([p for p in folder.rglob("*") if p.is_file()], [])
        # A whole ZIP whose md5 differs from the record is removed.
        cfg = copy.deepcopy(world.cfg)
        cfg["datasets"]["bpsd"]["folder"] = str(world.root / "again")
        size = cfg["datasets"]["bpsd"]["bytes"]
        entry = {"a.zip": (url.replace("24626406", "25488518") + "published.zip/x", size, "0")}
        with mock.patch.object(v4_download, "zenodo_record", return_value=(entry, "cc")):
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(Stopped, "md5"):
                v4_download.bpsd(cfg, None)
        self.assertEqual(list((world.root / "again").iterdir()), [])


class Driver(unittest.TestCase):
    CONFIG = str(v4_common.CONFIG)

    def run_stage(self, *arguments):
        with mock.patch("sys.argv", ["run", "--config", self.CONFIG, *arguments]):
            with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
                driver.main()

    def test_downloads_need_their_own_stage_the_tag_and_isolated_python(self):
        for arguments in (("--stage", "v4-download"), ("--stage", "v4-b", "--dataset", "bpsd")):
            with self.assertRaises(SystemExit) as stop:
                self.run_stage(*arguments)
            self.assertEqual(stop.exception.code, 2)
        never = mock.Mock(side_effect=AssertionError("must not be reached"))
        with mock.patch.object(v4_download, "download_part", never):
            with mock.patch("acr.experiments.f_aam.run.require_source") as tag:
                with self.assertRaisesRegex(ValueError, "python -I"):
                    self.run_stage("--stage", "v4-download", "--dataset", "bpsd")
                tag.assert_called_once_with("exp/aux-audit-v4")

    def test_git_ignores_the_download_and_work_folders(self):
        cfg = v4_common.load()
        folders = [spec["folder"] for spec in cfg["datasets"].values()] + [cfg["layout"]["work"]]
        for folder in folders:
            self.assertIsNotNone(v4_download.git("check-ignore", "-q", folder + "/file"), folder)
        with self.assertRaisesRegex(ValueError, "does not ignore"):
            v4_download.private("docs/never-written")

    def test_the_limit_holds_for_all_lanes_together(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "clock-meters.json", dict(seconds=90.0))
            v4_common.SharedClock(root, "bpsd", 100).check()
            write_json(root / "clock-jazzsamba.json", dict(seconds=20.0))
            with self.assertRaises(Halt):
                v4_common.SharedClock(root, "bpsd", 100).check()


if __name__ == "__main__":
    unittest.main()
