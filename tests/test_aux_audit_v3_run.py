"""AUX-AUDIT-v3 from the ZIP to the outcome on eight made-up songs, in the locked order.

Only the NNLS plugin is replaced, by a small spectrum. ZIP and MIDI reading, decoding, the meters,
the v1.2.1 pitch check, receipts and the decision are the real ones.
"""

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import soundfile as sf

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import rwc
from acr.data.auxaudit.archive import file_digests
from acr.data.auxaudit.labels import TONES
from acr.experiments.auxaudit import pitch_check, v3_audit, v3_common, v3_decide, v3_meters
from acr.experiments.f_aam import run as stage
from test_aux_audit_v3 import CONFIG, ROOT, midi_file

RATE = 22050
HOP = 1024  # 2048 samples at 44.1 kHz
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PATTERN = ((0, "maj"), (0, "7"), (5, "maj"), (5, "maj7"), (9, "min"), (9, "min7"))
PATTERN += ((7, "maj"), (7, "7"), (5, "maj"), (2, "min"), (9, "min"), (2, "min7"))
START, ROUNDS = 0.5, 2
LONG = 12  # training songs of 145 s: a stretch of 0.2% stays below the drift limit in short ones
END = START + ROUNDS * len(PATTERN)  # one chord per second
REAL = pitch_check.measure
GOOD = ("RWC_P001", "RWC_P002", "RWC_P003", "RWC_P004")


def chords(key, late=0.0, stretch=1.0, tail=2.0, rounds=ROUNDS):
    """[(start, end, label)] of one song in `key`; the silent start and the CD gap are N."""
    length = START + rounds * len(PATTERN) + 1.0
    result = [(0.0, START + late, "N")]
    for i in range(rounds * len(PATTERN)):
        step, quality = PATTERN[i % len(PATTERN)]
        name = f"{NAMES[(key + step) % 12]}:{quality}"
        # One special label and one slash bass; neither changes what F is taught elsewhere.
        name = name.replace("min7", "min7/b7") if i == 5 else name
        name = NAMES[(key + step) % 12] + ":maj9" if i == 14 else name
        result.append(
            tuple((START + late + j) * stretch if j or late else START for j in (i, i + 1))
            + (name,)
        )
    result[0] = (0.0, result[1][0], "N")
    return [*result, (result[-1][1], length + tail, "N")]


def sound(key, rounds=ROUNDS):
    """The song as sines from A4 up, silent before the first and after the last chord."""
    written = chords(key, tail=0.0, rounds=rounds)
    samples = np.zeros(round(written[-1][1] * RATE), dtype=np.float32)
    for start, end, label in written:
        quality = "maj" if label.endswith("maj9") else label.split(":")[-1].split("/")[0]
        if label == "N":
            continue
        root = NAMES.index(label.split(":")[0])
        lo, hi = round(start * RATE), round(end * RATE)
        time = np.arange(hi - lo) / RATE
        for tone in TONES[quality]:
            pitch = 69 + (root + tone - 9) % 12
            wave = np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time)
            samples[lo:hi] += 0.2 * wave.astype(np.float32)
    return samples


def spectrum(waves, tools, stride=2):
    """Stands in for the NNLS plugin: 12 pitch-class energies, twice, from A."""
    result = []
    for name, samples, rate in waves:
        assert rate == RATE
        padded = np.pad(samples, (2048, 4096))
        frames = np.lib.stride_tricks.sliding_window_view(padded, 4096)[::HOP]
        frames = frames[: int(np.ceil(len(samples) / HOP))]
        power = np.abs(np.fft.rfft(frames * np.hanning(4096), axis=1)) ** 2
        frequency = np.fft.rfftfreq(4096, 1 / rate)
        use = (frequency > 420) & (frequency < 900)
        bins = np.round(12 * np.log2(frequency[use] / 440)).astype(int) % 12
        x = np.stack([power[:, use][:, bins == pc].sum(axis=1) for pc in range(12)], axis=1)
        x = np.log1p(np.where(power.sum(axis=1, keepdims=True) > 1e-3, x, 0))
        result.append((name, np.concatenate([x, x], axis=1).astype(np.float32)[::stride]))
    return result


def song_arrays(key, rounds=ROUNDS):
    """One cached training song."""
    written = chords(key, tail=0.0, rounds=rounds)
    x = spectrum([("a", sound(key, rounds), RATE)], None, 1)[0][1]
    times = v3_audit.frame_times(len(x))
    segments = rwc.segments(written, written[-1][1])
    return dict(times=times, x=x, y=v3_audit.label_frames(times, segments))


def measure(task):
    """The real v1.2.1 measurement; only song 8 sounds one semitone too high."""
    name, measured, seconds = REAL(task)
    if name == "RWC_P008":
        measured = [(None if v is None else np.roll(v, 1), kept) for v, kept in measured]
    return name, measured, seconds


class World:
    """Folders with the published layout, small caches of training songs, and a config for them."""

    def __init__(self, root):
        self.root, self.cfg = root, copy.deepcopy(v3_common.load(CONFIG))
        cfg = self.cfg
        cfg["layout"] = dict(reports_root=str(root / "reports"), work=str(root / "work"))
        self.annotations()
        self.audio()
        self.training_songs()
        self.jazznet()
        self.guitarset()
        b = cfg["parts"]["B"]
        songs = v3_common.TrainSongs(cfg, "billboard")
        drawn = np.random.default_rng(b["trial"]["seed"]).choice(
            songs.ids, len(songs.ids) // 3, replace=False
        )
        b["trial"]["songs"], b["songs"] = sorted(drawn.tolist()), 4
        peaks = np.concatenate([songs[rid][1][::2].max(axis=1) for rid in songs.ids] * 3)
        cfg["parts"]["C"]["level"]["expected"] = np.percentile(peaks, [1, 99]).tolist()
        cfg["parts"]["E"].update(K1_songs=3, K1_minimum_followed=3)
        cfg["parts"]["F"]["sound"]["minimum_songs"] = 5
        minimum = dict(songs=5, labelled_hours=5 * 20 / 3600, sevenths_hours=5 * 4 / 3600)
        cfg["parts"]["G"]["minimum"] = minimum
        cfg["compute"]["trial_songs"] = 2

    def annotations(self):
        folder = self.root / "annotations"
        spec, pre = self.cfg["shared"]["rwc"], "01_annotations_preprocessed/"
        spec.update(songs=8, annotations=str(folder))
        meta = [["RWCID", "CollID", "PieceNo", "Title", "Artist", "duration"]]
        voices = [["RWCID", "MIDITrackNo", "MIDITrackName"]]
        for kind in ("chords", "beats", "MIDI_aligned"):
            (folder / pre / kind / "RWC-P").mkdir(parents=True)
        for n, sid in enumerate(v3_audit.song_ids(self.cfg), 1):
            late, stretch = 0.3 if n == 5 else 0.0, 1.012 if n == 6 else 1.0
            written = chords(n, late, stretch)
            rows = [
                ["t_start", "t_end", "chord"],
                *([f"{a:.3f}", f"{b:.3f}", c] for a, b, c in written),
            ]
            self.table(folder / pre / f"chords/RWC-P/{sid}.csv", rows)
            beats = [["t", "beat"], *([f"{START + i / 2:.3f}", 1] for i in range(80))]
            self.table(folder / pre / f"beats/RWC-P/{sid}.csv", beats)
            # Song 7's file is shorter than listed; the band never plays the seventh of "7".
            meta.append(
                [sid, "P", n, f"Song {n}", f"Artist {n}", END + 1.0 + (0.5 if n == 7 else 0)]
            )
            band = [
                (a, b, 60 + (NAMES.index(c.split(":")[0]) + t) % 12)
                for a, b, c in chords(n)
                if rwc.target(c) > 0
                for t in TONES[c.split(":")[1].split("/")[0]]
                if not (c.endswith(":7") and t == 10)
            ]
            sung = [
                (a, b, 60 + (NAMES.index(c.split(":")[0]) + 10) % 12)
                for a, b, c in chords(n)
                if c != "N"
            ]
            tracks = [
                ("", 0, []),
                ("PIANO", 0, band),
                ("MELODY", 1, sung),
                ("DRUMS", 9, [(0, 9, 40)]),
            ]
            (folder / pre / f"MIDI_aligned/RWC-P/{sid}.mid").write_bytes(midi_file(tracks))
            voices.append([sid, 2, "Melody"])
        meta.append(["RWC_C001", "C", 1, "Other", "Other", 10.0])
        self.table(folder / "metadata.csv", meta)
        self.table(folder / pre / "MIDI_aligned/metadata_mapping_vocals.csv", voices)
        for name in spec["pins"]:
            path = folder / name
            spec["pins"][name] = (
                sha256_file(path) if name.endswith(".csv") else rwc.folder_digest(path, "*")
            )

    @staticmethod
    def table(path, rows):
        path.write_text("".join(";".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")

    def audio(self, names="RWC-P/{}.wav", change=None):
        path = self.root / "RWC-P.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for n, sid in enumerate(v3_audit.song_ids(self.cfg), 1):
                stream = io.BytesIO()
                sf.write(stream, sound(n), RATE, format="WAV", subtype="PCM_16")
                archive.writestr(zipfile.ZipInfo(names.format(sid)), stream.getvalue())
            archive.writestr("RWC-P/README.md", "text")
        md5, _ = file_digests(path)
        self.cfg["shared"]["rwc"]["archive"].update(
            path=str(path), bytes=path.stat().st_size, md5=md5
        )

    def training_songs(self):
        spec = self.cfg["shared"]
        split = [
            dict(id=f"b{i}", partition="train_labeled", title=f"T{i}", artist="Z") for i in range(6)
        ]
        split.append(dict(id="hidden", partition="test", title="Song 1", artist="Somebody else"))
        write_rows(self.root / "split.csv", split)
        spec["billboard_split"] = str(self.root / "split.csv")
        spec["billboard_split_sha256_lf"] = lf_sha256(self.root / "split.csv")
        spec["caches"]["root"] = str(self.root / "caches")
        sets = dict(
            billboard=[f"b{i}" for i in range(6)],
            swd=[f"s{i}" for i in range(6)],
            guitarset=[f"0{i % 4}_{i}_comp" for i in range(6)],
        )
        songs = [song_arrays(key, LONG) for key in range(6)]
        for corpus, ids in sets.items():
            folder, hashes = self.root / "caches" / corpus, {}
            folder.mkdir(parents=True)
            for rid, arrays in zip(ids, songs):
                np.savez(folder / f"{rid}.npz", **arrays)
                hashes[f"{rid}.npz"] = sha256_file(folder / f"{rid}.npz")
            meta = dict(artifact_sha256=hashes, identity=dict(roles=dict.fromkeys(ids, "train")))
            write_json(folder / "metadata.json", meta)
            spec["caches"]["metadata_sha256"][corpus] = sha256_file(folder / "metadata.json")

    def jazznet(self):
        folder = self.root / "jazznet"
        folder.mkdir()
        x, y, offsets, rows = [], [], [0], []
        song = song_arrays(0)
        for index in range(1, ROUNDS * len(PATTERN)):
            lo, hi = (round((START + index + e) / (2048 / 44100)) for e in (0.1, 0.9))
            x.append(song["x"][lo:hi:2])
            y.append(song["y"][lo:hi:2])
            offsets.append(offsets[-1] + len(y[-1]))
            rows.append(dict(source="jazznet", clip=f"c{index}", kind="chord"))
        np.savez(folder / "jazznet.npz", x=np.concatenate(x), y=np.concatenate(y), offsets=offsets)
        write_rows(folder / "clips.csv", rows)
        write_json(folder / "windows.json", dict(jazznet=[]))
        hashes = {p.name: sha256_file(p) for p in folder.iterdir()}
        write_json(folder / "metadata.json", dict(status="complete", artifact_sha256=hashes))
        self.cfg["shared"]["jazznet"] = dict(
            root=str(folder), metadata_sha256=sha256_file(folder / "metadata.json")
        )

    def guitarset(self):
        spec, rows = self.cfg["guitarset"], []
        paths = dict(annotations=self.root / "annotations.zip", audio=self.root / "guitar.zip")
        with zipfile.ZipFile(paths["annotations"], "w") as notes:
            with zipfile.ZipFile(paths["audio"], "w") as audio:
                for i in range(6):
                    rid = f"0{i % 4}_{i}_comp"
                    rows.append(dict(id=rid, partition="train", mode="comp"))
                    events = [dict(time=a, duration=b - a, value=c) for a, b, c in chords(i)]
                    beats = [dict(time=START + k / 2, duration=0, value={}) for k in range(80)]
                    rule = dict(annotation_rules="Chord sheet-informed")
                    layers = [
                        dict(namespace="chord", annotation_metadata=rule, data=events),
                        dict(namespace="beat_position", annotation_metadata={}, data=beats),
                    ]
                    notes.writestr(rid + ".jams", json.dumps(dict(annotations=layers)))
                    stream = io.BytesIO()
                    sf.write(stream, sound(i), RATE, format="WAV", subtype="PCM_16")
                    audio.writestr(rid + "_mic.wav", stream.getvalue())
        write_rows(self.root / "guitar.csv", rows)
        spec.update(split=str(self.root / "guitar.csv"), **{k: str(v) for k, v in paths.items()})


PARTS = dict(
    A=v3_audit.labels_part,
    B0=v3_meters.code_check,
    B=v3_meters.meter_part,
    C=v3_audit.features_part,
    D=v3_audit.timing_part,
    E=v3_audit.pitch_part,
    F=v3_audit.sevenths_part,
    G=v3_decide.decide_part,
)


class WholeAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        plan = dict(normalization=dict(mean=0.0, std=1.0))
        for target, name, value in (
            (stage, "extract_waves", spectrum),
            (v3_audit, "recipe", lambda cfg: (plan, {})),
            (pitch_check, "measure", measure),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        cls.world = World(Path(folder.name))
        cls.cfg, cls.refused = cls.world.cfg, {}
        for part in ("B", "C", "D", "E", "F", "G"):  # nothing runs before its turn
            cls.refused[part] = cls.error(cls.cfg, part)
        cls.first_check = cls.go(cls.cfg, "B0")
        cls.cfg["parts"]["B"]["trial"]["expected"] = cls.first_check["measured"]
        cls.receipts = {}
        for part in PARTS:
            if part == "C":
                cls.refused["C without A"] = cls.without_a()
            cls.receipts[part] = cls.go(cls.cfg, part)

    @classmethod
    def go(cls, cfg, part):
        with redirect_stdout(io.StringIO()):
            return PARTS[part](cfg, v3_common.clock(cfg), 1)

    @classmethod
    def error(cls, cfg, part):
        try:
            cls.go(cfg, part)
        except (ValueError, FileExistsError, v3_common.Stopped, v3_common.Halt) as error:
            return f"{type(error).__name__}: {error}"
        raise AssertionError(f"part {part} ran")

    @classmethod
    def without_a(cls):
        path = v3_common.receipt_path(cls.cfg, "A")
        path.rename(path.with_suffix(".away"))
        try:
            return cls.error(cls.cfg, "C")
        finally:
            path.with_suffix(".away").rename(path)

    def rows(self, part):
        path = self.receipts[part]["table"]["path"]
        return {r["song"]: r for r in v3_common.read_table(path)}

    def test_order_is_enforced(self):
        self.assertIn("Part B0 has no receipt", self.refused["B"])
        for part in "CDEFG":
            self.assertIn("Part A has no receipt", self.refused[part])
        self.assertIn("Part A has no receipt", self.refused["C without A"])
        self.assertEqual(self.first_check["status"], "DIFFERENT")  # the figures of the real trial
        for part in PARTS:
            self.assertEqual(self.receipts[part]["status"], "complete")
            self.assertIn("refusing to overwrite", self.error(self.cfg, part))

    def test_labels(self):
        found = self.receipts["A"]
        self.assertEqual((found["songs"], found["dropped_same_title_and_artist"]), (8, []))
        self.assertEqual(found["same_title_only"], [["RWC_P001", "hidden"]])
        row = self.rows("A")["RWC_P001"]
        self.assertAlmostEqual(float(row["seconds_after_the_audio"]), 2.0)
        self.assertAlmostEqual(float(row["X"]), 1.0)  # maj9
        self.assertAlmostEqual(float(row["min7"]), 4.0)  # min7/b7 is min7

    def test_meters(self):
        found = self.receipts["B"]
        self.assertEqual(found["songs"], dict(billboard=4, guitarset=6, swd=6))
        self.assertEqual(set(found["valid"]), {"timing", "beats", "min7", "7", "maj7"})
        held = {t["test"]: t["holds"] for t in found["tests"]}
        self.assertTrue(found["valid"]["timing"], found["tests"])
        self.assertTrue(held["beat meter, known good"] and held["beat meter, shift caught"])
        for quality in ("min7", "7", "maj7"):
            self.assertTrue(held[f"{quality}, pop"] and held[f"{quality}, known answers"])
        self.assertFalse(set(self.rows("B")) & set(self.cfg["parts"]["B"]["trial"]["songs"]))

    def test_songs(self):
        self.assertEqual(self.receipts["C"]["results"], dict(ok=7, REJECT=1, INCONCLUSIVE=0))
        self.assertIn("listed", self.rows("C")["RWC_P007"]["reasons"])
        timed = self.rows("D")
        for sid in (*GOOD, "RWC_P008"):
            self.assertEqual((timed[sid]["result"], float(timed[sid]["move"])), ("OK", 0.0))
        self.assertEqual(timed["RWC_P005"]["result"], "SHIFTED")
        self.assertAlmostEqual(float(timed["RWC_P005"]["move"]), -0.3, delta=0.03)
        self.assertEqual(timed["RWC_P006"]["result"], "INCONCLUSIVE")
        self.assertEqual(self.receipts["D"]["move_of_the_whole_set"], 0.0)
        # The time that the wrong labels pushed out of the audio is back after the move.
        self.assertAlmostEqual(
            float(timed["RWC_P005"]["maj7"]), float(timed["RWC_P001"]["maj7"]), delta=0.3
        )

    def test_pitch(self):
        found = self.receipts["E"]
        self.assertTrue(found["controls_valid"], found["controls"])
        self.assertEqual(found["P2"]["flagged"], ["RWC_P008"])
        self.assertTrue(found["P1"]["holds"] and found["P2"]["holds"])
        results = {sid: r["result"] for sid, r in self.rows("E").items()}
        expected = dict.fromkeys((*GOOD, "RWC_P005"), "ok") | dict(RWC_P008="REJECT")
        self.assertEqual(results, expected)
        self.assertGreater(found["on_f_chroma"]["billboard_train"]["win_share"], 0.8)
        self.assertLess(max(abs(float(r["cents"])) for r in self.rows("E").values()), 5)

    def test_sevenths_and_outcome(self):
        types = self.receipts["F"]["types"]
        self.assertEqual({t["sound"]["songs"] for t in types.values()}, {7})
        for quality, found in types.items():
            self.assertEqual(found["sound_verdict"], "inconclusive" if found["blind"] else "pass")
            self.assertEqual(found["blind"], not self.receipts["B"]["valid"][quality])
        plain = self.receipts["F"]["reported_only"]["plain_triads_with_a_sounding_seventh"]
        self.assertEqual(max(v for shares in plain.values() for v in shares.values()), 0)
        self.assertAlmostEqual(types["min7"]["midi_share"], 1.0, delta=0.05)
        # Its fourth note is only sung, and the voice track does not count.
        self.assertEqual((types["7"]["midi_verdict"], types["7"]["kept"]), ("fail", False))
        self.assertTrue(types["min7"]["kept"] and types["maj7"]["kept"])
        found = self.receipts["G"]
        self.assertEqual((found["outcome"], found["masked_types"]), ("ADMIT-WITH-MASK", ["7"]))
        self.assertEqual(found["song_results"], dict(ok=5, REJECT=2, INCONCLUSIVE=1))
        self.assertIn("non-commercial", found["licence"])

    def test_receipts_hold_numbers_and_ids_only(self):
        folder = Path(self.cfg["layout"]["reports_root"])
        names = {p.name for p in folder.iterdir()}
        tables = {v3_common.NAMES[part] + ".csv" for part in "ABCDEF"}
        self.assertEqual(names, tables | {name + ".json" for name in v3_common.NAMES.values()})
        for path in folder.iterdir():
            text = path.read_text(encoding="utf-8")
            self.assertLess(len(text), 60_000, path.name)
            for word in (":maj", ":min", "min7/b7", "Artist", "Song 1", "MELODY"):
                self.assertNotIn(word, text, path.name)

    # Changed or bad inputs, each on a copy of the reports

    def copy(self, *parts):
        """A config with its own reports folder that holds only these parts, and its own work."""
        cfg, folder = copy.deepcopy(self.cfg), Path(tempfile.mkdtemp(dir=self.world.root))
        cfg["layout"] = dict(reports_root=str(folder / "reports"), work=str(folder / "work"))
        (folder / "reports").mkdir()
        for part in parts:
            for suffix in (".json", ".csv"):
                source = v3_common.receipt_path(self.cfg, part, suffix)
                if source.is_file():
                    shutil.copy(source, folder / "reports")
        return cfg

    def test_other_rules_or_code_make_a_receipt_worthless(self):
        cfg = self.copy("A", "B0", "B")
        cfg["parts"]["B"]["timing_limits"]["offset"] = 0.2
        self.assertIn("Part B was made with other rules", self.error(cfg, "C"))
        cfg = self.copy("A", "B0", "B")
        with mock.patch.dict(v3_common.SOURCES, B=(str(ROOT / "pyproject.toml"),)):
            self.assertIn("other code", self.error(cfg, "C"))
        path = v3_common.receipt_path(cfg, "B")
        write_json(path, dict(read_json(path), status="STOP"))
        self.assertIn("Part B is not complete", self.error(cfg, "C"))

    def test_bad_archive_stops_and_ends_invalid(self):
        cfg = self.copy("A", "B0", "B")
        archive = cfg["shared"]["rwc"]["archive"]
        good = dict(archive)
        path = self.world.root / "bad.zip"
        ids = v3_audit.song_ids(cfg)

        def members(names):
            with zipfile.ZipFile(path, "w") as stream:
                for name in names:
                    stream.writestr(name, b"RIFF")
            md5, _ = file_digests(path)
            archive.update(path=str(path), bytes=path.stat().st_size, md5=md5)

        plain = [f"{sid}.wav" for sid in ids]
        for names, reason in (
            (plain[:-1], "missing"),
            ([*plain, "RWC_P009.wav"], "not annotated"),
            ([*plain, "b/RWC_P001.wav"], "double"),
            ([*plain[:-1], "RWC_P008.mp3"], "P008.mp3"),
            ([*plain, "../x.wav"], "unsafe"),
            ([*plain, "bonus.wav"], "bonus"),
        ):
            members(names)
            with self.subTest(reason=reason):
                self.assertRegex(self.stopped(cfg), "Stopped: inventory.*" + reason)
        archive.update(good, bytes=good["bytes"] + 1)
        self.assertIn("size differs", self.stopped(cfg))
        archive.update(good, md5="0" * 32)
        self.assertIn("md5 differs", self.stopped(cfg))
        archive.update(good, path=str(self.world.root / "RWC-P.zip.part"))
        self.assertIn("ValueError: The finished ZIP is not there", self.stopped(cfg))
        with redirect_stdout(io.StringIO()):
            v3_common.write_receipt(cfg, "C", "STOP", reason="md5 differs")
        found = self.go(cfg, "G")
        self.assertEqual((found["outcome"], found["reasons"]), ("INVALID", ["part C: md5 differs"]))

    def stopped(self, cfg):
        """The error of part C with rules that part A and B do not know: their check is passed."""
        with mock.patch.object(v3_common, "require", lambda *_: self.receipts):
            return self.error(cfg, "C")

    def test_changed_annotations_stop(self):
        cfg = self.copy()
        cfg["shared"]["rwc"]["pins"]["metadata.csv"] = "0" * 64
        self.assertIn("Stopped: Annotations differ", self.error(cfg, "A"))

    def test_level_outside_the_training_songs(self):
        cfg = self.copy("A", "B0", "B")
        shutil.copytree(self.cfg["layout"]["work"], cfg["layout"]["work"])
        with mock.patch.object(v3_audit, "allowed_level", lambda *_: [0.0, 1.0]):
            found = self.go(cfg, "C")
        self.assertEqual(found["results"], dict(ok=0, REJECT=1, INCONCLUSIVE=7))
        cfg = self.copy("A", "B0", "B")
        shutil.copytree(self.cfg["layout"]["work"], cfg["layout"]["work"])
        with mock.patch.object(v3_audit, "training_peaks", lambda task: np.ones(4)):
            self.assertIn("Stopped: The level of F's training songs", self.error(cfg, "C"))

    def test_too_slow_is_no_verdict(self):
        cfg = self.copy("A", "B0", "B")
        cfg["compute"]["cap_seconds"] = 0.001
        self.assertIn("Halt", self.error(cfg, "C"))

    def test_an_invalid_sound_meter_blocks_every_song(self):
        cfg = self.copy("A", "B0", "B", "C")
        shutil.copytree(self.cfg["layout"]["work"], cfg["layout"]["work"])
        path = v3_common.receipt_path(cfg, "B")
        receipt = read_json(path)
        receipt["valid"].update(timing=False)
        write_json(path, receipt)
        path = v3_common.receipt_path(cfg, "C")
        needs = {p: sha256_file(v3_common.receipt_path(cfg, p)) for p in ("A", "B")}
        write_json(path, dict(read_json(path), needs=needs))
        found = self.go(cfg, "D")
        self.assertEqual(found["results"], dict(OK=0, SHIFTED=0, INCONCLUSIVE=7))
        self.assertEqual(self.go(cfg, "E")["songs"], 0)
        self.go(cfg, "F")
        found = self.go(cfg, "G")
        self.assertEqual(found["outcome"], "INCONCLUSIVE")
        self.assertIn("the sound timing meter is not valid", found["reasons"])

    def test_no_move_without_a_valid_beat_meter(self):
        cfg = self.copy("A", "B0", "B", "C")
        shutil.copytree(self.cfg["layout"]["work"], cfg["layout"]["work"])
        path = v3_common.receipt_path(cfg, "B")
        receipt = read_json(path)
        receipt["valid"].update(beats=False)
        write_json(path, receipt)
        path = v3_common.receipt_path(cfg, "C")
        needs = {p: sha256_file(v3_common.receipt_path(cfg, p)) for p in ("A", "B")}
        write_json(path, dict(read_json(path), needs=needs))
        self.assertEqual(self.go(cfg, "D")["results"], dict(OK=5, SHIFTED=0, INCONCLUSIVE=2))


if __name__ == "__main__":
    unittest.main()
