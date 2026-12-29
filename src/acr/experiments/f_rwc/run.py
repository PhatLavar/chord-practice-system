"""F-RWC-v1 section 3: the audited RWC-Pop chroma to one PRIVATE training input, in seven checks.

    python -m acr.experiments.f_rwc.run            # after the commit: the receipt that counts
    python -m acr.experiments.f_rwc.run --trial    # the same checks, marked and kept apart
    python -m acr.experiments.f_rwc.run pin        # fill the config's pins from the receipt

RWC's audio is never opened. Its chroma was made and sealed by AUX-AUDIT-v3; this stage only checks
and packs it. The set is already admitted, so a STOP means an error in our code or files and is no
verdict on RWC. The receipt is rewritten after each check.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data.auxaudit import rwc
from acr.data.clip_cache import section_sha256
from acr.experiments.auxaudit.v3_audit import every_second, kept_seconds
from acr.experiments.auxaudit.v3_common import read_table
from acr.experiments.f_aam import inputs
from acr.experiments.f_aam.run import discard, git, require_source
from acr.experiments.f_aux.check import levels
from acr.experiments.f_aux.protocol import PLAN_RWC, load_plan
from acr.experiments.f_rwc import relabel

CHECKS = {
    1: "Pins",
    2: "Songs",
    3: "Counts",
    4: "Labels",
    5: "Level",
    6: "Overlap",
    7: "ZIP",
}
SOURCE = "rwc"
SEALED = (2026, 12, 28)
RIGHTS = (
    "PRIVATE and NON-COMMERCIAL: only for this study. Holds RWC-Pop features and labels, no RWC "
    "audio, and ten short excerpts of AAM; keep the dataset private and keep ATTRIBUTION.txt with "
    "it."
)
SOURCES = tuple(
    "src/acr/" + name
    for name in (
        "experiments/f_rwc/run.py",
        "experiments/f_rwc/relabel.py",
        "experiments/f_aam/inputs.py",
        "experiments/auxaudit/v3_audit.py",
        "data/auxaudit/rwc.py",
        "data/windows.py",
        "vocabulary.py",
    )
)
SOUNDS = (b"RIFF", b"RF64", b"fLaC", b"OggS", b"ID3", b"FORM", b"MThd", b"\xff\xfb", b"\xff\xf3")
SOUND_NAMES = {".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff", ".m4a", ".aac", ".mid", ".midi"}
CACHE_FILES = ("metadata.json", "rwc.npz", "songs.csv", "windows.json")


class Stop(Exception):
    """A failed check: an error in our code or files, never a verdict on the dataset."""


# Pure checks ---------------------------------------------------------------------------------


def verified(path, expected, digest=sha256_file):
    """The path of a file whose hash is as pinned."""
    path = Path(path)
    if not path.is_file():
        raise Stop(f"missing file: {path.as_posix()}")
    if digest(path) != expected:
        raise Stop(f"another hash than pinned: {path.as_posix()}")
    return path


def usable_songs(tables):
    """Songs with the result "ok" in parts C, D and E and labels that were not moved."""
    features = {r["song"] for r in tables["C"] if r["result"] == "ok"}
    timing = {r["song"] for r in tables["D"] if r["result"] == "OK" and float(r["move"]) == 0}
    pitch = {r["song"] for r in tables["E"] if r["result"] == "ok"}
    return sorted(features & timing & pitch)


def hours_problems(seconds, table, allowance):
    """seconds: {song: {type: seconds}} from the frames. table: the audit's rows, in whole ms."""
    listed = {row["song"]: row for row in table}
    allowance = allowance + 1e-9
    return [
        f"{song} {kind}: {value:.3f} s, the audit has {listed[song][kind]} s"
        for song, kinds in seconds.items()
        for kind, value in kinds.items()
        if abs(value - float(listed[song][kind])) > allowance
    ]


def sounds_like_audio(name, raw):
    return Path(name).suffix.lower() in SOUND_NAMES or raw.startswith(SOUNDS)


def zip_problems(path, root, excerpts, reference, cache=CACHE_FILES):
    """Every reason why the finished ZIP may not leave this PC.

    excerpts: {member: sha256} of the only audio allowed. reference: hash of their chroma.
    Any other member than the ones listed here is refused as well, whatever it holds.
    """
    expected = {"manifest.json", "ATTRIBUTION.txt", "probes/reference.npz", *excerpts}
    expected |= {"cache/" + name for name in cache}
    problems, seen = [], []
    with zipfile.ZipFile(path) as archive:
        for full in archive.namelist():
            raw = archive.read(full)
            name = full[len(root) + 1 :] if full.startswith(root + "/") else full
            seen.append(name)
            found = hashlib.sha256(raw).hexdigest()
            if sounds_like_audio(name, raw) and excerpts.get(name) != found:
                problems.append("audio that is not one of the ten AAM excerpts: " + full)
            elif name not in expected:
                problems.append("unexpected member: " + full)
            elif name == "probes/reference.npz" and found != reference:
                problems.append("the excerpts' reference chroma differs from its pin")
    if len(seen) != len(set(seen)):
        problems.append("a member appears twice")
    problems += ["missing member: " + name for name in sorted(expected - set(seen))]
    return problems


# The stage -----------------------------------------------------------------------------------


class Stage:
    """The seven checks in their order. F-MIX-v1 replaces what each of them does."""

    source, about, names, sources = SOURCE, "RWC", CHECKS, SOURCES

    def __init__(self, plan, trial=False):
        self.plan, self.spec, self.trial = plan, plan[self.source], trial
        self.probe_spec = self.probes_of(plan)
        paths = plan["data_stage"]
        name = plan["inputs_name"]
        self.folder, self.reports = Path(paths["work"]), Path(paths["reports"])
        self.output = Path(paths["input"])
        if trial:
            root = Path(paths["trial_root"])
            self.folder, self.reports = root / "work", root
            self.output = root / (name + inputs.MARK + ".zip")
        self.name = self.output.stem
        self.receipt_path = self.reports / "data-stage.json"
        self.excerpts = {
            f"probes/aam/{sid}.wav": sha for sid, sha in self.probe_spec["files"].items()
        }

    def probes_of(self, plan):
        """The config section that pins the parity excerpts."""
        return plan[self.source]["excerpts"]

    def write(self, **values):
        self.receipt.update(values)
        write_json(self.receipt_path, self.receipt)

    def check(self, number, problems, **values):
        """Record one check; any problem stops the stage."""
        row = dict(check=number, name=self.names[number], status="STOP" if problems else "pass")
        self.receipt["checks"].append(dict(row, **values))
        self.write()
        print(f"check {number} ({self.names[number]}): {row['status']}", flush=True)
        if problems:
            more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
            raise Stop("; ".join(problems[:5]) + more)

    def run(self):
        """Every check to the sealed input. Returns the receipt."""
        if self.receipt_path.exists() and read_json(self.receipt_path)["status"] == "complete":
            raise FileExistsError(f"The data stage is complete: {self.receipt_path}")
        for path in (self.folder, self.reports):
            path.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        self.receipt = dict(
            protocol=self.plan["protocol"],
            stage="data",
            rehearsal=self.trial,
            status="running",
            **{self.source + "_sha256": section_sha256(self.spec)},
            revision=git("rev-parse", "HEAD")[1],
            source_sha256_lf={path: lf_sha256(path) for path in self.sources},
            checks=[],
        )
        jobs = (
            (1, self.pins),
            (2, self.songs),
            (3, self.counts),
            (4, self.labels),
            (5, self.level),
            (6, self.overlap),
            (7, self.seal),
        )
        for number, job in jobs:
            try:
                job()
            except (Stop, ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
                kind = "" if isinstance(error, Stop) else type(error).__name__ + ": "
                reason = f"check {number} ({self.names[number]}): {kind}{error}"
                note = f"an error in our code or files, not a verdict on {self.about}"
                self.write(status="STOP", reason=reason, note=note)
                print(f"STOP: {reason}. This is {note}.", flush=True)
                return self.receipt
        self.write(status="complete", seconds=round(time.monotonic() - started, 1))
        return self.receipt

    def audit_pins(self):
        """The dataset's audit receipts and tables, after a check of every hash."""
        self.audit, self.tables = {}, {}
        for part, pin in self.spec["audit"].items():
            self.audit[part] = read_json(verified(pin["path"], pin["sha256_lf"], lf_sha256))
            if self.audit[part]["status"] != "complete":
                raise Stop(f"audit part {part} is not complete")
            if "table" in pin:
                path = verified(pin["table"], pin["table_sha256_lf"], lf_sha256)
                self.tables[part] = read_table(path)
        if self.audit["G"]["outcome"] != "ADMIT":
            raise Stop("the audit did not admit " + self.about)

    def pins(self):
        """1. Audit receipts A to G with their tables, annotation files, 93 chroma files."""
        self.audit_pins()
        self.notes, wrong = Path(self.spec["annotations"]["root"]), []
        for name, pin in self.spec["annotations"]["pins"].items():
            path = self.notes / name
            found = sha256_file(path) if path.is_file() else rwc.folder_digest(path, "*")
            wrong += [f"annotations differ from their pin: {name}"] if found != pin else []
        folder = Path(self.spec["chroma"]["folder"])
        for sid, pin in self.spec["chroma"]["files"].items():
            verified(folder / (sid + ".npz"), pin)
        sealed = {r["song"]: r["chroma_sha256"] for r in self.tables["C"]}
        wrong += [
            f"{sid}: chroma pin differs from the audit's"
            for sid, pin in self.spec["chroma"]["files"].items()
            if sealed.get(sid) != pin
        ]
        self.check(
            1,
            wrong,
            receipts=len(self.audit),
            annotations=len(self.spec["annotations"]["pins"]),
            chroma_files=len(self.spec["chroma"]["files"]),
        )

    def songs(self):
        """2. Exactly the pinned songs; every other one of the 100 is known by name."""
        self.ids = usable_songs(self.tables)
        absent = sorted({r["song"] for r in self.tables["A"]} - set(self.ids))
        problems = []
        if self.ids != sorted(self.spec["chroma"]["files"]) or len(self.ids) != self.spec["songs"]:
            problems.append(f"{len(self.ids)} usable songs, not the {self.spec['songs']} pinned")
        if absent != self.spec["absent"]:
            problems.append("absent songs: " + ", ".join(absent))
        self.check(2, problems, songs=len(self.ids), absent=absent)

    def counts(self):
        """3. Frames, windows and hours per type, with the audit's own label code."""
        folder, self.training, seconds = Path(self.spec["chroma"]["folder"]), {}, {}
        metadata = rwc.read_metadata(self.notes / "metadata.csv")
        self.durations = {sid: metadata[sid]["duration"] for sid in self.ids}
        for sid in self.ids:
            with np.load(folder / (sid + ".npz"), allow_pickle=False) as data:
                native = data["x"]
            segments = rwc.segments(rwc.read_chords(self.chords(sid)), self.durations[sid])
            x, y, _ = every_second(native, segments)
            self.training[sid], seconds[sid] = dict(x=x, y=y), kept_seconds(y)
        songs = inputs.training_songs(self.training)
        found = dict(
            songs_with_labels=len(songs),
            windows=len(inputs.Windows(songs, inputs.FRAMES, 0)),
            labelled_frames=sum(int((song["y"] >= 0).sum()) for song in songs.values()),
        )
        wanted = dict(
            songs_with_labels=self.spec["songs"],
            windows=self.spec["windows"],
            labelled_frames=self.spec["labelled_frames"],
        )
        problems = [f"{k}: {v}, not {wanted[k]}" for k, v in found.items() if v != wanted[k]]
        allowance = self.spec["hours_rounding_seconds_per_song"]
        problems += hours_problems(seconds, self.tables["D"], allowance)
        hours = {
            kind: round(sum(row[kind] for row in seconds.values()) / 3600, 4)
            for kind in next(iter(seconds.values()))
        }
        self.check(3, problems, **found, hours=hours)

    def chords(self, sid):
        return self.notes / "01_annotations_preprocessed/chords/RWC-P" / (sid + ".csv")

    def labels(self):
        """4. The second reader, which shares no code with the first."""
        durations = relabel.lengths(self.notes / "metadata.csv")
        different, frames = {}, 0
        for sid, song in self.training.items():
            again = relabel.frame_labels(self.chords(sid), durations[sid], song["x"])
            if again.shape != song["y"].shape:
                raise Stop(f"{sid}: the second reader gives another number of frames")
            frames += len(again)
            if count := int((again != song["y"]).sum()):
                different[sid] = count
        total = sum(different.values())
        problems = [f"{sid}: {count} different frames" for sid, count in different.items()]
        self.check(4, problems, frames=frames, different_frames=total)

    def level(self):
        """5. Median frame peak of all songs together, in F's own normalization."""
        songs = inputs.normalized(self.training, self.plan["normalization"])
        x = np.concatenate([song["x"] for song in songs.values()])
        y = np.concatenate([song["y"] for song in songs.values()])
        low, high = self.spec["allowed_level"]
        medians = {
            name: float(np.median(part.max(axis=1)))
            for name, part in (("all_frames", x), ("chord_frames", x[y > 0]))
        }
        problems = [f"{k}: {v:.3f}" for k, v in medians.items() if not low <= v <= high]
        self.check(5, problems, allowed=[low, high], median_peak=medians, frame_peaks=levels(x))

    def overlap(self):
        """6. The audit's own comparison with the 883 Billboard titles."""
        part, rule = self.audit["A"], self.spec["overlap"]
        shared = part["dropped_same_title_and_artist"] + part["same_title_only"]
        problems = []
        if part["compared_billboard_titles"] != rule["billboard_titles"]:
            problems.append(f"{part['compared_billboard_titles']} titles were compared")
        if len(shared) != rule["shared_titles"]:
            problems.append(f"{len(shared)} shared titles: {shared[:3]}")
        self.check(
            6,
            problems,
            compared_billboard_titles=part["compared_billboard_titles"],
            shared_titles=len(shared),
        )

    def probes(self):
        """The ten excerpts, their chroma and the tools that made it, from F-AAM-v1's ZIP."""
        spec = self.probe_spec
        path = verified(spec["archive"]["path"], spec["archive"]["sha256"])
        root, members = path.stem + "/", {}
        with zipfile.ZipFile(path) as archive:
            for name in (*self.excerpts, "probes/reference.npz"):
                members[name] = archive.read(root + name)
            head = json.loads(archive.read(root + "manifest.json"))
        pins = dict(self.excerpts, **{"probes/reference.npz": spec["reference_sha256"]})
        for name, raw in members.items():
            if hashlib.sha256(raw).hexdigest() != pins[name]:
                raise Stop("another hash than pinned in the old ZIP: " + name)
        return members, head["reference_tools"]

    def table(self):
        """One row per audited song; the reason names the audit's result."""
        parts = {p: {r["song"]: r["result"] for r in self.tables[p]} for p in ("C", "D", "E")}
        rows = []
        for sid in sorted(parts["C"]):
            used = sid in self.training
            labelled = int((self.training[sid]["y"] >= 0).sum()) if used else 0
            results = {
                name: parts[part].get(sid, "")
                for part, name in (("C", "file"), ("D", "timing"), ("E", "pitch"))
            }
            status = "used" if used else "excluded"
            rows.append(dict(song=sid, status=status, labelled_frames=labelled, **results))
        return rows

    def seal(self):
        """7. The cache and its ZIP, read back once finished."""
        cache = self.folder / "cache"
        if cache.exists():  # left by an earlier STOP; its content is computed again
            discard(cache)
        origin = dict(
            rehearsal=self.trial,
            audit={part: pin["sha256_lf"] for part, pin in self.spec["audit"].items()},
        )
        meta = inputs.write_cache(cache, self.plan, self.training, self.table(), origin)
        members, tools = self.probes()
        attribution = self.spec["attribution"] + "\n\n" + self.probe_spec["attribution"]
        head = dict(rights=RIGHTS, attribution=attribution, reference_tools=tools)
        # Built and checked in the work folder first: nothing unchecked reaches the export folder.
        draft = self.folder / self.output.name
        draft.unlink(missing_ok=True)
        sealed = inputs.seal_input(cache, members, head, self.plan, draft, SEALED)
        reference = self.probe_spec["reference_sha256"]
        self.publish(draft, sealed, meta, zip_problems(draft, self.name, self.excerpts, reference))

    def publish(self, draft, sealed, meta, problems):
        """Record check 7 and move the checked ZIP to the export folder."""
        self.check(7, problems, audio_files=len(self.excerpts), bytes=sealed["bytes"])
        if not self.output.exists():
            self.output.parent.mkdir(parents=True, exist_ok=True)
            draft.replace(self.output)
        elif sha256_file(self.output) != sealed["sha256"]:
            raise FileExistsError(f"Refusing to overwrite {self.output}")
        counts = {k: meta[k] for k in ("songs", "windows", "labelled_frames", "labelled_hours")}
        self.write(input=dict(sealed, path=self.output.as_posix(), **counts))


# Pins ----------------------------------------------------------------------------------------


def pins_from(receipt, archive, plan, source=SOURCE, cache="cache"):
    """The config's `inputs` values, from the receipt of this stage and the ZIP itself."""
    if receipt.get("rehearsal") is not False or receipt.get("status") != "complete":
        raise ValueError("Pins come only from a complete data stage, never from the trial")
    if (receipt["protocol"], receipt[source + "_sha256"]) != (
        plan["protocol"],
        section_sha256(plan[source]),
    ):
        raise ValueError("The receipt belongs to another protocol or recipe")
    if [row["status"] for row in receipt["checks"]] != ["pass"] * len(CHECKS):
        raise ValueError("Not every check of the data stage passed")
    return inputs.archive_pins(receipt, archive, plan, cache)


def main(description=__doc__, config=PLAN_RWC, kind=Stage, read=pins_from):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", nargs="?", choices=("data", "pin"), default="data")
    parser.add_argument("--plan", type=Path, default=config)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.stage == "pin":
        if args.trial:
            parser.error("pins never come from the trial")
        paths = plan["data_stage"]
        receipt = Path(paths["reports"]) / "data-stage.json"
        pins = inputs.pin(args.plan, receipt, Path(paths["input"]), read)
        print(json.dumps(pins, indent=2))
        return
    if not args.trial:
        require_source("HEAD")
    stage = kind(plan, args.trial)
    receipt = stage.run()
    print(json.dumps({k: receipt.get(k) for k in ("status", "reason", "input")}, indent=2))
    print("receipt:", stage.receipt_path)
    if receipt["status"] != "complete":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
