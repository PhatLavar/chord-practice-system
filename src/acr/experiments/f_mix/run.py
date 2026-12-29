"""F-MIX-v1 section 6: F-RWC-v1's RWC cache and the audited BPSD chroma to one PRIVATE input.

    python -I -m acr.experiments.f_mix.run            # after the commit: the receipt that counts
    python -I -m acr.experiments.f_mix.run --trial    # the same checks, marked and kept apart
    python -I -m acr.experiments.f_mix.run pin        # fill the config's pins from the receipt

No audio is opened, neither RWC's nor BPSD's: both chromas were made and sealed by their audits.
Both sets are admitted, so a STOP means an error in our code or files and is no verdict on them.
"""

from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from acr.common.hashing import lf_sha256
from acr.data.auxaudit import rwc
from acr.data.auxaudit.archive import file_digests
from acr.data.windows import Windows
from acr.experiments.auxaudit import v3_common, v4_common, v4_data
from acr.experiments.auxaudit.v3_audit import every_second, kept_seconds
from acr.experiments.f_aam import inputs
from acr.experiments.f_aam.run import discard
from acr.experiments.f_aux.cache import seal
from acr.experiments.f_aux.check import levels
from acr.experiments.f_aux.protocol import PLAN_MIX, PLAN_RWC, load_plan, source_inputs
from acr.experiments.f_mix import relabel
from acr.experiments.f_mix.draws import piece_of
from acr.experiments.f_rwc import run as base
from acr.experiments.f_rwc.run import Stop, hours_problems, verified, zip_problems
from acr.vocabulary import QUALITIES

SOURCE = "bpsd"
SEALED = (2026, 12, 29)
RIGHTS = (
    "PRIVATE and NON-COMMERCIAL: only for this study. Holds features and labels of RWC-Pop and of "
    "BPSD v3, no RWC or BPSD audio, and ten short excerpts of AAM; keep the dataset private and "
    "keep ATTRIBUTION.txt with it."
)
CACHE_FILES = tuple(
    f"{source}/{name}"
    for source in ("rwc", SOURCE)
    for name in ("metadata.json", source + ".npz", "songs.csv", "windows.json")
)
SOURCES = tuple(
    "src/acr/" + name
    for name in (
        "experiments/f_mix/run.py",
        "experiments/f_mix/relabel.py",
        "experiments/f_mix/draws.py",
        "experiments/f_rwc/run.py",
        "experiments/f_aam/inputs.py",
        "experiments/auxaudit/v3_audit.py",
        "experiments/auxaudit/v4_data.py",
        "data/auxaudit/bpsd.py",
        "data/windows.py",
        "vocabulary.py",
    )
)
NAMED = re.compile("beethoven|sonata", re.IGNORECASE)


def usable_recordings(tables):
    """Recordings with the result "ok" in parts C, D, E and G and labels that were not moved."""
    ok = [
        {
            r["recording"]
            for r in tables[part]
            if r["result"] == "ok" and float(r.get("move", 0)) == 0
        }
        for part in "CDEG"
    ]
    return sorted(set.intersection(*ok))


def ignore_type(y, name):
    """(labels without one chord type, frames that lost their label)."""
    lost = (y > 0) & ((y - 1) % len(QUALITIES) == QUALITIES.index(name))
    return np.where(lost, rwc.IGNORE, y), int(lost.sum())


def each_work_once(seconds):
    """{type: hours}; the versions of one work share one weight. seconds: {recording: {type: s}}."""
    versions, total = Counter(map(piece_of, seconds)), Counter()
    for recording, kinds in seconds.items():
        for kind, value in kinds.items():
            total[kind] += value / versions[piece_of(recording)] / 3600
    return dict(total)


class Stage(base.Stage):
    source, about, sources = SOURCE, "RWC or BPSD", SOURCES
    names = dict(base.CHECKS) | {2: "Recordings"}

    def __init__(self, plan, trial=False):
        super().__init__(plan, trial)
        self.cache = self.folder / "cache"
        self.view = source_inputs(plan)[SOURCE][0]

    def probes_of(self, plan):
        """The ten excerpts are taken from F-RWC-v1's ZIP, under that study's pins."""
        self.rwc_plan = load_plan(PLAN_RWC)
        return self.rwc_plan["rwc"]["excerpts"]

    def pins(self):
        """1. F-RWC-v1's ZIP with every file in it; BPSD's audit, archive and 124 chroma files."""
        self.audit_pins()
        audit_plan = verified(
            *(self.spec["audit_config"][k] for k in ("path", "sha256_lf")), lf_sha256
        )
        self.rwc_members()
        archive, wrong = self.spec["archive"], []
        found = dict(zip(("md5", "sha256"), file_digests(archive["path"])))
        wrong += [f"BPSD's ZIP: another {k}" for k, v in found.items() if v != archive[k]]
        try:
            self.dataset = v4_data.Bpsd(v4_common.load(audit_plan))
        except v3_common.Stopped as error:
            raise Stop(f"BPSD's {error}") from error
        folder = Path(self.spec["chroma"]["folder"])
        sealed = {r["recording"]: r["chroma_sha256"] for r in self.tables["C"]}
        for rid, pin in self.spec["chroma"]["files"].items():
            verified(folder / (rid + ".npz"), pin)
            if sealed.get(rid) != pin:
                wrong.append(f"{rid}: chroma pin differs from the audit's")
        self.check(
            1,
            wrong,
            receipts=len(self.audit),
            rwc_files=len(self.old),
            chroma_files=len(self.spec["chroma"]["files"]),
            archive_sha256=found["sha256"],
        )

    def rwc_members(self):
        """{member: bytes} of F-RWC-v1's ZIP; its cache goes into the new one byte for byte."""
        pins, self.old = self.rwc_plan["inputs"], {}
        path = Path(self.rwc_plan["data_stage"]["input"])
        root = verified(path, pins["zip_sha256"]).stem + "/"
        with zipfile.ZipFile(path) as archive:
            for full in archive.namelist():
                self.old[full.removeprefix(root)] = archive.read(full)
        manifest = self.old.pop("manifest.json")
        if hashlib.sha256(manifest).hexdigest() != pins["manifest_sha256"]:
            raise Stop("F-RWC-v1's manifest differs from its pin")
        self.head = json.loads(manifest)
        listed = {row["member"]: row["sha256"] for row in self.head["files"]}
        found = {name: hashlib.sha256(raw).hexdigest() for name, raw in self.old.items()}
        if found != listed:
            raise Stop("F-RWC-v1's ZIP differs from its manifest")

    def songs(self):
        """2. Exactly the pinned recordings, and by name the ones that are left out."""
        spec = self.spec
        self.ids = usable_recordings(self.tables)
        works = sorted(set(map(piece_of, self.ids)))
        every = {f"{work}_{version}" for work in works for version in spec["versions"]}
        absent, problems = sorted(every - set(self.ids)), []
        pinned = sorted(spec["chroma"]["files"])
        if self.ids != pinned or len(self.ids) != spec["recordings"] or set(self.ids) - every:
            problems.append(f"{len(self.ids)} usable recordings, not the pinned ones")
        if len(works) != spec["works"]:
            problems.append(f"{len(works)} works")
        if absent != spec["absent"]:
            problems.append("absent recordings: " + ", ".join(absent))
        self.check(2, problems, recordings=len(self.ids), works=len(works), absent=absent)

    def silences(self):
        """{recording: (start, end)} of inserted silence in the audio, from the audit's receipt."""
        return {
            row["recording"]: row["in_the_audio"] for row in self.audit["C"]["inserted_silence"]
        }

    def counts(self):
        """3. RWC's pinned counts; BPSD's frames, windows and hours with the audit's label code."""
        self.write_rwc()
        pool = inputs.load(self.cache / "rwc", self.rwc_plan)[0]["rwc"]  # stops on any other count
        self.durations = {r["recording"]: float(r["duration"]) for r in self.tables["C"]}
        heard, rule = self.silences(), self.spec["ignored"]
        self.training, before, after, lost = {}, {}, {}, 0
        for rid in self.ids:
            native = self.native(rid)
            facts = dict(zero_runs=[heard[rid]] if rid in heard else [])
            segments = self.dataset.segments(rid, 0.0, self.durations[rid], facts)
            x, y, _ = every_second(native, segments)
            before[rid] = kept_seconds(y)
            y, count = ignore_type(y, rule["type"])
            self.training[rid], after[rid], lost = dict(x=x, y=y), kept_seconds(y), lost + count
        songs = inputs.training_songs(self.training)
        found = dict(
            recordings=len(songs),
            windows=len(Windows(songs, inputs.FRAMES, 0)),
            labelled_frames=sum(int((song["y"] >= 0).sum()) for song in songs.values()),
        )
        problems = [f"{k}: {v}, not {self.spec[k]}" for k, v in found.items() if v != self.spec[k]]
        if lost != rule["frames"]:
            problems.append(f"{lost} frames of {rule['type']}, not {rule['frames']}")
        timing = [dict(row, song=row["recording"]) for row in self.tables["D"]]
        allowance = self.spec["hours_rounding_seconds_per_recording"]
        problems += hours_problems(before, timing, allowance)
        hours = each_work_once(after)
        once = dict(labelled=sum(hours.values()), dominant=hours["7"])
        wanted = self.spec["hours_each_work_once"]
        problems += [
            f"{k}: {v:.4f} h, not {wanted[k]}" for k, v in once.items() if round(v, 3) != wanted[k]
        ]
        self.check(
            3,
            problems,
            **found,
            ignored_frames={rule["type"]: lost},
            hours_each_work_once={k: round(v, 4) for k, v in hours.items()},
            labelled_hours_each_work_once=round(once["labelled"], 4),
            rwc=dict(
                songs=len(pool.songs),
                windows=len(pool),
                labelled_frames=sum(int((s["y"] >= 0).sum()) for s in pool.songs.values()),
            ),
        )

    def native(self, rid):
        path = Path(self.spec["chroma"]["folder"]) / (rid + ".npz")
        with np.load(path, allow_pickle=False) as data:
            return data["x"]

    def write_rwc(self):
        """F-RWC-v1's cache as it was; what an earlier STOP left behind is removed first."""
        for source in ("rwc", SOURCE):
            if (self.cache / source).exists():
                discard(self.cache / source)
        (self.cache / "rwc").mkdir(parents=True)
        for name, raw in self.old.items():
            if name.startswith("cache/"):
                (self.cache / "rwc" / name.removeprefix("cache/")).write_bytes(raw)

    def labels(self):
        """4. The second reader, which shares no code with the first."""
        tables, heard = relabel.Tables(self.spec["archive"]["path"]), self.silences()
        different, frames = {}, 0
        try:
            for rid, song in self.training.items():
                again = tables.frame_labels(rid, self.durations[rid], song["x"], heard)
                if again.shape != song["y"].shape:
                    raise Stop(f"{rid}: the second reader gives another number of frames")
                frames += len(again)
                if count := int((again != song["y"]).sum()):
                    different[rid] = count
        finally:
            tables.close()
        problems = [f"{rid}: {count} different frames" for rid, count in different.items()]
        self.check(4, problems, frames=frames, different_frames=sum(different.values()))

    def level(self):
        """5. Median frame peak in F's own normalization: all recordings, and each version."""
        songs = inputs.normalized(self.training, self.plan["normalization"])
        low, high = self.spec["allowed_level"]
        medians = {}
        for name in ("all", *self.spec["versions"]):
            part = [s for rid, s in songs.items() if name in ("all", self.dataset.group(rid))]
            peaks = np.concatenate([song["x"] for song in part]).max(axis=1)
            chords = np.concatenate([song["y"] for song in part]) > 0
            medians[name] = dict(
                all_frames=float(np.median(peaks)), chord_frames=float(np.median(peaks[chords]))
            )
        problems = [
            f"{name}, {frames}: {value:.3f}"
            for name, row in medians.items()
            for frames, value in row.items()
            if not low <= value <= high
        ]
        everything = np.concatenate([song["x"] for song in songs.values()])
        self.check(
            5, problems, allowed=[low, high], median_peak=medians, frame_peaks=levels(everything)
        )

    def overlap(self):
        """6. The works against every Billboard title; no other field of those songs is used."""
        titles = {
            row["id"]: row["title"] for row in v3_common.billboard_split(v4_common.load()["v3"])
        }
        works = {piece_of(rid): (self.dataset.title(rid), "") for rid in self.ids}
        pairs = rwc.overlap(works, {number: (title, "") for number, title in titles.items()})
        shared = [list(pair) for part in pairs for pair in part]
        named = sorted(title for title in titles.values() if NAMED.search(title))
        rule, problems = self.spec["overlap"], []
        if len(titles) != rule["billboard_titles"]:
            problems.append(f"{len(titles)} titles were compared")
        if len(shared) != rule["shared_titles"] or self.audit["A"][AUDIT_TITLES]:
            problems.append(f"{len(shared)} shared titles: {shared[:3]}")
        if named:
            problems.append(f"titles that name Beethoven or a sonata: {named[:3]}")
        self.check(
            6,
            problems,
            works=len(works),
            compared_billboard_titles=len(titles),
            shared_titles=len(shared),
            titles_naming_beethoven_or_a_sonata=len(named),
        )

    def table(self):
        """One row per audited recording; the reason names the audit's result."""
        rows = []
        for row in sorted(self.tables["G"], key=lambda r: r["recording"]):
            rid = row["recording"]
            used = rid in self.training
            rows.append(
                dict(
                    recording=rid,
                    work=piece_of(rid),
                    status="used" if used else "excluded",
                    labelled_frames=int((self.training[rid]["y"] >= 0).sum()) if used else 0,
                    audit=row["result"],
                )
            )
        return rows

    def seal(self):
        """7. Both caches in one ZIP, read back once finished."""
        origin = dict(
            rehearsal=self.trial,
            audit={part: pin["sha256_lf"] for part, pin in self.spec["audit"].items()},
        )
        meta = inputs.write_cache(
            self.cache / SOURCE, self.view, self.training, self.table(), origin
        )
        members = {name: self.old[name] for name in (*self.excerpts, "probes/reference.npz")}
        for path in sorted(self.cache.rglob("*")):
            if path.is_file():
                members["cache/" + path.relative_to(self.cache).as_posix()] = path.read_bytes()
        credits = [self.rwc_plan["rwc"]["attribution"], self.spec["attribution"]]
        attribution = "\n\n".join([*credits, self.probe_spec["attribution"]])
        members["ATTRIBUTION.txt"] = (attribution + "\n").encode()
        head = dict(
            name=self.name,
            protocol=self.plan["protocol"],
            rehearsal=self.trial,
            rights=RIGHTS,
            attribution=attribution,
            reference_tools=self.head["reference_tools"],
        )
        # Built and checked in the work folder first: nothing unchecked reaches the export folder.
        draft = self.folder / self.output.name
        draft.unlink(missing_ok=True)
        sealed = seal(head, members, draft, SEALED)
        reference = self.probe_spec["reference_sha256"]
        problems = zip_problems(draft, self.name, self.excerpts, reference, CACHE_FILES)
        problems += self.changed_rwc_files(draft)
        self.publish(draft, sealed, meta, problems)

    def changed_rwc_files(self, draft):
        """RWC's four files inside the new ZIP against F-RWC-v1's."""
        wrong = []
        with zipfile.ZipFile(draft) as archive:
            for name in (n.removeprefix("rwc/") for n in CACHE_FILES if n.startswith("rwc/")):
                if archive.read(f"{self.name}/cache/rwc/{name}") != self.old["cache/" + name]:
                    wrong.append("RWC's file differs from F-RWC-v1's: " + name)
        return wrong


AUDIT_TITLES = "same_title_as_a_billboard_training_song"
PINS = partial(base.pins_from, source=SOURCE, cache="cache/" + SOURCE)


if __name__ == "__main__":
    base.main(__doc__, PLAN_MIX, Stage, PINS)
