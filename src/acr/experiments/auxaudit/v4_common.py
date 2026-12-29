"""AUX-AUDIT-v4 (JazzSAMBA and BPSD v3): config, receipts per dataset, and the gate of part B.

v3's rules hold unless the v4 config says otherwise, so v3's own config is loaded with it.
"""

import hashlib
from pathlib import Path
import time

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit.meters import FROM_A_TO_C
from acr.data.clip_cache import section_sha256
from acr.experiments.auxaudit import common, v3_common
from acr.experiments.auxaudit.v3_common import Halt, git, read_table
from acr.experiments.f_aam.run import Clock

PROTOCOL = "aux-audit-v4"
CONFIG = Path("configs/auxaudit/aux-audit-v4.json")
DATASETS = ("jazzsamba", "bpsd")
METERS = "B"
NAMES = dict(
    B="b-meters",
    download="0-download",
    A="a-labels",
    C="c-files",
    D="d-timing",
    E="e-pitch",
    F="f-played",
    G="g-decision",
)
# Finished parts that a part of a dataset needs. Part B comes before all of them.
NEEDS = dict(
    download=(),
    A=("download",),
    C=("download", "A"),
    D=("download", "C"),
    E=("download", "C", "D"),
    F=("download", "C", "D", "E"),
    G=("download", "A", "C", "D", "E", "F"),
)
# The code whose change makes an earlier receipt worthless.
DATA, HERE = "src/acr/data/auxaudit/", "src/acr/experiments/auxaudit/"
SHARED_METERS = (
    DATA + "meters.py",
    DATA + "played.py",
    DATA + "pitch.py",
    HERE + "pitch_check.py",
    HERE + "v3_meters.py",
)
READERS = (DATA + "midi.py", DATA + "rwc.py", DATA + "jazzsamba.py", DATA + "bpsd.py")
AUDIT = (*SHARED_METERS, *READERS, HERE + "v3_audit.py", HERE + "v4_data.py", HERE + "v4_audit.py")
FEATURES = ("src/acr/data/nnls.py", "src/acr/experiments/f_aux/cache.py")
SOURCES = dict(
    B=(*SHARED_METERS, DATA + "midi.py", DATA + "rwc.py", HERE + "v4_meters.py"),
    download=(DATA + "remote.py", HERE + "v4_download.py"),
    A=AUDIT,
    C=(*AUDIT, *FEATURES),
    D=AUDIT,
    E=(*AUDIT, *FEATURES),
    F=AUDIT,
    G=(HERE + "v4_decide.py",),
)


def load(path=CONFIG):
    """The locked config with v3's config under `v3`."""
    cfg = common.load(path)
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("Not the AUX-AUDIT-v4 config")
    return dict(cfg, v3=v3_common.load(cfg["base_configs"]["v3"]["path"]))


def members(cfg, dataset):
    """The pinned ZIP directory entries of one dataset, with whole numbers."""
    pin = cfg["members"]
    if lf_sha256(pin["path"]) != pin["sha256_lf"]:
        raise ValueError("The member list differs from its pin")
    whole = ("size", "packed", "crc", "at", "type", "until")
    return [
        dict(row, **{k: int(row[k]) for k in whole})
        for row in read_table(pin["path"])
        if row["dataset"] == dataset
    ]


# Receipts ------------------------------------------------------------------------------------


def receipt_path(cfg, part, dataset=None, suffix=".json"):
    root = Path(cfg["layout"]["reports_root"])
    return (root / dataset if part != METERS else root) / (NAMES[part] + suffix)


def identity(cfg, part, dataset=None):
    """What a receipt depends on: shared rules, the dataset's rules, its own rules and its code."""
    return dict(
        shared_sha256=section_sha256(dict(cfg["shared"], members=cfg["members"])),
        dataset_sha256=section_sha256(cfg["datasets"][dataset]) if dataset else None,
        rules_sha256=section_sha256(cfg["parts"].get(part, {})),
        source_sha256_lf={path: lf_sha256(path) for path in SOURCES[part]},
    )


def write_receipt(cfg, part, status, dataset=None, clock=None, rows=None, **found):
    """The receipt of one part. `rows` go into a table next to it: numbers and names only."""
    path = receipt_path(cfg, part, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = receipt_path(cfg, part, dataset, ".csv")
        write_rows(table, rows)
        found["table"] = dict(path=table.as_posix(), sha256_lf=lf_sha256(table))
    needed = [(name, dataset) for name in NEEDS.get(part, ())]
    needed += [(METERS, None)] if part != METERS else []
    changed = git("status", "--porcelain", "--untracked-files=all", "--", "src", "configs")
    receipt = dict(
        protocol=PROTOCOL,
        part=part,
        dataset=dataset,
        status=status,
        identity=identity(cfg, part, dataset),
        needs={
            name: sha256_file(receipt_path(cfg, name, where))
            for name, where in needed
            if receipt_path(cfg, name, where).is_file()
        },
        revision=git("rev-parse", "HEAD"),
        uncommitted_source=[line[3:] for line in (changed or "").splitlines()],
        seconds=round(clock.spent() - clock.before, 1) if clock else None,
        **found,
    )
    write_json(path, receipt)
    print(f"{dataset or 'meters'} {part}: {status}, receipt {path.as_posix()}", flush=True)
    return receipt


def require(cfg, part, dataset=None):
    """The finished receipt of one part, made with the present rules, code and receipts."""
    path = receipt_path(cfg, part, dataset)
    if not path.is_file():
        raise ValueError(f"Part {part} has no receipt yet: {path.as_posix()}")
    receipt = read_json(path)
    if receipt["status"] != "complete":
        raise ValueError(f"Part {part} is not complete: {receipt['status']}")
    if receipt["identity"] != identity(cfg, part, dataset):
        raise ValueError(f"Part {part} was made with other rules or other code")
    for name, sha in receipt["needs"].items():
        if sha256_file(receipt_path(cfg, name, None if name == METERS else dataset)) != sha:
            raise ValueError(f"Part {part} was made from another receipt of part {name}")
    table = receipt.get("table")
    if table and lf_sha256(table["path"]) != table["sha256_lf"]:
        raise ValueError("Table differs from its receipt: " + table["path"])
    return receipt


def refuse_repeat(cfg, part, dataset=None):
    path = receipt_path(cfg, part, dataset)
    if path.is_file() and read_json(path)["status"] == "complete":
        raise FileExistsError("This part is complete; refusing to overwrite " + path.as_posix())


def gate(cfg, part, dataset):
    """Receipts before a candidate part. Nothing of a candidate is touched before this returns.

    Part B must be complete, made with the present code, and valid for every meter that the dataset
    needs.
    """
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset: " + str(dataset))
    refuse_repeat(cfg, part, dataset)
    receipts = {METERS: require(cfg, METERS)}
    valid = receipts[METERS]["valid"]
    missing = [name for name in cfg["datasets"][dataset]["needs"] if valid.get(name) is not True]
    if missing:
        raise ValueError(f"Part B is not valid for {dataset}: {', '.join(missing)}")
    return receipts | {name: require(cfg, name, dataset) for name in NEEDS[part]}


def table_rows(receipt):
    """{recording: row} of the table next to a receipt; no table means no recording."""
    if "table" not in receipt:
        return {}
    return {row["recording"]: row for row in read_table(receipt["table"]["path"])}


# Trusted JAAH chroma -------------------------------------------------------------------------


def files_digest(paths):
    """One hash over the names and hashes of files."""
    lines = [f"{path.name} {sha256_file(path)}\n" for path in sorted(paths)]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


class Jaah:
    """JAAH's published 12-bin chroma, put into the layout of F's 24 bins, with project labels."""

    def __init__(self, cfg):
        spec = cfg["shared"]["jaah"]
        self.folder, self.step = Path(spec["root"]), spec["frame_seconds"]
        found = sorted(self.folder.glob("*.npz"))
        events = self.folder / "events.json"
        if len(found) != spec["recordings"] or files_digest([*found, events]) != spec["sha256"]:
            raise ValueError("The JAAH files differ from their pin")
        self.events = {}
        for name, _, _, first, end, label in read_json(events):
            self.events.setdefault(name, []).append((first, end, label))
        self.ids = sorted(self.events)

    def __getitem__(self, name):
        """(frame times, chroma, label frames). JAAH's bins start at C and F's at A."""
        with np.load(self.folder / (name + ".npz"), allow_pickle=False) as data:
            x = next(data[key] for key in data.files if data[key].ndim == 2)
        x = np.roll(x if x.shape[1] == 12 else x.T, 12 - FROM_A_TO_C, axis=1)
        y = np.full(len(x), -100)
        for first, end, label in self.events[name]:
            y[first:end] = label
        return np.arange(len(x)) * self.step, np.c_[x, np.zeros_like(x)], y


# Work ----------------------------------------------------------------------------------------


def patiently(action):
    """Two lanes touch the same small files; Windows refuses that for an instant."""
    for _ in range(50):
        try:
            return action()
        except PermissionError:
            time.sleep(0.05)
    return action()


class SharedClock(Clock):
    """Computing seconds of one lane; the limit holds for all lanes together.

    Part B and the two datasets have a lane each, so they can run side by side.
    """

    def __init__(self, folder, lane, cap):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        super().__init__(folder / f"clock-{lane}.json", cap)

    def others(self):
        """Seconds of the other lanes."""
        lanes = [path for path in self.folder.glob("clock-*.json") if path != self.path]
        return sum(patiently(lambda path=path: read_json(path))["seconds"] for path in lanes)

    def check(self):
        patiently(lambda: write_json(self.path, dict(seconds=self.spent())))
        if self.spent() + self.others() > self.cap:
            raise Halt("TOO SLOW", f"the local limit of {self.cap / 3600:g} h is used up")


def clock(cfg, dataset=None):
    folder = Path(cfg["layout"]["work"])
    return SharedClock(folder, dataset or "meters", cfg["compute"]["cap_seconds"])


def work_folder(cfg, dataset, name):
    folder = Path(cfg["layout"]["work"]) / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
