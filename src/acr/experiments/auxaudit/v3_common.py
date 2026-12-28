"""AUX-AUDIT-v3 (RWC-Pop): config, receipts and their order, protected data, worker pool."""

from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.clip_cache import section_sha256
from acr.experiments.auxaudit import common
from acr.experiments.f_aam.run import Clock, Halt
from acr.experiments.f_aux.cache import single_threaded

PROTOCOL = "aux-audit-v3"
CONFIG = Path("configs/auxaudit/aux-audit-v3.json")
CORPORA = ("guitarset", "swd", "billboard")
PROTECTED_PLAYER = "04"
NAMES = dict(
    A="a-labels",
    B0="b-code-check",
    B="b-meters",
    C="c-features",
    D="d-timing",
    E="e-pitch",
    F="f-sevenths",
    G="g-decision",
)
# The code whose change makes an earlier receipt worthless.
DATA, HERE = "src/acr/data/auxaudit/", "src/acr/experiments/auxaudit/"
METERS = (DATA + "meters.py", HERE + "v3_meters.py")
READERS = (DATA + "rwc.py", HERE + "v3_audit.py")
SOURCES = dict(
    A=READERS,
    B0=METERS,
    B=METERS,
    C=(*READERS, "src/acr/data/nnls.py", "src/acr/experiments/f_aux/cache.py"),
    D=(METERS[0], *READERS),
    E=(DATA + "pitch.py", HERE + "pitch_check.py", *READERS),
    F=(METERS[0], *READERS),
    G=(HERE + "v3_decide.py",),
)


class Stopped(Exception):
    """A pin or file check ends the audit without a verdict (outcome INVALID)."""


def load(path=CONFIG):
    """The locked config; the GuitarSet control comes from the pinned v1.2.1 config."""
    cfg = common.load(path)
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("Not the AUX-AUDIT-v3 config")
    control = read_json(cfg["base_configs"]["v1.2.1"]["path"])["guitarset"]
    return dict(cfg, guitarset=control)


# Receipts ------------------------------------------------------------------------------------


def git(*arguments):
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.rstrip() if result.returncode == 0 else None


def receipt_path(cfg, part, suffix=".json"):
    return Path(cfg["layout"]["reports_root"]) / (NAMES[part] + suffix)


def identity(cfg, part):
    """What a receipt depends on: the shared rules, its own rules and its code."""
    rules = "B" if part == "B0" else part
    return dict(
        shared_sha256=section_sha256(cfg["shared"]),
        rules_sha256=section_sha256(cfg["parts"][rules]),
        source_sha256_lf={path: lf_sha256(path) for path in SOURCES[part]},
    )


def write_receipt(cfg, part, status, clock=None, needs=(), rows=None, **found):
    """The receipt of one part. `rows` go into a table next to it: numbers and song ids only."""
    path = receipt_path(cfg, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = receipt_path(cfg, part, ".csv")
        write_rows(table, rows)
        found["table"] = dict(path=table.as_posix(), sha256_lf=lf_sha256(table))
    changed = git("status", "--porcelain", "--untracked-files=all", "--", "src", "configs")
    receipt = dict(
        protocol=PROTOCOL,
        part=part,
        status=status,
        identity=identity(cfg, part),
        needs={name: sha256_file(receipt_path(cfg, name)) for name in needs},
        revision=git("rev-parse", "HEAD"),
        uncommitted_source=[line[3:] for line in (changed or "").splitlines()],
        seconds=round(clock.spent() - clock.before, 1) if clock else None,
        **found,
    )
    write_json(path, receipt)
    print(f"part {part}: {status}, receipt {path.as_posix()}", flush=True)
    return receipt


def require(cfg, *parts):
    """Finished receipts of earlier parts, made with the present rules, code and receipts."""
    result = {}
    for part in parts:
        path = receipt_path(cfg, part)
        if not path.is_file():
            raise ValueError(f"Part {part} has no receipt yet: {path.as_posix()}")
        receipt = read_json(path)
        if receipt["status"] != "complete":
            raise ValueError(f"Part {part} is not complete: {receipt['status']}")
        if receipt["identity"] != identity(cfg, part):
            raise ValueError(f"Part {part} was made with other rules or other code")
        for name, sha in receipt["needs"].items():
            if sha256_file(receipt_path(cfg, name)) != sha:
                raise ValueError(f"Part {part} was made from another receipt of part {name}")
        table = receipt.get("table")
        if table and lf_sha256(table["path"]) != table["sha256_lf"]:
            raise ValueError("Table differs from its receipt: " + table["path"])
        result[part] = receipt
    return result


def refuse_repeat(cfg, part):
    path = receipt_path(cfg, part)
    if path.is_file() and read_json(path)["status"] == "complete":
        raise FileExistsError("This part is complete; refusing to overwrite " + path.as_posix())


def read_table(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# Trusted songs, train role only --------------------------------------------------------------


def billboard_split(cfg):
    path = cfg["shared"]["billboard_split"]
    if lf_sha256(path) != cfg["shared"]["billboard_split_sha256_lf"]:
        raise ValueError("The Billboard split differs from its pin")
    return read_table(path)


class TrainSongs:
    """F's cached chroma of training recordings. Every other role is refused by code."""

    def __init__(self, cfg, corpus):
        spec = cfg["shared"]["caches"]
        self.corpus, self.folder = corpus, Path(spec["root"]) / corpus
        path = self.folder / "metadata.json"
        if sha256_file(path) != spec["metadata_sha256"][corpus]:
            raise ValueError("Song cache differs from its pin: " + corpus)
        meta = read_json(path)
        self.hashes, roles = meta["artifact_sha256"], meta["identity"]["roles"]
        self.ids = sorted(rid for rid, role in roles.items() if role == "train")
        if corpus == "guitarset" and any(rid[:2] == PROTECTED_PLAYER for rid in self.ids):
            raise ValueError("GuitarSet player 04 is protected")
        if corpus == "billboard":
            rows = billboard_split(cfg)
            train = {row["id"] for row in rows if row["partition"] == "train_labeled"}
            if not set(self.ids) <= train:
                raise ValueError("The Billboard cache calls a non-training song a training song")

    def __getitem__(self, rid):
        """(frame times, raw 24-bin chroma, label frames)."""
        if rid not in self.ids:
            raise ValueError(f"Not a training recording of {self.corpus}: {rid}")
        path = self.folder / (rid + ".npz")
        if sha256_file(path) != self.hashes[path.name]:
            raise ValueError("Cached song changed: " + path.name)
        with np.load(path, allow_pickle=False) as data:
            return data["times"], data["x"], data["y"]


# Work ----------------------------------------------------------------------------------------


def clock(cfg):
    """Computing seconds of all parts together, against the hard limit."""
    folder = Path(cfg["layout"]["work"])
    folder.mkdir(parents=True, exist_ok=True)
    return Clock(folder / "clock.json", cfg["compute"]["cap_seconds"])


def worker_count(cfg):
    return max(1, min(cfg["compute"]["workers"], (os.cpu_count() or 1) - 2))


def pooled(function, tasks, workers, label, clock):
    """Results in task order; the clock is checked after each one."""
    started, step, results = time.monotonic(), max(1, len(tasks) // 5), []

    def add(result):
        results.append(result)
        clock.check()
        if len(results) % step == 0 or len(results) == len(tasks):
            print(
                f"{label}: {len(results)}/{len(tasks)}, {time.monotonic() - started:.0f} s",
                flush=True,
            )

    if workers <= 1 or len(tasks) < 2:
        for task in tasks:
            add(function(task))
        return results
    with single_threaded(), ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            for result in pool.map(function, tasks):
                add(result)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return results
