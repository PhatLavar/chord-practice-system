"""Shared AUX-AUDIT-v1 driver pieces: config, stop-at-first-failure ledger, A0/A1, writers."""

from pathlib import Path

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit.archive import file_digests, integrity, members, safe_unpack

CONFIG = Path("configs/auxaudit/aux-audit-v1.json")
API_DIR = Path("data/raw/aux/zenodo-api")
LATER = (
    "aux-audit-v1.2",
    "aux-audit-v1.2.1",
    "aux-audit-v1.2.2",
    "aux-audit-v2",
    "aux-audit-v2.2",
    "aux-audit-v2.3",
    "aux-audit-v3",
    "aux-audit-v4",
)
CHECKS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")


def load(path=CONFIG):
    cfg = read_json(path)
    if cfg["protocol"] == "aux-audit-v1":
        return cfg
    if cfg["protocol"] in LATER:
        # v1.2 and v1.2.1 replace A8, v1.2.2 corrects the AAM A4 run,
        # v2, v2.2 and v2.3 audit SECD and isolated-guitar-chords, v3 audits RWC-Pop and v4 audits
        # JazzSAMBA and BPSD: labels, dataset rules and the GuitarSet control come from the pinned
        # earlier configs.
        for pin in cfg["base_configs"].values():
            if lf_sha256(pin["path"]) != pin["sha256_lf"]:
                raise ValueError("Base config differs from its pin: " + pin["path"])
        return dict(cfg, v11=load(cfg["base_configs"]["v1.1"]["path"]))
    if cfg["protocol"] != "aux-audit-v1.1":
        raise ValueError("Not an AUX-AUDIT-v1, v1.1, v1.2.x or v2.x config")
    # v1.1 amends v1: dataset specs come from the pinned base config, thresholds must agree.
    base_path = Path(cfg["base_config"]["path"])
    if lf_sha256(base_path) != cfg["base_config"]["sha256_lf"]:
        raise ValueError("Base AUX-AUDIT-v1 config differs from its pin")
    base = read_json(base_path)
    if base["thresholds"] != cfg["thresholds"]:
        raise ValueError("v1.1 thresholds must equal the v1 thresholds")
    return dict(cfg, datasets=base["datasets"], zenodo_capture=base["zenodo_capture"])


def stem(key):
    for suffix in (".tar.gz", ".zip"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    raise ValueError("Unexpected archive name: " + key)


def where(cfg, name, dataset, **extra):
    return Path(cfg["layout"][name].format(dataset=dataset, **extra))


class Ledger:
    """Runs checks in protocol order and stops a dataset at its first hard failure."""

    def __init__(self):
        self.status = dict.fromkeys(CHECKS, "not run")
        self.stopped_at = None
        self.masks = []
        self.results = {}

    def run(self, check, function):
        if self.stopped_at:
            self.results[check] = dict(status="not run", reason=f"stopped at {self.stopped_at}")
            return None
        print("running", check, flush=True)
        result = function()
        print(check, result["status"], flush=True)
        self.status[check] = result["status"]
        self.results[check] = result
        if result["status"] == "fail":
            self.stopped_at = check
        if result["status"] == "mask":
            self.masks.append(result["mask"])
        return result

    def pending(self, check, reason):
        if self.stopped_at:
            self.results[check] = dict(status="not run", reason=f"stopped at {self.stopped_at}")
            return False
        self.status[check] = "pending"
        self.results[check] = dict(status="pending", reason=reason)
        return True

    def summary(self):
        if self.stopped_at:
            decision = "REJECT"
        elif any(s == "pending" for s in self.status.values()):
            decision = "pending (A7/A8 not yet returned)"
        elif self.masks:
            decision = "ADMIT-WITH-MASK"
        else:
            decision = "ADMIT"
        return dict(
            status=self.status,
            stopped_at=self.stopped_at,
            masks_triggered=self.masks,
            mechanical_decision_so_far=decision,
        )


def provenance(cfg, dataset):
    """A0: licence, publisher MD5 (captured before download) vs local MD5, SHA-256, integrity."""
    spec = cfg["datasets"][dataset]
    pins = cfg["zenodo_capture"]["api_json_sha256"]
    records = {}
    for record, meta in spec["records"].items():
        api = API_DIR / f"{record}.json"
        api_sha = sha256_file(api)
        if api_sha != pins[record]:
            raise ValueError("Captured Zenodo API JSON differs from its pin: " + record)
        body = read_json(api)
        downloaded = {f["key"] for f in spec["files"] if f["record"] == record}
        records[record] = dict(
            **meta,
            api_licence=body["metadata"]["license"]["id"],
            api_json_sha256=api_sha,
            not_downloaded=sorted(f["key"] for f in body["files"] if f["key"] not in downloaded),
        )
    files, failures = [], []
    for item in spec["files"]:
        path = where(cfg, "archives", dataset) / item["key"]
        row = dict(record=item["record"], key=item["key"], publisher_md5=item["md5"])
        if not path.is_file():
            row.update(present=False)
            failures.append("missing " + item["key"])
            files.append(row)
            continue
        md5, sha = file_digests(path)
        check = integrity(path)
        listing = members(path)
        row.update(
            present=True,
            size=path.stat().st_size,
            publisher_size=item["size"],
            md5=md5,
            md5_match=md5 == item["md5"],
            sha256=sha,
            integrity=check,
            members=len(listing),
            file_members=sum(kind == "file" for _, kind, _ in listing),
        )
        if not row["md5_match"]:
            failures.append("md5 mismatch " + item["key"])
        files.append(row)
    licence = cfg["thresholds"]["A0_licence"]
    for record, meta in records.items():
        if meta["api_licence"] != licence or meta["license"] != licence:
            failures.append(f"licence {meta['api_licence']} != {licence} ({record})")
    return dict(
        status="fail" if failures else "pass",
        failures=failures,
        captured_at_utc=cfg["zenodo_capture"]["captured_at_utc"],
        records=records,
        files=files,
        note="Integrity (CRC/stream read) is recorded; the hard criteria are MD5 and licence.",
    )


def unpack(cfg, dataset):
    """A1: each archive into its own new empty directory; reuse only a recorded identical unpack."""
    rows, failures = [], []
    records = where(cfg, "unpack_records", dataset)
    records.mkdir(parents=True, exist_ok=True)
    for item in cfg["datasets"][dataset]["files"]:
        archive = where(cfg, "archives", dataset) / item["key"]
        destination = where(cfg, "unpacked", dataset, archive_stem=stem(item["key"]))
        record = records / (stem(item["key"]) + ".json")
        sha = sha256_file(archive)
        if record.exists():
            previous = read_json(record)
            if previous["archive_sha256"] != sha or not destination.is_dir():
                raise ValueError("Unpack record differs; remove the stale unpack by hand")
            rows.append(dict(previous, reused=True))
            continue
        try:
            result = safe_unpack(archive, destination)
        except ValueError as error:
            failures.append(str(error))
            rows.append(dict(archive=item["key"], refused=str(error)))
            continue
        row = dict(
            archive=item["key"],
            archive_sha256=sha,
            destination=destination.as_posix(),
            **result,
        )
        write_json(record, row)
        rows.append(dict(row, reused=False))
    return dict(
        status="fail" if failures else "pass",
        failures=failures,
        policy="new empty directory per archive; absolute, '..', backslash/drive names, symlinks "
        "and special members refuse the whole archive; readers run with python -I",
        archives=rows,
    )


def sample(ids, count, seed):
    ids = sorted(ids)
    if len(ids) <= count:
        return ids
    picks = np.random.default_rng(seed).choice(len(ids), count, replace=False)
    return [ids[i] for i in sorted(picks)]


def write_outputs(cfg, dataset, ledger, extras):
    """A9: fixed per-dataset report files; CSVs only for checks that ran."""
    out = where(cfg, "reports", dataset)
    out.mkdir(parents=True, exist_ok=True)
    results = ledger.results
    write_json(out / "provenance.json", dict(A0=results.get("A0"), A1=results.get("A1")))
    for name, check in (
        ("labels.json", "A3"),
        ("content.json", "A4"),
        ("timing.json", "A5"),
        ("leakage.json", "A6"),
        ("nnls_probe.json", "A7"),
    ):
        write_json(out / name, results.get(check, dict(status="not run")))
    for name, rows in extras.get("csv", {}).items():
        if rows:
            write_rows(out / name, rows)
    summary = ledger.summary()
    summary.update(extras.get("summary", {}))
    write_json(out / "checks.json", summary)
    return summary
