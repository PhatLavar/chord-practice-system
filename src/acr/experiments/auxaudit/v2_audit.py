"""AUX-AUDIT-v2 stages A0-A6 for SECD strict and isolated-guitar-chords.

`audit` runs A0-A5 of one dataset; `leakage` runs A6 for both once their audits are finished.
Called from `run.py` with the v2 config. Pitch (A8) is in `v2_pitch.py`; A7 and the decision are
in `v2_decide.py`.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path
import re
import time
import zipfile

import acr
import soundfile as sf

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import isolated, pitch, secd, spans
from acr.data.auxaudit.archive import safe_unpack, unsafe_reason
from acr.data.auxaudit.labels import (
    account,
    chord_set,
    content_class,
    content_summary,
    hidden_extension,
)
from acr.data.auxaudit.reference import GUITARSET, SWD
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit.aam import a4_status
from acr.experiments.auxaudit.common import Ledger
from acr.experiments.auxaudit.pitch_check import (
    ROOT,
    THREAD_VARIABLES,
    environment,
    require_tagged_checkout,
)

PROTOCOL = "aux-audit-v2"
DATASETS = ("secd", "isolated-guitar-chords")
AUDIT_FILES = (
    "provenance.json",
    "inventory.csv",
    "labels.json",
    "content.json",
    "timing.json",
    "clips.csv",
    "audit.json",
)


# Shared stage plumbing


def reports(cfg, dataset):
    return Path(cfg["layout"]["reports_root"]) / dataset


def refuse_overwrite(paths):
    for path in paths:
        if Path(path).exists():
            raise FileExistsError("Refusing to overwrite " + Path(path).as_posix())


def begin(cfg):
    """Every real stage: right config, tagged clean checkout, pinned notes. Returns provenance."""
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("This stage needs the aux-audit-v2 config")
    commit = require_tagged_checkout(cfg["tag"])
    if ROOT / "src" not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    for note in cfg["locked"]["protocol_notes"]:
        if sha256_file(note["path"]) != note["sha256"]:
            raise ValueError("Protocol note differs from its pin: " + note["path"])
    return dict(
        protocol=PROTOCOL,
        commit=commit,
        tag=cfg["tag"],
        started_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        threads_per_worker=1,
        **environment(),
    )


def pool_map(function, tasks, workers, label):
    """Results in task order; one BLAS/numba thread per spawned worker."""
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    results, started, step = [], time.perf_counter(), max(1, len(tasks) // 10)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, result in enumerate(pool.map(function, tasks, chunksize=8), 1):
                results.append(result)
                if done % step == 0 or done == len(tasks):
                    elapsed = time.perf_counter() - started
                    print(f"{label}: {done}/{len(tasks)}, {elapsed:.0f} s", flush=True)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return results


def read_source(source):
    """Raw bytes (smoke), a file path, or [archive, member] of a pinned GuitarSet ZIP."""
    if isinstance(source, bytes):
        return source
    if isinstance(source, str):
        return Path(source).read_bytes()
    if Path(source[1]).name.startswith("04"):
        raise ValueError("GuitarSet player 04 is protected")
    with zipfile.ZipFile(source[0]) as archive:
        return archive.read(source[1])


def audio_hashes(raw):
    """SHA-256 of the file bytes and of the decoded samples (shape + float32 values)."""
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    decoded = hashlib.sha256(str(samples.shape).encode() + samples.tobytes()).hexdigest()
    return hashlib.sha256(raw).hexdigest(), decoded, rate, samples.shape


def inspect_file(task):
    """A2: decode one file completely and hash it."""
    name, path = task
    row = dict(file=name, decode_ok=False, sample_rate="", channels="", frames="", duration="")
    row.update(sha256="", decoded_sha256="", error="")
    raw = Path(path).read_bytes()
    row["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        _, decoded, rate, shape = audio_hashes(raw)
    except Exception as error:  # noqa: BLE001 - any decoder error is the measurement
        row["error"] = f"{type(error).__name__}: {error}"
        return row
    row.update(decode_ok=shape[0] > 0, sample_rate=rate, channels=shape[1], frames=shape[0])
    row.update(duration=shape[0] / rate, decoded_sha256=decoded)
    return row


def measure_span(task):
    """A5: S1/S2 span and S5 tuning estimate of one clip."""
    name, source, latest = task
    samples, rate = mono(read_source(source))
    span = spans.find_span(samples, rate, latest)
    if span is None:
        return name, None, None
    return name, span, spans.tuning_cents(samples, rate, span["start"], span["end"])


# A0 and A1


def licence_record(cfg, dataset):
    """Licence text of the README, and whether it is CC BY 4.0 without a training restriction."""
    spec = cfg["datasets"][dataset]
    text = (Path(cfg["layout"]["download"].format(dataset=dataset)) / "README.md").read_text(
        encoding="utf-8"
    )
    section = re.search(r"^## License.*?(?=^## |\Z)", text, re.M | re.S)
    named = all(re.search(pattern, text, re.I | re.M) for pattern in spec["licence_patterns"])
    forbidden = [p for p in cfg["licence_restrictions"] if re.search(p, text, re.I)]
    return dict(
        licence="cc-by-4.0" if named else None,
        restriction_phrases_found=forbidden,
        licence_text=section.group(0).strip() if section else None,
        ok=named and not forbidden,
    )


def check_provenance(cfg, dataset):
    """A0: every downloaded file against the receipt, pinned source versions, licence."""
    base = Path(cfg["layout"]["data_root"])
    receipt_path = base / dataset / "download-receipt.json"
    receipt = read_json(receipt_path)["files"]
    pinned = cfg["datasets"][dataset]["source_version"]
    failures, rows, seen = [], [], set()
    for item in receipt:
        path = base / item["path"]
        seen.add(path)
        if unsafe_reason(item["path"]):
            failures.append("unsafe receipt path " + item["path"])
            continue
        actual = sha256_file(path) if path.is_file() else None
        if actual != item["sha256"]:
            failures.append("hash mismatch or missing file " + item["path"])
        if pinned not in item["url"]:
            failures.append("unexpected source version " + item["url"])
        rows.append(f"{item['sha256']}  {item['path']}")
    download = Path(cfg["layout"]["download"].format(dataset=dataset))
    extra = sorted(p.as_posix() for p in download.rglob("*") if p.is_file() and p not in seen)
    if extra:
        failures.append(f"{len(extra)} files are not in the receipt, e.g. {extra[0]}")
    licence = licence_record(cfg, dataset)
    if not licence["ok"]:
        failures.append("licence is not CC BY 4.0 without a training restriction")
    listing = "\n".join(sorted(rows)) + "\n"
    return dict(
        status="fail" if failures else "pass",
        failures=failures,
        source_version=pinned,
        receipt=receipt_path.as_posix(),
        receipt_sha256=sha256_file(receipt_path),
        files=len(rows),
        file_list_sha256=hashlib.sha256(listing.encode()).hexdigest(),
        licence=licence,
    )


def unpack(cfg, dataset):
    """A1: each ZIP into its own new folder; isolated ships loose files (nothing to unpack)."""
    archives = cfg["datasets"][dataset]["archives"]
    if not archives:
        return dict(status="pass", archives=[], note="loose files; receipt paths checked in A0")
    download = Path(cfg["layout"]["download"].format(dataset=dataset))
    records = Path(cfg["layout"]["unpack_records"].format(dataset=dataset))
    records.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in archives:
        archive, stem = download / name, name.removesuffix(".zip")
        destination = Path(cfg["layout"]["unpacked"].format(dataset=dataset, archive_stem=stem))
        record, digest = records / f"{stem}.json", sha256_file(archive)
        if record.exists():
            previous = read_json(record)
            if previous["archive_sha256"] != digest or not destination.is_dir():
                raise ValueError("Unpack record differs from the archive: " + record.as_posix())
            rows.append(dict(previous, reused=True))
            continue
        print("unpacking", name, flush=True)
        try:
            result = safe_unpack(archive, destination, secd.is_junk)
        except ValueError as error:
            return dict(status="fail", failures=[str(error)], archives=rows)
        row = dict(archive=name, archive_sha256=digest, destination=destination.as_posix())
        row.update(result)
        write_json(record, row)
        rows.append(dict(row, reused=False))
    return dict(
        status="pass",
        archives=rows,
        policy="new empty folder per archive; any absolute, '..', drive, backslash, link or "
        "special member refuses the archive; __MACOSX and .DS_Store entries are checked but "
        "not written; readers run with python -I",
    )


# Datasets


class Secd:
    def __init__(self, cfg):
        def unpacked(stem):
            return Path(cfg["layout"]["unpacked"].format(dataset="secd", archive_stem=stem))

        self.cfg = cfg
        audio = [n.removesuffix(".zip") for n in cfg["datasets"]["secd"]["archives"]]
        self.files = {}
        for stem in (n for n in audio if not n.endswith("_metadata")):
            for path in sorted(unpacked(stem).rglob("*.wav")):
                if not secd.is_junk(path.relative_to(unpacked(stem)).as_posix()):
                    self.files[f"{path.parent.name}/{path.name}"] = path
        guide = Path(cfg["layout"]["download"].format(dataset="secd"))
        codes = secd.pitch_codes(
            (guide / "SECD_Filename_Encoding_Guide.md").read_text(encoding="utf-8")
        )
        folders = [unpacked(n) for n in audio if n.endswith("_metadata")]
        self.clips = secd.read_metadata(folders, codes)
        for clip in self.clips.values():
            clip["rule"] = secd.rule(clip)

    def counts(self):
        return dict(sorted(Counter(c["quality"] for c in self.clips.values()).items()))

    def span_task(self, clip):
        return clip["clip"], str(self.files[clip["clip"]]), clip["shortest_note"]

    def range_rule(self, clip):
        """S6 (v1.2.1 R1): notes outside MIDI 21-116."""
        low, high = pitch.MIDI_RANGE
        return "" if low <= clip["notes"][0] and clip["notes"][-1] <= high else "S6"

    def a4(self, durations):
        """CSV notes against the named label, over every paired clip (before L3 removes any)."""
        rows, disagreements = [], []
        for name, clip in sorted(self.clips.items()):
            if name not in durations:
                continue
            notes = frozenset(n % 12 for n in clip["notes"])
            kind = content_class(chord_set(clip["label"]), notes)
            hidden = hidden_extension(clip["label"], notes)
            rows.append((clip["label"], durations[name], kind, hidden))
            if clip["disagreements"]:
                disagreements.append(dict(clip=name, conflicts=clip["disagreements"]))
        thresholds = self.cfg["v11"]["thresholds"]
        summary = content_summary(rows)
        status, mask = a4_status(summary, thresholds)
        share = len(disagreements) / len(rows)
        if share > self.cfg["thresholds"]["A4_max_L3_disagreement_fraction"]:
            status, mask = "fail", None
        return dict(
            status=status,
            mask=mask,
            summary=summary,
            L3_disagreements=len(disagreements),
            L3_disagreement_fraction=share,
            L3_examples=disagreements[:20],
            inversion_word_conflicts_not_gated=sum(
                not c["inversion_word_agrees"] for c in self.clips.values()
            ),
        )


class Isolated:
    def __init__(self, cfg):
        self.cfg = cfg
        folder = Path(cfg["layout"]["download"].format(dataset="isolated-guitar-chords")) / "data"
        self.files = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*.wav"))}
        self.clips = {name: isolated.parse_path(name) for name in self.files}

    def counts(self):
        return dict(
            chord_clips=sum(not c["rule"] for c in self.clips.values()),
            garage_band=sum(c["rule"] == "L4" for c in self.clips.values()),
            noise=sum(c["rule"] == "L5" for c in self.clips.values()),
        )

    def span_task(self, clip):
        return clip["clip"], str(self.files[clip["clip"]]), None

    def range_rule(self, clip):
        return ""

    def a4(self, durations):
        return dict(
            status="not_applicable",
            reason="the dataset has no note data to compare with the labels; this is not a pass",
            file_name_conflicts_not_gated=sorted(
                c["clip"] for c in self.clips.values() if c["name_agrees"] is False
            ),
        )


def adapter(cfg, dataset):
    return dict(zip(DATASETS, (Secd, Isolated)))[dataset](cfg)


# A2, A3, A5


def check_files(cfg, dataset, ds, workers):
    """A2: decode every file and pair it with its label record."""
    counts, expected = ds.counts(), cfg["datasets"][dataset]["expected_counts"]
    if counts != expected:
        raise ValueError(f"Clip counts differ from the protocol: {counts} != {expected}")
    tasks = [(name, str(path)) for name, path in sorted(ds.files.items())]
    rows = pool_map(inspect_file, tasks, workers, "A2 " + dataset)
    undecodable = [r["file"] for r in rows if not r["decode_ok"]]
    unpaired = sorted(set(ds.files) ^ set(ds.clips))
    units = len(set(ds.files) | set(ds.clips))
    fraction = len(set(undecodable) | set(unpaired)) / units
    failed = fraction > cfg["v11"]["thresholds"]["A2_max_bad_audio_fraction"]
    result = dict(
        status="fail" if failed else "pass",
        audio_files=len(rows),
        undecodable=len(undecodable),
        unpaired=len(unpaired),
        bad_fraction=fraction,
        bad_examples=(undecodable + unpaired)[:20],
        counts=counts,
        sample_rates=dict(Counter(str(r["sample_rate"]) for r in rows)),
        channels=dict(Counter(str(r["channels"]) for r in rows)),
        total_audio_hours=sum(r["duration"] or 0 for r in rows) / 3600,
    )
    return result, rows


def check_hours(cfg, ds, durations):
    """A3: whole-clip seconds per quality after the whole-clip rules L2-L5 (floor 1 h)."""
    segments, removed = [], Counter()
    for name, clip in sorted(ds.clips.items()):
        if name not in durations:
            continue
        removed[clip["rule"] or "kept"] += durations[name]
        label = "X" if clip["rule"] else clip["label"]
        segments.append((clip["label"], label, 0.0, durations[name]))
    result = account(segments)
    result.pop("conversion")
    result.pop("raw_seconds")
    floor = cfg["v11"]["thresholds"]["A3_min_encodable_hours"]
    return dict(
        status="fail" if result["encodable_hours"] < floor else "pass",
        basis="whole-clip length after L2-L5; the span rules S1-S5 are only applied in A5",
        minimum_hours=floor,
        hours_by_whole_clip_rule={k: v / 3600 for k, v in sorted(removed.items())},
        clips_by_whole_clip_rule=dict(
            sorted(Counter(c["rule"] or "kept" for c in ds.clips.values()).items())
        ),
        **result,
    )


def other_s3_readings(clips):
    """Report only: clips that S3 would treat differently by extent or by longest unbroken run."""
    floor, found = spans.MIN_SPAN_SECONDS - 1e-9, Counter(start_to_end=0, longest_run=0)
    for span in (c["span"] for c in clips if c.get("span")):
        short = span["seconds"] < floor
        found["start_to_end"] += short != (span["end"] - span["start"] < floor)
        found["longest_run"] += short != (span["longest_run"] < floor)
    return dict(found)


def check_spans(cfg, dataset, ds, durations, workers):
    """A5: spans S1-S4, range S6 and tuning S5; at least 0.5 h must remain."""
    usable = {n: c for n, c in sorted(ds.clips.items()) if n in durations and not c["rule"]}
    for clip in usable.values():
        clip["rule"] = ds.range_rule(clip)
    tasks = [ds.span_task(c) for c in usable.values() if not c["rule"]]
    hours, clips = Counter(), Counter()
    for name, clip in usable.items():
        if clip["rule"]:
            hours["S6"] += durations[name]
            clips["S6"] += 1
    for name, span, cents in pool_map(measure_span, tasks, workers, "A5 " + dataset):
        clip = usable[name]
        clip.update(span=span, cents=cents, rule=spans.span_rule(span, cents))
        kept = span["seconds"] if span else 0.0
        hours["S1/S2/S4 outside the span"] += durations[name] - kept
        hours[clip["rule"] or "kept"] += kept
        clips[clip["rule"] or "kept"] += 1
    kept = [c for c in usable.values() if not c["rule"]]
    remaining = hours["kept"] / 3600
    floor = cfg["thresholds"]["A5_min_hours_after_masks"]
    return dict(
        status="fail" if remaining < floor else "pass",
        basis="kept frames after every mask; the A3 floor uses whole clips instead",
        minimum_hours=floor,
        remaining_hours=remaining,
        remaining_clips=len(kept),
        hours_with_nnls_window_inside=sum(c["span"]["window_inside_seconds"] for c in kept) / 3600,
        hours_by_rule={k: v / 3600 for k, v in sorted(hours.items())},
        clips_by_rule=dict(sorted(clips.items())),
        clips_over_33_cents=clips["S5"],
        clips_where_another_S3_reading_differs=other_s3_readings(usable.values()),
        onset_boundary_gate="not tested: the only boundary is clip-initial (v1.1 C1)",
    )


def clip_rows(ds, inventory):
    """clips.csv: one row per labelled file with its rule, span and tuning."""
    rows = []
    for name, clip in sorted(ds.clips.items()):
        if name not in ds.files:
            continue
        span = clip.get("span") or {}
        info = inventory[name]
        rows.append(
            dict(
                clip=name,
                file=ds.files[name].as_posix(),
                label=clip["label"],
                root=clip["root"] or "",
                quality=clip["quality"] or "",
                inversion="" if clip.get("inversion") is None else clip["inversion"],
                group=f"{clip['folder']} {clip['split']}" if "split" in clip else "",
                rule=clip["rule"] or ("" if info["decode_ok"] else "A2"),
                start_s=span.get("start", ""),
                end_s=span.get("end", ""),
                kept_seconds=span.get("seconds", ""),
                tuning_cents="" if clip.get("cents") is None else clip["cents"],
                low_note=clip["notes"][0] if clip.get("notes") else "",
                high_note=clip["notes"][-1] if clip.get("notes") else "",
                non_vibrato=int(clip.get("non_vibrato", False)),
                sha256=info["sha256"],
            )
        )
    return rows


def audit(cfg, dataset):
    out = reports(cfg, dataset)
    refuse_overwrite(out / name for name in AUDIT_FILES)
    provenance = begin(cfg)
    workers = cfg["workers"][dataset]
    started = time.perf_counter()
    ledger, inventory, ds = Ledger(), [], None
    ledger.run("A0", lambda: check_provenance(cfg, dataset))
    ledger.run("A1", lambda: unpack(cfg, dataset))
    if not ledger.stopped_at:
        ds = adapter(cfg, dataset)

    def a2():
        result, rows = check_files(cfg, dataset, ds, workers)
        inventory.extend(rows)
        return result

    ledger.run("A2", a2)
    durations = {r["file"]: r["duration"] for r in inventory if r["decode_ok"]}
    ledger.run("A3", lambda: check_hours(cfg, ds, durations))
    ledger.run("A4", lambda: ds.a4(durations))
    ledger.run("A5", lambda: check_spans(cfg, dataset, ds, durations, workers))
    provenance.update(workers=workers, wall_seconds=round(time.perf_counter() - started, 1))
    results = ledger.results
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "provenance.json", dict(A0=results["A0"], A1=results["A1"], run=provenance))
    for name, check in (("labels.json", "A3"), ("content.json", "A4"), ("timing.json", "A5")):
        write_json(out / name, results[check])
    if inventory:
        write_rows(out / "inventory.csv", inventory)
        by_name = {r["file"]: r for r in inventory}
        write_rows(out / "clips.csv", clip_rows(ds, by_name))
    summary = dict(
        protocol=PROTOCOL,
        dataset=dataset,
        status={c: ledger.status[c] for c in ("A0", "A1", "A2", "A3", "A4", "A5")},
        stopped_at=ledger.stopped_at,
        masks_triggered=ledger.masks,
        A2=results["A2"],
        run=provenance,
    )
    write_json(out / "audit.json", summary)
    return summary


# A6


def reference_table():
    """GuitarSet (all players, hash only) and SWD: file and decoded hashes -> member name."""
    files, decoded, counts = {}, {}, {}
    for corpus, archive in (("guitarset", GUITARSET), ("swd", SWD)):
        with zipfile.ZipFile(archive) as source:
            names = [n for n in source.namelist() if n.lower().endswith(".wav")]
            for name in names:
                file_sha, decoded_sha, _, _ = audio_hashes(source.read(name))
                files[file_sha] = decoded[decoded_sha] = f"{corpus}:{name}"
        counts[corpus] = len(names)
    return files, decoded, counts


def components(sources):
    """Union-find: unit -> group number for units that share any source file."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for unit, files in sources.items():
        for file in files:
            parent[find(("file", file))] = find(("unit", unit))
    numbers = {}
    return {u: numbers.setdefault(find(("unit", u)), len(numbers)) for u in sorted(sources)}


def duplicates(rows, column):
    seen = {}
    for row in rows:
        if row[column]:
            seen.setdefault(row[column], []).append(row["file"])
    return [names for names in seen.values() if len(names) > 1]


def leakage_record(rows, other_rows, references):
    """A6 for one dataset from inventory rows; only GuitarSet or SWD matches fail."""
    files, decoded, counts = references
    matches = {}
    for row in rows:
        hit = files.get(row["sha256"]) or decoded.get(row["decoded_sha256"])
        if hit:
            matches[row["file"]] = hit
    other = {r[c] for r in other_rows for c in ("sha256", "decoded_sha256") if r[c]}
    between = [r["file"] for r in rows if r["sha256"] in other or r["decoded_sha256"] in other]
    return dict(
        status="fail" if matches else "pass",
        files_hashed=len(rows),
        reference_counts=counts,
        reference_matches=matches,
        matches_with_the_other_v2_dataset=between,
        within_duplicate_groups_file=duplicates(rows, "sha256"),
        within_duplicate_groups_decoded=len(duplicates(rows, "decoded_sha256")),
        limit="exact copies only",
        allowed_use="train side only (shared source notes or a single player)",
    )


def secd_groups(cfg):
    ds = Secd(cfg)
    sources = {name: clip["sources"] for name, clip in ds.clips.items()}
    groups = components(sources)
    labels = {}
    for name, clip in ds.clips.items():
        labels.setdefault(tuple(clip["sources"]), set()).add(clip["label"].split("/")[0])
    rows = [
        dict(unit=name, group=f"secd-{groups[name]}", sources=";".join(sources[name]))
        for name in sorted(groups)
    ]
    sizes = Counter(groups.values())
    return rows, dict(
        group_rule="connected component of clips sharing a source note file; violin2 samples "
        "count as their violin original",
        groups=len(sizes),
        largest_group=max(sizes.values()),
        same_sources_with_different_labels=sum(len(v) > 1 for v in labels.values()),
    )


def read_table(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def leakage(cfg):
    """A6 for both datasets; needs both audits to be finished."""
    provenance = begin(cfg)
    audits = {}
    for dataset in DATASETS:
        path = reports(cfg, dataset) / "audit.json"
        if not path.exists():
            raise FileNotFoundError("Run the audit stage first: " + path.as_posix())
        audits[dataset] = read_json(path)
        refuse_overwrite(reports(cfg, dataset) / n for n in ("leakage.json", "groups.csv"))
    tables = {
        d: read_table(p) if (p := reports(cfg, d) / "inventory.csv").exists() else []
        for d in DATASETS
    }
    print("hashing GuitarSet and SWD references", flush=True)
    references = reference_table()
    written = {}
    for dataset, other in (DATASETS, DATASETS[::-1]):
        out = reports(cfg, dataset)
        if audits[dataset]["stopped_at"]:
            stopped = audits[dataset]["stopped_at"]
            write_json(out / "leakage.json", dict(status="not run", reason=f"stopped at {stopped}"))
            written[dataset] = "not run"
            continue
        result = leakage_record(tables[dataset], tables[other], references)
        if dataset == "secd":
            groups, summary = secd_groups(cfg)
        else:
            groups = [
                dict(unit=r["file"], group="isolated-one-player", sources="")
                for r in tables[dataset]
            ]
            summary = dict(group_rule="one player and one guitar: a single group", groups=1)
        result.update(summary, run=provenance)
        write_rows(out / "groups.csv", groups)
        write_json(out / "leakage.json", result)
        written[dataset] = result["status"]
    return written


def passed_a0_to_a6(cfg, dataset):
    """Statuses A0-A6, or None while a stage is missing."""
    out = reports(cfg, dataset)
    if not (out / "audit.json").exists() or not (out / "leakage.json").exists():
        return None
    status = dict(read_json(out / "audit.json")["status"])
    status["A6"] = read_json(out / "leakage.json")["status"]
    return status
