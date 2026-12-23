"""AUX-AUDIT-v1.2.1: automated audio-pitch check that replaces the A8 listening (AAM, jazznet).

v1.2 stopped before its gate because jazznet has notes above G#8; v1.2.1 adds the range rules
R1-R6 (`note_range.py`) and keeps everything else.

`run` computes controls K1-K3 and gates P1-P3 in one go and writes reports/aux-audit-v1.2.1/.
`count` reports the range exclusion from MIDI and file hashes only (no audio is decoded).
`smoke` pushes a few real files through the same workers and reports time and shapes only.
Called from `run.py` with the v1.2.1 config.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import zipfile

import numpy as np

import acr
from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit import pitch
from acr.data.auxaudit.jazznet import parse_name
from acr.data.auxaudit.labels import chord_set
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit import note_range
from acr.experiments.auxaudit.amend import tag_commit
from acr.experiments.auxaudit.common import CHECKS, sample
from acr.vocabulary import encode, mapping

PROTOCOL = "aux-audit-v1.2.1"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
LIBRARIES = ("librosa", "numpy", "scipy", "numba", "soxr", "soundfile", "mir_eval")
SHARED_SETS = {
    "aug": "aug",
    "dim7": "dim7",
    "maj6": "maj6/min7",
    "min7": "maj6/min7",
    "min6": "min6/hdim7",
    "hdim7": "min6/hdim7",
    "sus2": "sus2/sus4",
    "sus4": "sus2/sus4",
}
ROOT = Path(__file__).resolve().parents[4]
K1_SHIFTS = [k for k in range(-5, 7) if k]


# Inputs


def segment(key, file, kind, raw, harte, start, end, **extra):
    quality = mapping(harte)[0]
    return dict(
        key=key,
        file=file,
        type=kind,
        raw=raw,
        label=harte,
        set=chord_set(harte),
        quality=quality,
        stratum=SHARED_SETS.get(quality, "set names one root"),
        start=float(start),
        end=float(end),
        root=extra.get("root"),
        octave=extra.get("octave"),
        inversion=extra.get("inversion"),
    )


def load_aam(cfg):
    from acr.experiments.auxaudit.aam import AAM

    ds = AAM(cfg["v11"])
    segments = [
        segment(key, sid, "song", raw, harte, start, end)
        for key, sid, raw, harte, start, end in ds.listening_candidates()
    ]
    return segments, {s["file"]: ds.probe_file(s["file"]).as_posix() for s in segments}


def load_jazznet(cfg):
    """v1.1 labelled segments; durations come from the pinned v1 inventory receipt."""
    from acr.experiments.auxaudit.jazznet_v11 import JazznetV11

    ds = JazznetV11(cfg["v11"])
    with Path(cfg["sources"]["jazznet_inventory"]["path"]).open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ds.info[row["file"].removesuffix(".wav")] = dict(
                decode_ok=row["decode_ok"] == "True", duration=float(row["duration"])
            )
    notes = {name: ds.notes(name) for name in sorted(ds.audio)}
    segments = []
    for key, name, raw, harte, start, end in ds.listening_candidates():
        root, octave, _, inversion = parse_name(name)
        kind = "chord-clip" if ds.meta[name]["type"] == "chord" else "progression"
        extra = dict(root=root, octave=octave, inversion=inversion)
        segments.append(segment(key, name, kind, raw, harte, start, end, **extra))
        segments[-1]["mode"] = ds.meta[name]["mode"]
        segments[-1].update(note_range.segment_notes(notes[name], start, end))
    clips = [
        (ds.meta[name]["type"], min(n[2] for n in clip), max(n[2] for n in clip))
        for name, clip in notes.items()
    ]
    return segments, {s["file"]: ds.audio[s["file"]].as_posix() for s in segments}, clips


def guitarset_ids(rows, players):
    """Train `comp` recordings of the frozen player split; any other player is refused."""
    ids = sorted({r["id"] for r in rows if r["partition"] == "train" and r["mode"] == "comp"})
    wrong = [i for i in ids if i[:2] not in players]
    if wrong or "04" in players:
        raise ValueError("Protected or non-train GuitarSet player requested: " + str(wrong[:3]))
    return ids


def load_guitarset(cfg):
    spec = cfg["guitarset"]
    with Path(spec["split"]).open(encoding="utf-8") as stream:
        ids = guitarset_ids(list(csv.DictReader(stream)), spec["players"])
    segments = []
    with zipfile.ZipFile(spec["annotations"]) as archive:
        for rid in ids:
            document = json.loads(archive.read(rid + ".jams"))
            layers = [
                a["data"]
                for a in document["annotations"]
                if a["namespace"] == "chord"
                and "Chord sheet-informed" in a["annotation_metadata"]["annotation_rules"]
            ]
            if len(layers) != 1:
                raise ValueError("Ambiguous performed chord layer: " + rid)
            for index, event in enumerate(layers[0]):
                if encode(event["value"]) > 0:
                    start = float(event["time"])
                    end = start + float(event["duration"])
                    value = event["value"]
                    segments.append(
                        segment(f"{rid}#{index:03d}", rid, "recording", value, value, start, end)
                    )
    files = {s["file"]: [spec["audio"], s["file"] + "_mic.wav"] for s in segments}
    return segments, files, len(ids)


def read_audio(source):
    if isinstance(source, str):
        return Path(source).read_bytes()
    archive, member = source
    if Path(member).name.startswith("04"):
        raise ValueError("GuitarSet player 04 is protected")
    with zipfile.ZipFile(archive) as stream:
        return stream.read(member)


def deduplicate(segments, hashes):
    """Mark byte-identical audio + span + set as a duplicate of its first occurrence.

    Returns the groups of byte-identical audio whose sets differ (listed, both counted).
    """
    first, by_audio = {}, defaultdict(list)
    for s in segments:
        s["audio"] = hashes[s["file"]]
        place = (s["audio"], s["start"], s["end"])
        s["duplicate_of"] = first.get((*place, s["set"]))
        first.setdefault((*place, s["set"]), s["key"])
        by_audio[place].append(s)
    return [
        [f"{s['key']} = {s['label']}" for s in group]
        for group in by_audio.values()
        if len({s["set"] for s in group}) > 1
    ]


def by_file(segments):
    result = defaultdict(list)
    for s in segments:
        result[s["file"]].append(s)
    return dict(result)


def p2_pool(segments, minimum):
    """File -> its scored segments, for files with at least `minimum` of them."""
    scored = by_file([s for s in segments if s["duplicate_of"] is None])
    return {name: group for name, group in sorted(scored.items()) if len(group) >= minimum}


# Workers


def measure(task):
    """One audio file: chroma vector per span, optionally of the resampled (K1) audio."""
    started = time.perf_counter()
    samples, rate = mono(read_audio(task["source"]))
    spans = task["spans"]
    if task["shift"]:
        samples, ratio = pitch.pitch_shift(samples, task["shift"])
        spans = [(start / ratio, end / ratio) for start, end in spans]
    vectors = pitch.span_vectors(samples, rate, spans, task["onset_mask"])
    return task["id"], vectors, time.perf_counter() - started


def timed_only(task):
    """Smoke variant: the vectors are dropped inside the worker, so no score can leave it."""
    started = time.perf_counter()
    _, vectors, _ = measure(task)
    shapes = [None if v is None else v.shape for v, _ in vectors]
    return task["id"], shapes, time.perf_counter() - started


def make_task(identity, source, group, shift=0):
    return dict(
        id=identity,
        source=source,
        spans=[(s["start"], s["end"]) for s in group],
        onset_mask=group[0]["type"] == "chord-clip",
        shift=shift,
    )


def base_tasks(name, segments, files):
    """One task per distinct audio content: duplicates share one chroma."""
    distinct = {}
    for file, group in by_file(segments).items():
        spans = distinct.setdefault(group[0]["audio"], (file, {}))[1]
        for s in group:
            spans.setdefault((s["start"], s["end"]), s)
    return [
        make_task((name, audio, 0), files[file], list(spans.values()))
        for audio, (file, spans) in distinct.items()
    ]


def shift_plan(pool, count, seed):
    """K1: the files (all, or `count` drawn with the seed) and one non-zero shift per file."""
    names = sample(list(pool), count, seed) if count else sorted(pool)
    draws = np.random.default_rng(seed).choice(K1_SHIFTS, len(names))
    return {name: int(k) for name, k in zip(names, draws)}


def worker_count(cfg):
    return max(1, min(cfg["compute"]["workers"], (os.cpu_count() or 1) - 2))


def execute(function, tasks, workers, label):
    """One process pool over files, longest first, one BLAS/numba thread per worker."""
    tasks = sorted(tasks, key=lambda t: -sum(end - start for start, end in t["spans"]))
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))  # inherited by spawned workers
    results, started, step = [], time.perf_counter(), max(1, len(tasks) // 40)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(function, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if done % step == 0 or done == len(tasks):
                    elapsed = time.perf_counter() - started
                    print(f"{label}: {done}/{len(tasks)} files, {elapsed:.0f} s", flush=True)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return results


# Gates


def scored_rows(segments):
    """Judge every segment that counts; `vector` must already be attached."""
    return [
        dict(s, **pitch.judge(s["vector"], s["set"])) for s in segments if s["duplicate_of"] is None
    ]


def p1(rows, minimum):
    wins = sum(r["win"] for r in rows)
    share = wins / len(rows) if rows else None
    return dict(
        segments=len(rows),
        wins=wins,
        win_share=share,
        minimum=minimum,
        holds=share is not None and share >= minimum,
    )


def group_flagged(group):
    return pitch.flagged([s["vector"] for s in group], [s["set"] for s in group])


def p2(pool, maximum):
    names = [name for name, group in pool.items() if group_flagged(group)]
    share = len(names) / len(pool) if pool else None
    return dict(
        files=len(pool),
        flagged=len(names),
        flagged_share=share,
        maximum=maximum,
        holds=share is not None and share <= maximum,
        flagged_files=names,
    )


def p3_groups(segments):
    """Chord clips by (mode, inversion) and by root name.

    Within one group byte-identical audio with the same set counts once.
    """
    groups, seen = defaultdict(list), set()
    for s in segments:
        if s["type"] != "chord-clip":
            continue
        for name in (f"mode {s['mode']} inversion {s['inversion']}", f"root {s['root']}"):
            identity = (name, s["audio"], s["set"])
            if identity not in seen:
                seen.add(identity)
                groups[name].append(s)
    return dict(sorted(groups.items()))


def p3(segments, expected):
    """No group may be flagged; `complete` is False when an expected group has emptied."""
    groups = p3_groups(segments)
    names = [name for name, group in groups.items() if group_flagged(group)]
    missing = sorted(set(expected) - set(groups))
    return dict(
        groups=len(groups),
        complete=not missing,
        missing_groups=missing,
        flagged_groups=names,
        holds=bool(groups) and not names,
    )


def k1(plan, pool, vectors, shifted, minimum):
    rows = []
    for name, k in plan.items():
        group = pool[name]
        labels = [s["set"] for s in group]
        before = pitch.best_shift([s["vector"] for s in group], labels)
        after = pitch.best_shift(shifted[name], labels)
        rows.append(
            dict(
                file=name,
                applied=k,
                best_shift_before=before,
                best_shift_after=after,
                followed=pitch.moved_by(before, after, k, labels),
            )
        )
    share = sum(r["followed"] for r in rows) / len(rows) if rows else None
    return dict(
        files=len(rows),
        followed_share=share,
        minimum=minimum,
        valid=share is not None and share >= minimum,
        rows=rows,
    )


def wrong_pairs(segments, seed):
    """K2: for each segment a label from another file of the same type with a different set."""
    rng = np.random.default_rng(seed)
    pools = defaultdict(list)
    for s in segments:
        pools[s["type"]].append(s)
    result = []
    for s in segments:
        pool = pools[s["type"]]
        if not any(o["file"] != s["file"] and o["set"] != s["set"] for o in pool):
            raise ValueError("K2 has no differing label for " + s["key"])
        while True:
            other = pool[int(rng.integers(len(pool)))]
            if other["file"] != s["file"] and other["set"] != s["set"]:
                break
        result.append(dict(s, set=other["set"], label=other["label"]))
    return result


def k2(segments, seed, minimum):
    corrupted = wrong_pairs([s for s in segments if s["duplicate_of"] is None], seed)
    result = p1(scored_rows(corrupted), minimum)
    return dict(p1_on_wrong_labels=result, valid=not result["holds"])


# Outcome


def a8_outcome(gates_hold, k1_valid, k2_valid, k3_valid, groups_complete=True):
    """v1.2 section 4 outcome table; v1.2.1: an emptied P3 group makes A8 inconclusive."""
    if not groups_complete:
        return "inconclusive"
    if gates_hold and k1_valid and k2_valid:
        return "pass"
    if not gates_hold and k1_valid and k3_valid:
        return "fail"
    return "inconclusive"


def decide(status, masks):
    """v1.2 decision. Only an explicit A8 "pass" can lead to an ADMIT."""
    unfinished = [c for c in CHECKS[:-1] if status.get(c) not in ("pass", "mask")]
    if unfinished:
        raise ValueError(
            "A0-A7 must be pass or mask before the pitch check: " + ", ".join(unfinished)
        )
    a8 = status.get("A8")
    if a8 == "fail":
        return "REJECT"
    if a8 == "inconclusive":
        return "INCONCLUSIVE (neither admitted nor rejected)"
    if a8 != "pass":
        raise ValueError(f"Unknown A8 status: {a8!r}")
    if masks:
        return "ADMIT-WITH-MASK (candidate, after the result-verifier)"
    return "ADMIT (candidate, after the result-verifier)"


def carried_checks(cfg, dataset):
    """A0-A7 copied from the pinned v1/v1.1 receipts."""
    receipts = cfg["receipts"][dataset]
    source = read_json(receipts["checks"]["path"])
    checks = {}
    for check in CHECKS[:-1]:
        name = {"A0": "provenance", "A1": "provenance", "A3": "labels", "A4": "content"}.get(
            check, {"A5": "timing", "A6": "leakage", "A7": "nnls_probe"}.get(check, "checks")
        )
        checks[check] = dict(
            status=source["status"][check],
            receipt=receipts[name]["path"],
            receipt_sha256_lf=receipts[name]["sha256_lf"],
        )
    return checks, source.get("masks_triggered", [])


def share_by(rows, key):
    table = defaultdict(Counter)
    for r in rows:
        if r.get(key) is not None:
            table[str(r[key])][r["win"]] += 1
    return {
        name: dict(segments=sum(c.values()), win_share=c[True] / sum(c.values()))
        for name, c in sorted(table.items())
    }


def histogram(rows):
    """0 = label wins; otherwise the best-scoring shift that names another set."""
    counts = Counter(
        "0" if r["win"] else "no kept frame" if r["best_shift"] is None else str(r["best_shift"])
        for r in rows
    )
    order = [str(k) for k in range(12)] + ["no kept frame"]
    return {name: counts[name] for name in order}


def report(rows):
    margins = [r["s0"] - r["best_other"] for r in rows if r["s0"] is not None]
    quantiles = (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)
    return dict(
        win_share_by_type=share_by(rows, "type"),
        win_share_by_quality=share_by(rows, "quality"),
        win_share_by_inversion=share_by(rows, "inversion"),
        win_share_by_octave=share_by(rows, "octave"),
        win_share_by_stratum=share_by(rows, "stratum"),
        stratum_note="a win in a shared-set stratum verifies the set, not the root",
        best_shift_histogram=histogram(rows),
        margin_quantiles={
            str(q): float(np.quantile(margins, q)) for q in quantiles if len(margins)
        },
    )


def segment_rows(segments):
    rows = []
    for s in segments:
        verdict = pitch.judge(s["vector"], s["set"])
        row = {
            name: s[name] for name in ("key", "file", "type", "raw", "label", "quality", "stratum")
        }
        row.update(inversion=s["inversion"], octave=s["octave"])
        row.update(start_s=round(s["start"], 6), end_s=round(s["end"], 6))
        row.update(audio_sha256_16=s["audio"][:16], duplicate_of=s["duplicate_of"] or "")
        row["kept_frames"] = s["kept"]
        for pc in range(12):
            row[f"c{pc}"] = "" if s["vector"] is None else round(float(s["vector"][pc]), 5)
        for name in ("s0", "best_other"):
            row[name] = "" if verdict[name] is None else round(verdict[name], 9)
        row["best_shift"] = "" if verdict["best_shift"] is None else verdict["best_shift"]
        row["win"] = int(verdict["win"])
        rows.append(row)
    return rows


def disagreement_rows(rows):
    return [
        dict(
            key=r["key"],
            file=r["file"],
            label=r["label"],
            start_s=round(r["start"], 6),
            end_s=round(r["end"], 6),
            best_shift="" if r["best_shift"] is None else r["best_shift"],
            s0="" if r["s0"] is None else round(r["s0"], 9),
            best_sk="" if r["best_other"] is None else round(r["best_other"], 9),
            reason=r["reason"],
        )
        for r in rows
        if not r["win"]
    ]


# Stages


def git(*arguments):
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def require_tagged_checkout(tag, head=None, tagged=None, changes=None):
    """HEAD must be the tag's commit and src/ and configs/ must have no local change."""
    head = git("rev-parse", "HEAD") if head is None else head
    tagged = tag_commit(tag) if tagged is None else tagged
    if not tagged or tagged != head:
        raise ValueError(f"HEAD {head} is not the commit of {tag} ({tagged or 'missing'})")
    if changes is None:
        changes = git("status", "--porcelain", "--untracked-files=all", "--", "src", "configs")
    if changes:
        raise ValueError("src/ or configs/ has local changes:\n" + changes)
    return head


def require_current(cfg):
    if cfg["protocol"] != PROTOCOL:
        raise ValueError(
            f"{cfg['protocol']} stopped before its gate (W2 failed); use the {PROTOCOL} config"
        )


def output_targets(cfg):
    root = Path(cfg["layout"]["reports_root"])
    files = ("pitch_check.json", "segments.csv", "disagreements.csv", "checks.json")
    shared = [root / "controls.json", root / "jazznet" / "range_excluded.csv"]
    return shared + [root / d / f for d in cfg["datasets_audited"] for f in files]


def write_table(path, rows):
    """CSV, or a header-only file when there is nothing to list."""
    if rows:
        write_rows(path, rows)
    else:
        path.write_text("key\n", encoding="utf-8")


def refuse_overwrite(cfg):
    existing = [p.as_posix() for p in output_targets(cfg) if p.exists()]
    if existing:
        raise FileExistsError("Results already exist; refusing to overwrite: " + existing[0])


def verify_pins(cfg):
    """Protocol notes (local, git-ignored) and the v1/v1.1 receipts this run copies."""
    for note in cfg["locked"]["protocol_notes"]:
        if sha256_file(note["path"]) != note["sha256"]:
            raise ValueError("Protocol note differs from its pin: " + note["path"])
    pins = [cfg["sources"]["jazznet_inventory"], cfg["guitarset"]["split_pin"]]
    for receipts in cfg["receipts"].values():
        pins.extend(receipts.values())
    for pin in pins:
        if lf_sha256(pin["path"]) != pin["sha256_lf"]:
            raise ValueError("Pinned input differs: " + pin["path"])


def twins(names, segments):
    """R6: every file whose audio is byte-identical to one of the named files (names included)."""
    wanted = {s["audio"] for s in segments if s["file"] in set(names)}
    return sorted({s["file"] for s in segments if s["audio"] in wanted})


def apply_range(cfg, segments, clips):
    """R1-R5 on hashed jazznet segments: (kept segments, excluded segments, account, K1 pools)."""
    limits, minimum = cfg["range"], cfg["gates"]["P2_min_scored_chords_progression"]

    def pools(items):
        deduplicate(items, {s["file"]: s["audio"] for s in items})
        progressions = p2_pool([s for s in items if s["type"] == "progression"], minimum)
        return progressions, p2_pool([s for s in items if s["type"] == "chord-clip"], 1)

    pool_before, _ = pools(segments)
    groups_before = p3_groups(segments)
    kept, excluded = note_range.exclude(segments, limits)
    note_range.require_within(kept)
    pool_after, chords_after = pools(kept)
    groups_after = p3_groups(kept)
    k1_pools = {
        "jazznet": note_range.k1_eligible(pool_after, limits),
        "jazznet-chord-clips": note_range.k1_eligible(chords_after, limits),
    }
    lost = sorted(set(pool_before) - set(pool_after))
    remaining = Counter(s["file"] for s in kept if s["file"] in set(lost))
    account = dict(
        **note_range.account(segments, kept, excluded),
        scored_after_deduplication=sum(s["duplicate_of"] is None for s in kept),
        p2_pool_before=len(pool_before),
        p2_pool_after=len(pool_after),
        p2_clips_lost=len(lost),
        p2_clips_lost_by_remaining_scored_chords=dict(
            sorted(Counter(str(remaining[name]) for name in lost).items())
        ),
        p3_groups_before=len(groups_before),
        p3_groups_after=len(groups_after),
        p3_group_sizes={
            name: dict(before=len(group), after=len(groups_after.get(name, [])))
            for name, group in groups_before.items()
        },
        k1_pool_sizes={name: len(pool) for name, pool in k1_pools.items()},
        clip_level=note_range.clip_counts(clips, limits),
    )
    return kept, excluded, account, k1_pools


def require_range_stops(cfg, account):
    """Locked stop conditions that can be settled before any audio is scored."""
    limits = cfg["range"]
    if account["remaining_hours"] < limits["min_remaining_hours"]:
        raise ValueError("STOP: less than 1 h of encodable jazznet labels remains")
    if account["p3_groups_before"] != limits["P3_expected_groups"]:
        raise ValueError("P3 does not have the protocol's 54 groups before the exclusion")
    for name, size in account["k1_pool_sizes"].items():
        if size < cfg["controls"]["K1_jazznet_files"]:
            raise ValueError(f"STOP: only {size} files within the K1 note range for {name}")


def hash_files(files):
    return {f: hashlib.sha256(read_audio(files[f])).hexdigest() for f in sorted(files)}


def prepare_jazznet(cfg):
    print("reading jazznet labels and MIDI", flush=True)
    segments, files, clips = load_jazznet(cfg)
    counts = dict(
        jazznet=len(segments),
        jazznet_chord_clips=sum(s["type"] == "chord-clip" for s in segments),
        jazznet_progression_chords=sum(s["type"] == "progression" for s in segments),
    )
    if any(cfg["expected_counts"][name] != value for name, value in counts.items()):
        raise ValueError(f"Segment counts differ from the protocol: {counts}")
    print("hashing jazznet audio", flush=True)
    hashes = hash_files(files)
    for s in segments:
        s["audio"] = hashes[s["file"]]
    kept, excluded, account, k1_pools = apply_range(cfg, segments, clips)
    require_range_stops(cfg, account)
    corpus = dict(
        segments=kept,
        files=files,
        conflicts=deduplicate(kept, hashes),
        excluded=excluded,
        account=account,
        p3_expected=list(account["p3_group_sizes"]),
    )
    progressions = [s for s in kept if s["type"] == "progression"]
    corpus["pool"] = p2_pool(progressions, cfg["gates"]["P2_min_scored_chords_progression"])
    return corpus, k1_pools, counts


def prepare(cfg):
    """Segments, sources, hashes, duplicates and K1 plan of all three corpora (no decoding)."""
    jazznet, k1_pools, counts = prepare_jazznet(cfg)
    if jazznet["account"] != cfg["expected_range_account"]:
        raise ValueError("Range exclusion differs from the account pinned in the config")
    print("reading AAM and GuitarSet labels", flush=True)
    aam, aam_files = load_aam(cfg)
    guitarset, guitarset_files, recordings = load_guitarset(cfg)
    counts.update(aam=len(aam), aam_songs=len(aam_files), guitarset_recordings=recordings)
    if counts != cfg["expected_counts"]:
        raise ValueError(f"Segment counts differ from the protocol: {counts}")
    corpora = dict(aam=dict(segments=aam, files=aam_files), jazznet=jazznet)
    corpora["guitarset"] = dict(segments=guitarset, files=guitarset_files)
    for name in ("aam", "guitarset"):
        print("hashing", name, "audio", flush=True)
        corpus = corpora[name]
        corpus["conflicts"] = deduplicate(corpus["segments"], hash_files(corpus["files"]))
        corpus["pool"] = p2_pool(corpus["segments"], 1)
    seed, size = cfg["seed"], cfg["controls"]["K1_jazznet_files"]
    plans = {"aam": (corpora["aam"], corpora["aam"]["pool"], 0)}
    plans.update({name: (jazznet, pool, size) for name, pool in k1_pools.items()})
    shifts = {
        name: dict(corpus=corpus, pool=pool, plan=shift_plan(pool, count, seed))
        for name, (corpus, pool, count) in plans.items()
    }
    return corpora, shifts, counts


def all_tasks(corpora, shifts):
    tasks = []
    for name, corpus in corpora.items():
        tasks.extend(base_tasks(name, corpus["segments"], corpus["files"]))
    for name, item in shifts.items():
        for file, k in item["plan"].items():
            source = item["corpus"]["files"][file]
            tasks.append(make_task(("K1 " + name, file, k), source, item["pool"][file], k))
    return tasks


def environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        libraries={name: metadata.version(name) for name in LIBRARIES},
    )


def count(cfg):
    """Pre-tag account of the range exclusion: MIDI and file hashes only, no audio decoded."""
    require_current(cfg)
    verify_pins(cfg)
    corpus, _, _ = prepare_jazznet(cfg)
    return corpus["account"]


def smoke(cfg, per_class=24):
    """Time and shapes only, over a few real files of every task class."""
    require_current(cfg)
    verify_pins(cfg)
    workers = worker_count(cfg)
    started = time.perf_counter()
    corpora, shifts, counts = prepare(cfg)
    setup = time.perf_counter() - started
    classes = defaultdict(list)
    for task in all_tasks(corpora, shifts):
        kind = task["id"][0] + (" chord clip" if task["onset_mask"] else "")
        classes[kind].append(task)
    chosen = []
    for kind, tasks in classes.items():
        tasks.sort(key=lambda t: str(t["id"]))
        count = 2 if kind.endswith("aam") else per_class
        chosen.extend((kind, t) for t in tasks[:: max(1, len(tasks) // count)][:count])
    kinds = {t["id"]: kind for kind, t in chosen}
    audio_seconds = {t["id"]: sum(b - a for a, b in t["spans"]) for _, t in chosen}
    started = time.perf_counter()
    results = execute(timed_only, [t for _, t in chosen], workers, "smoke")
    wall = time.perf_counter() - started
    table, total = {}, 0.0
    for kind, tasks in classes.items():
        rows = [r for r in results if kinds[r[0]] == kind]
        seconds = sum(r[2] for r in rows)
        labelled = sum(audio_seconds[r[0]] for r in rows)
        everything = sum(b - a for t in tasks for a, b in t["spans"])
        estimate = seconds / labelled * everything
        total += estimate
        table[kind] = dict(
            files=len(tasks),
            spans=sum(len(t["spans"]) for t in tasks),
            smoke_files=len(rows),
            smoke_spans=sum(len(r[1]) for r in rows),
            vector_shapes=sorted({str(shape) for r in rows for shape in r[1]}),
            worker_seconds=round(seconds, 2),
            estimated_worker_seconds=round(estimate, 1),
        )
    minutes = (setup + total / workers) / 60
    cap = cfg["compute"]["cap_minutes"]
    return dict(
        note="time and shapes only; no score was computed",
        workers=workers,
        segment_counts=counts,
        setup_seconds=round(setup, 1),
        smoke_pool_wall_seconds=round(wall, 1),
        classes=table,
        extrapolated_minutes=round(minutes, 1),
        cap_minutes=cap,
        within_cap=minutes <= cap,
        environment=environment(),
    )


def attach(corpus, name, vectors):
    """Give every segment (duplicates included) the vector of its audio content and span."""
    for s in corpus["segments"]:
        s["vector"], s["kept"] = vectors[(name, s["audio"])][(s["start"], s["end"])]


def evaluate(cfg, corpora, shifts, results, tasks):
    """Controls, gates and outcome from the measured vectors (pure bookkeeping)."""
    gates, controls = cfg["gates"], cfg["controls"]
    spans = {t["id"]: t["spans"] for t in tasks}
    vectors, shifted = {}, defaultdict(dict)
    for identity, measured, _ in results:
        name, audio, k = identity
        if k:
            shifted[name.removeprefix("K1 ")][audio] = [v for v, _ in measured]
        else:
            vectors[(name, audio)] = dict(zip(spans[identity], measured))
    for name, corpus in corpora.items():
        attach(corpus, name, vectors)
    k1_results = {
        name: k1(
            item["plan"], item["pool"], vectors, shifted[name], controls["K1_min_followed_share"]
        )
        for name, item in shifts.items()
    }
    k1_results["jazznet-chord-clips"]["valid"] = "report only"
    k3 = dict(
        P1=p1(scored_rows(corpora["guitarset"]["segments"]), gates["P1_min_win_share"]),
        P2=p2(corpora["guitarset"]["pool"], gates["P2_max_flagged_share"]),
    )
    k3["valid"] = k3["P1"]["holds"] and k3["P2"]["holds"]
    outcomes = {}
    for name in cfg["datasets_audited"]:
        corpus = corpora[name]
        rows = scored_rows(corpus["segments"])
        result = dict(
            P1=p1(rows, gates["P1_min_win_share"]),
            P2=p2(corpus["pool"], gates["P2_max_flagged_share"]),
        )
        if name == "jazznet":
            result["P3"] = p3(corpus["segments"], corpus["p3_expected"])
        holds = all(gate["holds"] for gate in result.values())
        wrong = k2(corpus["segments"], cfg["seed"], gates["P1_min_win_share"])
        complete = result.get("P3", {}).get("complete", True)
        a8 = a8_outcome(holds, k1_results[name]["valid"], wrong["valid"], k3["valid"], complete)
        outcomes[name] = dict(rows=rows, gates=result, gates_hold=holds, k2=wrong, a8=a8)
    return outcomes, dict(K1=k1_results, K3=k3)


def write_results(cfg, corpora, outcomes, controls, provenance):
    refuse_overwrite(cfg)
    root = Path(cfg["layout"]["reports_root"])
    decisions = {}
    for name, outcome in outcomes.items():
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        segments, gates = corpora[name]["segments"], outcome["gates"]
        carried, masks = carried_checks(cfg, name)
        status = {check: value["status"] for check, value in carried.items()}
        status["A8"] = outcome["a8"]
        report_only = report(outcome["rows"])
        excluded = corpora[name].get("excluded")
        if excluded is not None:
            masks = masks + [cfg["range"]["mask"]]
            report_only["P1_if_every_excluded_segment_lost"] = note_range.pessimistic_p1(
                gates["P1"], excluded
            )
            report_only["range_exclusion"] = corpora[name]["account"]
            write_table(out / "range_excluded.csv", note_range.excluded_rows(excluded))
        decisions[name] = decide(status, masks)
        write_json(
            out / "pitch_check.json",
            dict(
                protocol=cfg["protocol"],
                gates=gates,
                gates_hold=outcome["gates_hold"],
                controls_valid=dict(
                    K1=controls["K1"][name]["valid"],
                    K2=outcome["k2"]["valid"],
                    K3=controls["K3"]["valid"],
                ),
                a8=outcome["a8"],
                report_only=report_only,
                duplicates=dict(
                    labelled_segments=len(segments),
                    scored_segments=len(outcome["rows"]),
                    counted_once=len(segments) - len(outcome["rows"]),
                    identical_audio_with_different_sets=corpora[name]["conflicts"],
                ),
                provenance=provenance,
            ),
        )
        write_rows(out / "segments.csv", segment_rows(segments))
        write_table(out / "disagreements.csv", disagreement_rows(outcome["rows"]))
        write_json(
            out / "checks.json",
            dict(
                protocol=cfg["protocol"],
                status=status,
                stopped_at="A8" if outcome["a8"] == "fail" else None,
                masks_triggered=masks,
                carried_over=carried,
                A8=dict(
                    status=outcome["a8"],
                    rule="v1.2/v1.2.1 automated audio-pitch check (replaces listening)",
                    receipt=(out / "pitch_check.json").as_posix(),
                ),
                files_excluded_from_later_training=twins(
                    gates["P2"]["flagged_files"], segments + (excluded or [])
                ),
                segments_excluded_from_later_training=(
                    None if excluded is None else (out / "range_excluded.csv").as_posix()
                ),
                mechanical_decision=decisions[name],
            ),
        )
    write_json(
        root / "controls.json",
        dict(
            protocol=cfg["protocol"],
            seed=cfg["seed"],
            **controls,
            K2={name: outcome["k2"] for name, outcome in outcomes.items()},
            provenance=provenance,
        ),
    )
    return decisions


def run(cfg):
    """The one real run: controls K1-K3 and gates P1-P3 for both datasets."""
    require_current(cfg)
    refuse_overwrite(cfg)
    commit = require_tagged_checkout(cfg["tag"])
    if ROOT / "src" not in Path(acr.__file__).resolve().parents:
        raise ValueError("The imported acr package is not this checkout's src/")
    verify_pins(cfg)
    workers = worker_count(cfg)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    corpora, shifts, counts = prepare(cfg)
    tasks = all_tasks(corpora, shifts)
    results = execute(measure, tasks, workers, "chroma")
    print("scoring", flush=True)
    outcomes, controls = evaluate(cfg, corpora, shifts, results, tasks)
    wall = time.perf_counter() - started
    cap = cfg["compute"]["cap_minutes"]
    provenance = dict(
        commit=commit,
        tag=cfg["tag"],
        started_at_utc=started_at,
        wall_seconds=round(wall, 1),
        cap_minutes=cap,
        within_cap=wall <= cap * 60,
        workers=workers,
        threads_per_worker=1,
        audio_tasks=len(tasks),
        segment_counts=counts,
        **environment(),
    )
    decisions = write_results(cfg, corpora, outcomes, controls, provenance)
    return dict(
        a8={name: outcome["a8"] for name, outcome in outcomes.items()},
        decisions=decisions,
        wall_seconds=round(wall, 1),
        reports=cfg["layout"]["reports_root"],
    )
