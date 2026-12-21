"""AUX-AUDIT-v1.1 stages: carry-over A0-A2, amended audit, C1a, joint A7 package, A8 session
and the merge of the returned Kaggle results. Called from `run.py` with the v1.1 config."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from acr.common.archives import check_names
from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit.archive import file_digests
from acr.data.auxaudit.signal import boundary_hits, mono, onsets
from acr.data.auxaudit.timing import split_initial
from acr.experiments.auxaudit.common import Ledger, unpack, where, write_outputs

INPUT_NAME = "aux-audit-v1.1-nnls-probe"
RESULTS_ROOT = "aux-audit-v1.1-nnls-probe-results"
TAG = "exp/aux-audit-v1.1"
V1_INPUT_NAME = "aux-audit-v1-nnls-probe"
AMENDED = ("A3", "A4", "A5", "A6")
MIDI_RATE = 44100


def adapter(cfg, dataset):
    if dataset == "jazznet":
        from acr.experiments.auxaudit.jazznet_v11 import JazznetV11

        return JazznetV11(cfg)
    if dataset == "guitar-techs":
        from acr.experiments.auxaudit.guitar_techs_v11 import GuitarTechsV11

        return GuitarTechsV11(cfg)
    raise ValueError("v1.1 audits only jazznet and guitar-techs: " + dataset)


def carry_a0(cfg, dataset):
    """A0 carry-over: local archives must hash exactly as in the v1 provenance receipt."""
    receipt = where(cfg, "v1_reports", dataset) / "provenance.json"
    v1 = read_json(receipt)["A0"]
    pins = {row["key"]: row for row in v1["files"]}
    failures = [] if v1["status"] == "pass" else ["v1 A0 status is not pass"]
    rows = []
    for item in cfg["datasets"][dataset]["files"]:
        path = where(cfg, "archives", dataset) / item["key"]
        pin = pins.get(item["key"])
        if pin is None or not path.is_file():
            failures.append("missing archive or v1 pin: " + item["key"])
            continue
        md5, sha = file_digests(path)
        same = sha == pin["sha256"] and md5 == pin["md5"]
        if not same:
            failures.append("hash differs from v1 provenance: " + item["key"])
        rows.append(dict(key=item["key"], sha256=sha, md5=md5, equals_v1=same))
    return dict(
        status="fail" if failures else "pass",
        failures=failures,
        rule=cfg["carry_over"]["A0"],
        v1_receipt=receipt.as_posix(),
        v1_receipt_sha256=sha256_file(receipt),
        files=rows,
    )


def carry_a2(cfg, dataset, ds):
    """A2 carry-over: the re-run inventory must equal the v1 A2 summary."""
    result = ds.a2()
    v1 = read_json(where(cfg, "v1_reports", dataset) / "checks.json")["A2"]
    keys = ("audio_files", "bad_audio_files")
    differs = [k for k in keys if result[k] != v1[k]]
    if abs(result["total_audio_seconds"] - v1["total_audio_seconds"]) > 1e-6:
        differs.append("total_audio_seconds")
    result.pop("rows")
    if differs:
        result["status"] = "fail"
    result.update(
        carry_over_rule=cfg["carry_over"]["A2"],
        differs_from_v1=differs,
        inventory_csv="unchanged; see "
        + (where(cfg, "v1_reports", dataset) / "inventory.csv").as_posix(),
    )
    return result


def audit(cfg, dataset):
    """A0-A2 carry-over, A3'-A5', A6, pending A7/A8 for jazznet or guitar-techs."""
    from acr.experiments.auxaudit.run import listening, probe_record, references

    where(cfg, "reports", dataset).mkdir(parents=True, exist_ok=True)
    ledger = Ledger()
    ledger.run("A0", lambda: carry_a0(cfg, dataset))
    ledger.run("A1", lambda: unpack(cfg, dataset))
    extras = dict(csv={}, summary=dict(protocol=cfg["protocol"]))
    if ledger.stopped_at:
        return write_outputs(cfg, dataset, ledger, extras)
    ds = adapter(cfg, dataset)
    probes = ds.probe_sample(cfg["seed"])
    a2 = ledger.run("A2", lambda: carry_a2(cfg, dataset, ds))
    if a2:
        extras["summary"]["A2"] = {k: v for k, v in a2.items() if k != "rows"}
    ledger.run("A3", ds.a3)
    ledger.run("A4", ds.a4)
    ledger.run("A5", lambda: ds.a5(probes))
    refs = references(cfg) if not ledger.stopped_at else None
    a6 = ledger.run("A6", lambda: ds.a6(refs["hashes"]))
    if a6:
        a6["reference_counts"] = refs["counts"]
        groups = a6.pop("groups")
        a6["groups_summary"] = dict(units=len(groups), groups=len({g["group"] for g in groups}))
    if ledger.pending("A7", "joint Kaggle CPU run by PhatLavar (v1.1 D5)"):
        ledger.results["A7"] = probe_record(cfg, dataset, ds, probes)
        ledger.results["A7"]["kaggle_input"] = INPUT_NAME + ".zip"
    if ledger.pending("A8", "joint PhatLavar listening session (v1.1 D6)"):
        rows, record = listening(cfg, dataset, ds)
        ledger.results["A8"] = record
        extras["summary"]["A8"] = record
        if rows:
            write_rows(where(cfg, "reports", dataset) / "listening.csv", rows)
    return write_outputs(cfg, dataset, ledger, extras)


def c1a(cfg):
    """AAM: v1 A5 recomputed with the C1 clip-initial rule (report only, no gate)."""
    from acr.experiments.auxaudit.aam import AAM

    ds = AAM(cfg)
    v1 = read_json(where(cfg, "v1_reports", "aam") / "timing.json")
    tolerance = cfg["thresholds"]["A5_tolerance_seconds"]
    midi_hits, midi_initial = [], 0
    for sid, segments in sorted(ds.segments.items()):
        starts = np.array(sorted({n[0] for n in ds.notes(sid)}))
        kept, initial = split_initial([s[2] for s in segments[1:]], MIDI_RATE)
        midi_initial += len(initial)
        midi_hits.extend(h for _, _, h in boundary_hits(kept, starts, tolerance))
    audio_hits, audio_initial, rows = [], 0, []
    for sid in v1["audio"]["probe_songs"]:
        samples, rate = mono(ds.probe_file(sid).read_bytes())
        detected = onsets(samples, rate)
        kept, initial = split_initial([s[2] for s in ds.segments[sid][1:]], rate)
        audio_initial += len(initial)
        hits = [h for _, _, h in boundary_hits(kept, detected, tolerance)]
        audio_hits.extend(hits)
        rows.append(dict(song=sid, boundaries=len(kept), hits=sum(hits), initial=len(initial)))
    midi_fraction = float(np.mean(midi_hits)) if midi_hits else None
    audio_fraction = float(np.mean(audio_hits)) if audio_hits else None
    result = dict(
        status="report only (no gate; the AAM decision stays under v1)",
        rule=cfg["amendments"]["C1a"],
        tolerance_seconds=tolerance,
        midi=dict(
            boundaries=len(midi_hits),
            clip_initial_excluded=midi_initial,
            hit_fraction=midi_fraction,
            v1_hit_fraction=v1["midi"]["hit_fraction"],
            identical_to_v1=midi_fraction == v1["midi"]["hit_fraction"],
        ),
        audio=dict(
            boundaries=len(audio_hits),
            clip_initial_excluded=audio_initial,
            hit_fraction=audio_fraction,
            v1_hit_fraction=v1["audio"]["hit_fraction"],
            identical_to_v1=audio_fraction == v1["audio"]["hit_fraction"],
            per_song=rows,
        ),
    )
    out = where(cfg, "reports", "aam")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "timing_initial_rule.json", result)
    return result


def passes_to_a7(cfg, dataset):
    path = where(cfg, "reports", dataset) / "checks.json"
    if not path.exists():
        return False
    checks = read_json(path)
    return checks["stopped_at"] is None and all(
        checks["status"][c] in ("pass", "mask") for c in ("A0", "A1", "A2") + AMENDED
    )


def manifest_text(manifest):
    return json.dumps(manifest, indent=2) + "\n"


def package(cfg, output):
    """Joint A7 Kaggle Input: the v1 AAM probes byte-identical, plus passing v1.1 datasets."""
    output = Path(output)
    if output.as_posix() != cfg["layout"]["kaggle_input"] or output.exists():
        raise ValueError("Use the fresh v1.1 output path " + cfg["layout"]["kaggle_input"])
    v1_zip = Path(cfg["layout"]["v1_kaggle_input"])
    payload, files = [], []
    with zipfile.ZipFile(v1_zip) as archive:
        v1_manifest = json.loads(archive.read(f"{V1_INPUT_NAME}/manifest.json"))
        for item in v1_manifest["files"]:
            if item["dataset"] != "aam":
                continue
            raw = archive.read(f"{V1_INPUT_NAME}/{item['member']}")
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("v1 AAM probe differs from its manifest: " + item["member"])
            files.append(dict(item))
            payload.append((item["member"], raw))
    passing = [d for d in cfg["datasets_audited"] if passes_to_a7(cfg, d)]
    if not passing:
        raise ValueError("No v1.1 dataset passes A3'-A6: run the v1 ZIP unchanged")
    for dataset in passing:
        record = read_json(where(cfg, "reports", dataset) / "nnls_probe.json")
        if record.get("status") != "pending":
            raise ValueError("A7 record is not pending: " + dataset)
        for number, probe in enumerate(record["probes"], 1):
            source = Path(probe["source"])
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != probe["sha256"]:
                raise ValueError("Probe audio changed since the audit: " + probe["source"])
            member = f"{dataset}/{number:02d}{source.suffix.lower()}"
            files.append(
                dict(
                    dataset=dataset,
                    probe=probe["probe"],
                    member=member,
                    sha256=probe["sha256"],
                    sample_rate=probe["sample_rate"],
                    channels=probe["channels"],
                    audio_frames=probe["frames"],
                )
            )
            payload.append((member, raw))
    manifest = dict(
        protocol=cfg["protocol"],
        seed=cfg["seed"],
        aam_from=dict(
            input=v1_zip.as_posix(),
            zip_sha256=sha256_file(v1_zip),
            manifest_sha256=hashlib.sha256(manifest_text(v1_manifest).encode()).hexdigest(),
        ),
        datasets=["aam"] + passing,
        files=files,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_STORED) as archive:
        for member, raw in payload:
            archive.writestr(f"{INPUT_NAME}/{member}", raw)
        archive.writestr(f"{INPUT_NAME}/manifest.json", manifest_text(manifest))
    temporary.replace(output)
    text = manifest_text(manifest).encode()
    return output, hashlib.sha256(text).hexdigest(), sha256_file(output)


def read_sheet(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sheets(cfg):
    """Per-dataset listening sheets with a pending A8 (AAM from v1, others from v1.1)."""
    result = []
    for dataset, folder in [("aam", Path(cfg["layout"]["aam_results"]))] + [
        (d, where(cfg, "reports", d)) for d in cfg["datasets_audited"]
    ]:
        checks, sheet = folder / "checks.json", folder / "listening.csv"
        if checks.exists() and sheet.exists():
            if read_json(checks)["status"].get("A8") == "pending":
                result.append((dataset, sheet))
    return result


def session(cfg):
    """One A8 session: every pending excerpt, play order shuffled with the session seed."""
    folder = Path(cfg["layout"]["session_audio"])
    sheet = Path(cfg["layout"]["session_sheet"])
    if folder.exists() or sheet.exists():
        raise FileExistsError("Listening session already built; refusing to overwrite")
    items = []
    for dataset, path in sheets(cfg):
        for row in read_sheet(path):
            raw = Path(row["excerpt_file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["excerpt_sha256"]:
                raise ValueError("Excerpt differs from its sheet: " + row["excerpt_file"])
            items.append((dataset, path, row, raw))
    order = np.random.default_rng(cfg["session_seed"]).permutation(len(items))
    folder.mkdir(parents=True)
    rows = []
    for play, index in enumerate(order, 1):
        dataset, path, row, raw = items[int(index)]
        target = folder / f"{play:02d}.wav"
        target.write_bytes(raw)
        rows.append(
            dict(
                play=play,
                dataset=dataset,
                item=row["item"],
                segment=row["segment"],
                label_harte=row["label_harte"],
                excerpt_file=target.as_posix(),
                excerpt_sha256=row["excerpt_sha256"],
                answer_sheet=path.as_posix(),
            )
        )
    write_rows(sheet, rows)
    return dict(excerpts=len(rows), datasets=sorted({r["dataset"] for r in rows}), sheet=sheet)


def tag_commit(tag=TAG):
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", tag + "^{commit}"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def a8_status(sheet, minimum):
    if not Path(sheet).exists():
        return "pending", None
    rows = read_sheet(sheet)
    answers = [r["answer"].strip().lower() for r in rows]
    if not rows or any(a not in ("agree", "disagree", "unsure") for a in answers):
        return "pending", None
    agree = answers.count("agree")
    return ("pass" if agree >= minimum else "fail"), agree


def decide(summary):
    status = summary["status"]
    failed = [c for c in status if status[c] == "fail"]
    summary["stopped_at"] = failed[0] if failed else None
    if failed:
        decision = "REJECT"
    elif any(s == "pending" for s in status.values()):
        decision = "pending (A7/A8 not yet returned)"
    elif summary.get("masks_triggered"):
        decision = "ADMIT-WITH-MASK (candidate for a later training protocol)"
    else:
        decision = "ADMIT (candidate for a later training protocol)"
    summary["mechanical_decision_so_far"] = decision
    return summary


def merge(cfg, results, commit_of_tag=tag_commit):
    """Verify the returned results ZIP and write A7 (and A8 when answered) per dataset."""
    results = Path(results)
    results_sha = sha256_file(results)
    with zipfile.ZipFile(cfg["layout"]["kaggle_input"]) as source:
        pinned = source.read(f"{INPUT_NAME}/manifest.json")
    manifest = json.loads(pinned)
    with zipfile.ZipFile(results) as archive:
        names = archive.namelist()
        check_names(names, RESULTS_ROOT + "/")
        if archive.read(f"{RESULTS_ROOT}/manifest.json") != pinned:
            raise ValueError("Results manifest differs from the pinned Kaggle Input")
        run = json.loads(archive.read(f"{RESULTS_ROOT}/run.json"))
        expected = commit_of_tag()
        if expected is None or run.get("commit") != expected:
            raise ValueError(f"Results commit {run.get('commit')} != {TAG} ({expected})")
        records = {}
        for dataset in manifest["datasets"]:
            name = f"{RESULTS_ROOT}/full/out/nnls_probe-{dataset}.json"
            if name not in names:
                raise ValueError("Missing full probe result: " + dataset)
            records[dataset] = json.loads(archive.read(name))
    by_member = {f["member"]: f for f in manifest["files"]}
    written = {}
    for dataset, record in records.items():
        rows = record["probes"]
        members = sorted(r["member"] for r in rows)
        wanted = sorted(f["member"] for f in manifest["files"] if f["dataset"] == dataset)
        if record.get("smoke") or members != wanted:
            raise ValueError("Full probe rows do not match the manifest: " + dataset)
        for row in rows:
            if row["sha256"] != by_member[row["member"]]["sha256"]:
                raise ValueError("Probe SHA-256 differs from the manifest: " + row["member"])
        failed = [r["member"] for r in rows if not r["extraction_ok"]]
        result = dict(
            status="fail" if failed else "pass",
            hard_criterion="extraction fails on any probe (v1 A7)",
            failed_probes=failed,
            all_finite=all(r.get("finite", False) for r in rows),
            all_non_negative=all(r.get("non_negative", False) for r in rows),
            all_frames_within_tolerance=all(r.get("frames_ok", False) for r in rows),
            frame_tolerance=cfg["thresholds"]["A7_frame_tolerance"],
            cpu_seconds_per_audio_hour=record.get("cpu_seconds_per_audio_hour"),
            results_zip=results.name,
            results_zip_sha256=results_sha,
            input_manifest_sha256=hashlib.sha256(pinned).hexdigest(),
            commit=run["commit"],
            merged_by=cfg["protocol"],
            probes=rows,
            environment=record.get("environment"),
        )
        folder = (
            Path(cfg["layout"]["aam_results"])
            if dataset == "aam"
            else where(cfg, "reports", dataset)
        )
        target = folder / "nnls_probe.json"
        if target.exists():
            existing = read_json(target)
            if existing.get("status") != "pending" and existing != result:
                raise FileExistsError("A different A7 result already exists: " + target.as_posix())
        write_json(target, result)
        checks = read_json(folder / "checks.json")
        checks["status"]["A7"] = result["status"]
        checks["A7"] = dict(status=result["status"], results_zip_sha256=results_sha)
        a8, agree = a8_status(folder / "listening.csv", cfg["thresholds"]["A8_min_agree"])
        if checks["status"].get("A8") in ("pending", "pass", "fail"):
            checks["status"]["A8"] = a8
            checks["A8_agree"] = agree
        write_json(folder / "checks.json", decide(checks))
        written[dataset] = checks["mechanical_decision_so_far"]
    return dict(results_zip_sha256=results_sha, decisions=written)
