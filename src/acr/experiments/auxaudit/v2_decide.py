"""AUX-AUDIT-v2 decision, the A7 Kaggle input and the import of its returned ZIP."""

import hashlib
import json
from pathlib import Path
import zipfile

from acr.common.archives import check_names
from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.experiments.auxaudit.amend import tag_commit
from acr.experiments.auxaudit.common import CHECKS, sample
from acr.experiments.auxaudit.pitch_check import a8_outcome, git
from acr.experiments.auxaudit.v2_audit import (
    DATASETS,
    PROTOCOL,
    audio_hashes,
    passed_a0_to_a6,
    read_table,
    refuse_overwrite,
    reports,
)

INPUT_NAME = "aux-audit-v2-nnls-probe"
RESULTS_ROOT = "aux-audit-v2-nnls-probe-results"
NOT_APPLICABLE = {("isolated-guitar-chords", "A4")}
PENDING = "pending"
ADMIT = "ADMIT-WITH-MASK (candidate, train side only, after the result-verifier)"
INCONCLUSIVE = "INCONCLUSIVE (not admitted, not passed to a listener)"


def decide(dataset, status):
    """Section 6 outcome. `not_applicable` is accepted only for A4 of isolated-guitar-chords."""
    if set(status) != set(CHECKS):
        raise ValueError("Status must hold exactly A0-A8")
    for check, value in status.items():
        allowed = {"pass", "fail"}
        if (dataset, check) in NOT_APPLICABLE:
            allowed = {"not_applicable"}
        elif check == "A4":
            allowed.add("mask")
        elif check == "A8":
            allowed.add("inconclusive")
        allowed |= {"not run", PENDING}
        if value not in allowed:
            raise ValueError(f"{dataset} {check} may not be {value!r}")
    if any(status[c] == "fail" for c in CHECKS[:7]):
        return "REJECT"
    if any(status[c] == "not run" for c in CHECKS[:7]) or PENDING in (status["A7"], status["A8"]):
        return "pending (not admitted)"
    if "not run" in (status["A7"], status["A8"]) or PENDING in status.values():
        return "pending (not admitted)"
    if status["A7"] == "fail" or status["A8"] == "fail":
        return "REJECT"
    return ADMIT if status["A8"] == "pass" else INCONCLUSIVE


def pitch_outcome(record, k3):
    """A8 of one dataset from its pitch receipt and the shared K3 receipt."""
    controls = record["controls"]
    return a8_outcome(
        record["gates_hold"],
        controls["K1"]["valid"] and controls["K4"]["valid"],
        controls["K2"]["valid"],
        k3["valid"],
        record["gates"]["P3"]["complete"],
    )


def current_status(cfg, dataset):
    """Status A0-A8 from the receipts on disk; whatever has not been produced is pending."""
    out = reports(cfg, dataset)
    status = passed_a0_to_a6(cfg, dataset)
    if status is None:
        raise FileNotFoundError(f"Run the audit and leakage stages of {dataset} first")
    if any(value == "fail" for value in status.values()):
        return dict(status, A7="not run", A8="not run")
    k3 = Path(cfg["layout"]["reports_root"]) / "k3.json"
    probe, pitch_file = out / "nnls_probe.json", out / "pitch_check.json"
    status["A7"] = read_json(probe)["status"] if probe.exists() else PENDING
    ready = pitch_file.exists() and k3.exists()
    status["A8"] = pitch_outcome(read_json(pitch_file), read_json(k3)["K3"]) if ready else PENDING
    return status


def write_checks(cfg, dataset):
    """checks.json; a pending decision may be completed, a final one is never overwritten."""
    out = reports(cfg, dataset)
    path = out / "checks.json"
    status = current_status(cfg, dataset)
    decision = decide(dataset, status)
    if path.exists():
        previous = read_json(path)
        final = not previous["mechanical_decision"].startswith("pending")
        if final and (previous["status"], previous["mechanical_decision"]) != (status, decision):
            raise FileExistsError("Refusing to overwrite a final decision: " + path.as_posix())
        if final:
            return decision
    names = ("audit", "labels", "content", "timing", "leakage", "nnls_probe", "pitch_check")
    files = [out / f"{name}.json" for name in names]
    files.append(Path(cfg["layout"]["reports_root"]) / "k3.json")
    write_json(
        path,
        dict(
            protocol=PROTOCOL,
            dataset=dataset,
            status=status,
            stopped_at=next((c for c in CHECKS if status[c] == "fail"), None),
            mechanical_decision=decision,
            mask="protocol section 2 as amended by v2.1 (L1-L5, S1-S6): only clips with an empty rule in clips.csv, "
            "only their kept frames; everything else is X, never N",
            allowed_use="train side only, never for scoring F",
            receipts={p.as_posix(): sha256_file(p) for p in files if p.exists()},
        ),
    )
    return decision


def require_tagged_sources(cfg):
    """src/ and configs/ equal the tag; HEAD may be later, because receipts get committed."""
    commit = tag_commit(cfg["tag"])
    if commit is None:
        raise ValueError("Missing tag " + cfg["tag"])
    changed = git("diff", "--name-only", commit, "--", "src", "configs")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "src", "configs")
    if changed or untracked:
        raise ValueError(f"src/ or configs/ differ from {cfg['tag']}:\n{changed}{untracked}")
    return commit


def decide_stage(cfg):
    require_tagged_sources(cfg)
    return {dataset: write_checks(cfg, dataset) for dataset in DATASETS}


# A7


def manifest_text(manifest):
    return (json.dumps(manifest, indent=2) + "\n").encode()


def package(cfg):
    """One Kaggle Input ZIP: 10 clips per dataset that passed A0-A6. Returns path and hashes."""
    output = Path(cfg["layout"]["kaggle_input"])
    refuse_overwrite([output])
    require_tagged_sources(cfg)
    manifest = dict(protocol=PROTOCOL, seed=cfg["seed"], datasets=[], files=[])
    payload = []
    for dataset in DATASETS:
        status = passed_a0_to_a6(cfg, dataset)
        if status is None:
            raise FileNotFoundError(f"Run the audit and leakage stages of {dataset} first")
        if "fail" in status.values():
            continue
        clips = {
            r["clip"]: r for r in read_table(reports(cfg, dataset) / "clips.csv") if r["rule"] == ""
        }
        manifest["datasets"].append(dataset)
        chosen = sample(list(clips), cfg["a7"]["clips_per_dataset"], cfg["seed"])
        for number, name in enumerate(chosen, 1):
            raw = Path(clips[name]["file"]).read_bytes()
            sha, _, rate, shape = audio_hashes(raw)
            if sha != clips[name]["sha256"]:
                raise ValueError("Probe audio changed since the audit: " + name)
            member = f"{dataset}/{number:02d}.wav"
            row = dict(dataset=dataset, probe=name, member=member, sha256=sha)
            row.update(sample_rate=rate, audio_frames=shape[0], channels=shape[1])
            manifest["files"].append(row)
            payload.append((member, raw))
    if not payload:
        raise ValueError("No dataset passed A0-A6; there is nothing to probe")
    text = manifest_text(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_STORED) as archive:
        for member, raw in payload:
            archive.writestr(f"{INPUT_NAME}/{member}", raw)
        archive.writestr(f"{INPUT_NAME}/manifest.json", text)
    temporary.replace(output)
    return dict(
        path=output.as_posix(),
        zip_sha256=sha256_file(output),
        manifest_sha256=hashlib.sha256(text).hexdigest(),
        next="paste manifest_sha256 into MANIFEST_SHA256 of the a03 notebook",
    )


def probe_result(record, wanted, tolerance):
    """Check one returned per-dataset record against the manifest and judge it again."""
    rows = record["probes"]
    if record.get("smoke") or sorted(r["member"] for r in rows) != sorted(wanted):
        raise ValueError("Probe rows do not match the manifest")
    for row in rows:
        if row["sha256"] != wanted[row["member"]]["sha256"]:
            raise ValueError("Probe SHA-256 differs from the manifest: " + row["member"])
    failed = [r["member"] for r in rows if not r["extraction_ok"]]
    return dict(
        status="fail" if failed else "pass",
        failed_probes=failed,
        all_finite=all(r.get("finite", False) for r in rows),
        all_non_negative=all(r.get("non_negative", False) for r in rows),
        all_frames_within_tolerance=all(
            r["extraction_ok"] and abs(r["frame_difference"]) <= tolerance for r in rows
        ),
        cpu_seconds_per_audio_hour=record.get("cpu_seconds_per_audio_hour"),
        environment=record.get("environment"),
        probes=rows,
    )


def verified_results(cfg, results, commit):
    """dataset -> A7 record from the returned ZIP, after checking its manifest, commit and rows."""
    with zipfile.ZipFile(cfg["layout"]["kaggle_input"]) as source:
        pinned = source.read(f"{INPUT_NAME}/manifest.json")
    manifest = json.loads(pinned)
    records = {}
    with zipfile.ZipFile(results) as archive:
        names = archive.namelist()
        check_names(names, RESULTS_ROOT + "/")
        if archive.read(f"{RESULTS_ROOT}/manifest.json") != pinned:
            raise ValueError("Results manifest differs from the Kaggle Input")
        run = json.loads(archive.read(f"{RESULTS_ROOT}/run.json"))
        if run.get("commit") != commit:
            raise ValueError(f"Results commit {run.get('commit')} != {cfg['tag']} ({commit})")
        for dataset in manifest["datasets"]:
            wanted = {f["member"]: f for f in manifest["files"] if f["dataset"] == dataset}
            by_recipe = {}
            for recipe, percent in (("full", 0), ("rollon1", 1)):
                name = f"{RESULTS_ROOT}/{recipe}/out/nnls_probe-{dataset}.json"
                if name not in names:
                    raise ValueError("Missing result: " + name)
                record = json.loads(archive.read(name))
                tools = record["environment"]["tools"]
                if tools.get("spectral_rollon_percent", 0) != percent:
                    raise ValueError(f"{name} was not extracted with rollon {percent}")
                by_recipe[recipe] = probe_result(record, wanted, cfg["a7"]["frame_tolerance"])
            records[dataset] = dict(
                status=by_recipe["full"]["status"],
                hard_criterion="extraction fails on any probe, rollon 0 (v1 A7)",
                rollon_0=by_recipe["full"],
                rollon_1_report_only=by_recipe["rollon1"],
                results_zip=Path(results).name,
                results_zip_sha256=sha256_file(results),
                input_manifest_sha256=hashlib.sha256(pinned).hexdigest(),
                commit=commit,
            )
    return records


def import_results(cfg, results):
    """Verify the returned ZIP, write A7 and compute the decision again."""
    commit = require_tagged_sources(cfg)
    records = verified_results(cfg, results, commit)
    targets = {dataset: reports(cfg, dataset) / "nnls_probe.json" for dataset in records}
    for dataset, path in targets.items():
        if path.exists() and read_json(path) != records[dataset]:
            raise FileExistsError("A different A7 result exists: " + path.as_posix())
    for dataset, path in targets.items():
        write_json(path, records[dataset])
    return {dataset: write_checks(cfg, dataset) for dataset in DATASETS}
