"""AUX-AUDIT-v1 / v1.1 local driver: A0-A6 + A9 per dataset, A8 listening, A7 Kaggle input.

    python -I -m acr.experiments.auxaudit.run --stage audit --dataset aam
    python -I -m acr.experiments.auxaudit.run --stage package --output runs/exports/...zip

v1.1 (post-hoc amendment), with --config configs/auxaudit/aux-audit-v1.1.json:
    --stage audit --dataset jazznet|guitar-techs   (A0-A2 carry-over, A3'-A5', A6)
    --stage audit --dataset aam                    (C1a report only)
    --stage package --output runs/exports/aux-audit-v1.1-nnls-probe.zip
    --stage session                                (joint A8 play order)
    --stage merge --results <aux-audit-v1.1-nnls-probe-results.zip>

v1.2.1 (A8 replaced by an audio-pitch check; v1.2 stopped before its gate), with
--config configs/auxaudit/aux-audit-v1.2.1.json:
    --stage pitch-count   (note-range exclusion counts from MIDI and file hashes only)
    --stage pitch-smoke   (a few real files, time and shapes only)
    --stage pitch         (controls K1-K3 and gates P1-P3; needs the exp/aux-audit-v1.2.1 tag)

v1.2.2 (AAM A4 rerun without the Demo mixdowns), with
--config configs/auxaudit/aux-audit-v1.2.2.json:
    --stage aam-content   (needs the exp/aux-audit-v1.2.2 tag)

v2 (SECD strict and isolated-guitar-chords), with --config configs/auxaudit/aux-audit-v2.json;
all but v2-smoke need the exp/aux-audit-v2 tag. Stages on one line may run at the same time:
    --stage v2-smoke      (times and shapes only)
    --stage v2-audit --dataset secd | --stage v2-audit --dataset isolated-guitar-chords
        | --stage v2-k3
    --stage v2-leakage    (A6 of both datasets)
    --stage v2-pitch --dataset secd | --stage v2-pitch --dataset isolated-guitar-chords
        | --stage v2-package
    --stage v2-decide     (reads pending until A7 is imported)
    --stage v2-import --results <aux-audit-v2-nnls-probe-results.zip>

v2.2 (SECD only), with --config configs/auxaudit/aux-audit-v2.2.json; all but v22-smoke need
src/ and configs/ to equal the exp/aux-audit-v2.2 tag:
    --stage v22-smoke         (times and shapes only)
    --stage v22-jazznet | --stage v22-strings   (stage V, may run at the same time)
    --stage v22-development   (then commit reports/aux-audit-v2.2/)
    --stage v22-confirmation
    --stage v22-k3            (only if decide asks for it)
    --stage v22-decide

v2.3 (SECD source notes), with --config configs/auxaudit/aux-audit-v2.3.json; all but v23-smoke
need src/ and configs/ to equal the exp/aux-audit-v2.3 tag:
    --stage v23-smoke         (synthetic sound, times and shapes only)
    --stage v23-world1 | --stage v23-world2     (may run at the same time; then commit both receipts)
    --stage v23-notes | --stage v23-rescore     (may run at the same time)
    --stage v23-decide

v3 (RWC-Pop), with --config configs/auxaudit/aux-audit-v3.json; v3-c to v3-g need src/ and configs/
to equal the exp/aux-audit-v3 tag and the finished receipts of the parts before them:
    --stage v3-a          (labels, overlap by title; text files only)
    --stage v3-b-check    (the coordinator's trial again), then --stage v3-b (once, trusted songs)
    --stage v3-c          (ZIP, five-song time trial, chroma), then v3-d (timing), v3-e (pitch)
    --stage v3-f          (sevenths; one part at a time, they share the clock and six processes)
    --stage v3-g          (outcome; also says INVALID when a file check has stopped a part)

v4 (JazzSAMBA and BPSD v3), with --config configs/auxaudit/aux-audit-v4.json:
    --stage v4-b          (the meters on trusted songs; no candidate file)
Everything else names its dataset, needs a valid part B, src/ and configs/ equal to the
exp/aux-audit-v4 tag, and `python -I`. The two datasets may run side by side, with --workers 3 each:
    --stage v4-download --dataset jazzsamba|bpsd    (the only stage that uses the network)
    --stage v4-a (labels), v4-c (five-recording time trial, files, chroma, tuning, MIDI),
        v4-d (timing), v4-e (pitch), v4-f (third and seventh), v4-g (outcome), in this order

Readers run with `python -I`, from the repository root, never inside a data directory.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import soundfile as sf

from acr.common.io import read_json, write_json, write_rows
from acr.data.auxaudit.reference import reference_hashes
from acr.data.auxaudit.signal import inventory
from acr.experiments.auxaudit.common import (
    Ledger,
    load,
    provenance,
    sample,
    unpack,
    where,
    write_outputs,
)

INPUT_NAME = "aux-audit-v1-nnls-probe"
EXCERPT_SECONDS = 10.0
LISTENING_FIELDS = (
    "item",
    "dataset",
    "segment",
    "unit",
    "start_s",
    "end_s",
    "excerpt_start_s",
    "excerpt_end_s",
    "label_raw",
    "label_harte",
    "excerpt_file",
    "excerpt_sha256",
    "answer",
    "note",
)


def adapter(cfg, dataset):
    if dataset == "aam":
        from acr.experiments.auxaudit.aam import AAM

        return AAM(cfg)
    if dataset == "jazznet":
        from acr.experiments.auxaudit.jazznet import Jazznet

        return Jazznet(cfg)
    if dataset == "guitar-techs":
        from acr.experiments.auxaudit.guitar_techs import GuitarTechs

        return GuitarTechs(cfg)
    raise ValueError("Unknown dataset " + dataset)


def references(cfg):
    """Cached GuitarSet/SWD hash table under the ignored work directory."""
    cache = Path(cfg["layout"]["work"]) / "reference-hashes.json"
    if cache.exists():
        return read_json(cache)
    hashes, counts = reference_hashes(".")
    value = dict(hashes=hashes, counts=counts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_json(cache, value)
    return value


def probe_record(cfg, dataset, ds, probes):
    rows = []
    for pid in probes:
        path = ds.probe_file(pid)
        raw = path.read_bytes()
        rows.append(
            dict(
                probe=pid,
                source=path.as_posix(),
                sha256=hashlib.sha256(raw).hexdigest(),
                **inventory(raw),
            )
        )
    return dict(
        status="pending",
        reason="A7 runs on Kaggle CPU (D5); results come back from PhatLavar's run",
        environment="Kaggle CPU, Linux x86_64, pinned src/acr/data/nnls.py (Sonic Annotator 1.7 + "
        "nnls-chroma 4c5f214)",
        recipe="channel mean -> acr.data.nnls.extract (soxr_hq to 44.1 kHz, step 2048, block "
        "16384); checks: finite, non-negative, frames = ceil(resampled samples / 2048) +-1, "
        "CPU s per audio hour",
        kaggle_input=INPUT_NAME + ".zip",
        probes=rows,
    )


def listening(cfg, dataset, ds):
    """A8 sheet: 10 seeded labelled segments; excerpts in the ignored work directory."""
    sheet = where(cfg, "reports", dataset) / "listening.csv"
    if sheet.exists():
        import csv

        with sheet.open(encoding="utf-8") as stream:
            if any(row.get("answer") for row in csv.DictReader(stream)):
                raise FileExistsError("listening.csv already has answers; refusing to overwrite")
    count = cfg["thresholds"]["A8_segments"]
    candidates = {c[0]: c for c in ds.listening_candidates()}
    chosen = sample(list(candidates), count, cfg["seed"])
    folder = where(cfg, "listening_audio", dataset)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, key in enumerate(chosen, 1):
        _, unit, raw, harte, start, stop = candidates[key]
        samples, rate = sf.read(io.BytesIO(ds.listening_audio(unit).read_bytes()), always_2d=True)
        end = min(stop, start + EXCERPT_SECONDS)
        clip = samples[int(round(start * rate)) : int(round(end * rate))].mean(axis=1)
        name = f"{number:02d}.wav"
        buffer = io.BytesIO()
        sf.write(buffer, clip, rate, format="WAV", subtype="PCM_24")
        (folder / name).write_bytes(buffer.getvalue())
        rows.append(
            dict(
                item=number,
                dataset=dataset,
                segment=key,
                unit=unit,
                start_s=round(start, 6),
                end_s=round(stop, 6),
                excerpt_start_s=round(start, 6),
                excerpt_end_s=round(end, 6),
                label_raw=raw,
                label_harte=harte,
                excerpt_file=(folder / name).as_posix(),
                excerpt_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                answer="",
                note="",
            )
        )
    return rows, dict(
        status="pending",
        reason="PhatLavar listens and fills answer = agree / disagree / unsure (D6)",
        candidates=len(candidates),
        sampled=len(rows),
        excerpt_cap_seconds=EXCERPT_SECONDS,
        downmix="channel mean",
    )


def audit(cfg, dataset):
    where(cfg, "reports", dataset).mkdir(parents=True, exist_ok=True)
    ledger = Ledger()
    ledger.run("A0", lambda: provenance(cfg, dataset))
    ledger.run("A1", lambda: unpack(cfg, dataset))
    extras = dict(csv={}, summary={})
    if ledger.stopped_at:
        return write_outputs(cfg, dataset, ledger, extras)
    ds = adapter(cfg, dataset)
    if hasattr(ds, "probe_sample"):
        probes = ds.probe_sample(cfg["seed"])
    else:
        probes = sample(ds.probe_candidates(), 10, cfg["seed"])
    a2 = ledger.run("A2", ds.a2)
    if a2:
        extras["csv"]["inventory.csv"] = a2.pop("rows")
        extras["summary"]["A2"] = a2
    ledger.run("A3", ds.a3)
    ledger.run("A4", ds.a4)
    ledger.run("A5", lambda: ds.a5(probes))
    refs = references(cfg) if not ledger.stopped_at else None
    a6 = ledger.run("A6", lambda: ds.a6(refs["hashes"]))
    if a6:
        a6["reference_counts"] = refs["counts"]
        extras["csv"]["groups.csv"] = a6.pop("groups")
    if ledger.pending("A7", "Kaggle CPU run by PhatLavar (D5)"):
        if probes:
            ledger.results["A7"] = probe_record(cfg, dataset, ds, probes)
        else:
            ledger.results["A7"] = dict(
                status="pending",
                reason="no audio probe files available for this dataset",
                probes=[],
            )
    if ledger.pending("A8", "PhatLavar listening (D6)"):
        rows, record = listening(cfg, dataset, ds)
        ledger.results["A8"] = record
        extras["summary"]["A8"] = record
        if rows:
            write_rows(where(cfg, "reports", dataset) / "listening.csv", rows)
    return write_outputs(cfg, dataset, ledger, extras)


def package(cfg, output):
    """Kaggle Input: the pending A7 probe files of every dataset plus a manifest."""
    output = Path(output)
    if output.name != INPUT_NAME + ".zip" or output.exists():
        raise ValueError(f"Use a fresh output path named {INPUT_NAME}.zip")
    manifest = dict(protocol=cfg["protocol"], seed=cfg["seed"], files=[])
    payload = []
    for dataset in cfg["datasets"]:
        record_path = where(cfg, "reports", dataset) / "nnls_probe.json"
        if not record_path.exists():
            continue
        record = read_json(record_path)
        if record.get("status") != "pending":
            continue
        for number, probe in enumerate(record["probes"], 1):
            source = Path(probe["source"])
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != probe["sha256"]:
                raise ValueError("Probe audio changed since the audit: " + probe["source"])
            member = f"{dataset}/{number:02d}{source.suffix.lower()}"
            manifest["files"].append(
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
    if not payload:
        raise ValueError("No pending A7 probes to package")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_STORED) as archive:
        for member, raw in payload:
            archive.writestr(f"{INPUT_NAME}/{member}", raw)
        archive.writestr(f"{INPUT_NAME}/manifest.json", json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output)
    manifest_sha = hashlib.sha256((json.dumps(manifest, indent=2) + "\n").encode()).hexdigest()
    return output, manifest_sha


def amended(parser, args, cfg):
    """AUX-AUDIT-v1.1 stages (audit: jazznet/guitar-techs, or C1a for aam)."""
    from acr.experiments.auxaudit import amend

    if args.stage == "audit":
        if args.dataset is None:
            parser.error("--dataset is required")
        if args.dataset == "aam":
            print(json.dumps(amend.c1a(cfg), indent=2))
        else:
            print(json.dumps(amend.audit(cfg, args.dataset), indent=2))
    elif args.stage == "package":
        if args.output is None:
            parser.error("--output is required")
        path, manifest_sha, zip_sha = amend.package(cfg, args.output)
        print(path, "manifest sha256", manifest_sha, "zip sha256", zip_sha)
    elif args.stage == "session":
        print(amend.session(cfg))
    else:
        if args.results is None:
            parser.error("--results is required")
        print(json.dumps(amend.merge(cfg, args.results), indent=2))


V2_STAGES = tuple(
    "v2-" + name
    for name in ("smoke", "audit", "leakage", "pitch", "k3", "package", "decide", "import")
)


V22_STAGES = tuple(
    "v22-" + name
    for name in ("smoke", "jazznet", "strings", "development", "confirmation", "k3", "decide")
)


def audit_v22(stage, cfg):
    from acr.experiments.auxaudit import v22_decide, v22_secd, v22_validation

    name = stage.removeprefix("v22-")
    if name in v22_validation.PARTS:
        return v22_validation.validation_stage(cfg, name)
    return {
        "smoke": v22_decide.smoke,
        "development": v22_secd.development_stage,
        "confirmation": v22_secd.confirmation_stage,
        "k3": v22_decide.k3_stage,
        "decide": v22_decide.decide_stage,
    }[name](cfg)


V23_STAGES = tuple(
    "v23-" + name for name in ("smoke", "world1", "world2", "notes", "rescore", "decide")
)


def audit_v23(stage, cfg):
    from acr.experiments.auxaudit import v23_decide, v23_notes, v23_worlds

    name = stage.removeprefix("v23-")
    if name.startswith("world"):
        return v23_worlds.world_stage(cfg, name.removeprefix("world"))
    return {
        "smoke": v23_decide.smoke,
        "notes": v23_notes.notes_stage,
        "rescore": v23_notes.rescore_stage,
        "decide": v23_decide.decide_stage,
    }[name](cfg)


V3_STAGES = tuple("v3-" + name for name in ("a", "b-check", "b", "c", "d", "e", "f", "g"))


def audit_v3(stage, path):
    """One part. A failed file check or time limit is written into the part's receipt."""
    from acr.experiments.auxaudit import v3_audit, v3_common, v3_decide, v3_meters
    from acr.experiments.f_aam.run import require_source

    part, function = {
        "a": ("A", v3_audit.labels_part),
        "b-check": ("B0", v3_meters.code_check),
        "b": ("B", v3_meters.meter_part),
        "c": ("C", v3_audit.features_part),
        "d": ("D", v3_audit.timing_part),
        "e": ("E", v3_audit.pitch_part),
        "f": ("F", v3_audit.sevenths_part),
        "g": ("G", v3_decide.decide_part),
    }[stage.removeprefix("v3-")]
    cfg = v3_common.load(path)
    if part in "CDEFG":
        require_source(cfg["tag"])
    clock = v3_common.clock(cfg)
    try:
        receipt = function(cfg, clock)
    except v3_common.Stopped as stop:
        receipt = v3_common.write_receipt(cfg, part, "STOP", clock, reason=str(stop))
    except v3_common.Halt as halt:
        receipt = v3_common.write_receipt(cfg, part, halt.status, clock, reason=str(halt))
    return {k: receipt[k] for k in ("status", "reason", "outcome", "reasons") if k in receipt}


V4_STAGES = tuple("v4-" + name for name in ("b", "download", "a", "c", "d", "e", "f", "g"))


def audit_v4(stage, path, dataset, workers):
    """One part of one dataset. A failed file check or time limit goes into the part's receipt."""
    from acr.experiments.auxaudit import v4_audit, v4_common, v4_decide, v4_download, v4_meters
    from acr.experiments.auxaudit.v3_common import Halt, Stopped
    from acr.experiments.f_aam.run import require_source

    name = stage.removeprefix("v4-")
    part = name if name == "download" else name.upper()
    cfg = v4_common.load(path)
    if part == v4_common.METERS:
        receipt = v4_meters.meter_part(cfg, v4_common.clock(cfg), workers)
        return {k: receipt[k] for k in ("status", "valid")}
    require_source(cfg["tag"])
    if not sys.flags.isolated:
        raise ValueError("Candidate files are untrusted; run with python -I")
    function = {
        "download": v4_download.download_part,
        "A": v4_audit.labels_part,
        "C": v4_audit.features_part,
        "D": v4_audit.timing_part,
        "E": v4_audit.pitch_part,
        "F": v4_audit.played_part,
        "G": v4_decide.decide_part,
    }[part]
    clock = v4_common.clock(cfg, dataset)
    try:
        receipt = function(cfg, dataset, clock, workers)
    except Stopped as stop:
        receipt = v4_common.write_receipt(cfg, part, "STOP", dataset, clock, reason=str(stop))
    except Halt as halt:
        receipt = v4_common.write_receipt(cfg, part, halt.status, dataset, clock, reason=str(halt))
    return {k: receipt[k] for k in ("status", "reason", "outcome", "reasons") if k in receipt}


def audit_v2(parser, args, cfg):
    from acr.experiments.auxaudit import v2_audit, v2_decide, v2_pitch

    if args.stage in ("v2-audit", "v2-pitch"):
        if args.dataset not in v2_audit.DATASETS:
            parser.error("--dataset must be one of " + ", ".join(v2_audit.DATASETS))
        stage = v2_audit.audit if args.stage == "v2-audit" else v2_pitch.pitch_stage
        return stage(cfg, args.dataset)
    if args.stage == "v2-import":
        if args.results is None:
            parser.error("--results is required")
        return v2_decide.import_results(cfg, args.results)
    return {
        "v2-smoke": v2_pitch.smoke,
        "v2-leakage": v2_audit.leakage,
        "v2-k3": v2_pitch.k3_stage,
        "v2-package": v2_decide.package,
        "v2-decide": v2_decide.decide_stage,
    }[args.stage](cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/auxaudit/aux-audit-v1.json"))
    parser.add_argument(
        "--stage",
        choices=(
            "audit",
            "package",
            "session",
            "merge",
            "pitch-count",
            "pitch-smoke",
            "pitch",
            "aam-content",
            *V2_STAGES,
            *V22_STAGES,
            *V23_STAGES,
            *V3_STAGES,
            *V4_STAGES,
        ),
        required=True,
    )
    parser.add_argument(
        "--dataset",
        choices=(
            "aam",
            "jazznet",
            "guitar-techs",
            "secd",
            "isolated-guitar-chords",
            "jazzsamba",
            "bpsd",
        ),
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), help="v4 only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    cfg = load(args.config)
    if cfg["protocol"] == "aux-audit-v1.2":
        parser.error("aux-audit-v1.2 stopped before its gate (W2 failed); use aux-audit-v1.2.1")
    if (cfg["protocol"] == "aux-audit-v1.2.1") != args.stage.startswith("pitch"):
        parser.error("pitch stages go with configs/auxaudit/aux-audit-v1.2.1.json and only with it")
    if (cfg["protocol"] == "aux-audit-v1.2.2") != (args.stage == "aam-content"):
        parser.error(
            "aam-content goes with configs/auxaudit/aux-audit-v1.2.2.json and only with it"
        )
    if (cfg["protocol"] == "aux-audit-v2") != args.stage.startswith("v2-"):
        parser.error("v2 stages go with configs/auxaudit/aux-audit-v2.json and only with it")
    if (cfg["protocol"] == "aux-audit-v2.2") != args.stage.startswith("v22-"):
        parser.error("v22 stages go with configs/auxaudit/aux-audit-v2.2.json and only with it")
    if (cfg["protocol"] == "aux-audit-v2.3") != args.stage.startswith("v23-"):
        parser.error("v23 stages go with configs/auxaudit/aux-audit-v2.3.json and only with it")
    if (cfg["protocol"] == "aux-audit-v3") != args.stage.startswith("v3-"):
        parser.error("v3 stages go with configs/auxaudit/aux-audit-v3.json and only with it")
    if (cfg["protocol"] == "aux-audit-v4") != args.stage.startswith("v4-"):
        parser.error("v4 stages go with configs/auxaudit/aux-audit-v4.json and only with it")
    if args.stage.startswith("v4-"):
        if (args.stage == "v4-b") != (args.dataset not in ("jazzsamba", "bpsd")):
            parser.error("--dataset jazzsamba or bpsd goes with every v4 stage except v4-b")
        found = audit_v4(args.stage, args.config, args.dataset, args.workers)
        print(json.dumps(found, indent=2))
        raise SystemExit(0 if found["status"] == "complete" else 3)
    if args.stage.startswith("v3-"):
        found = audit_v3(args.stage, args.config)
        print(json.dumps(found, indent=2))
        raise SystemExit(0 if found["status"] == "complete" else 3)
    if args.stage.startswith("v23-"):
        print(json.dumps(audit_v23(args.stage, cfg), indent=2))
        return
    if args.stage.startswith("v22-"):
        print(json.dumps(audit_v22(args.stage, cfg), indent=2))
        return
    if args.stage.startswith("v2-"):
        print(json.dumps(audit_v2(parser, args, cfg), indent=2))
        return
    if args.stage == "aam-content":
        from acr.experiments.auxaudit import aam_content

        print(json.dumps(aam_content.run(cfg), indent=2))
        return
    if args.stage.startswith("pitch"):
        from acr.experiments.auxaudit import pitch_check

        stages = {
            "pitch-count": pitch_check.count,
            "pitch-smoke": pitch_check.smoke,
            "pitch": pitch_check.run,
        }
        print(json.dumps(stages[args.stage](cfg), indent=2))
        return
    if cfg["protocol"] == "aux-audit-v1.1":
        amended(parser, args, cfg)
        return
    if args.stage in ("session", "merge"):
        parser.error(args.stage + " needs the v1.1 config (configs/auxaudit/aux-audit-v1.1.json)")
    if args.stage == "audit":
        if args.dataset is None:
            parser.error("--dataset is required")
        print(json.dumps(audit(cfg, args.dataset), indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        path, manifest_sha = package(cfg, args.output)
        print(path, "manifest sha256", manifest_sha)


if __name__ == "__main__":
    main()
