"""Auxiliary NNLS cache for F-AUX-v1: select, mask, extract (rollon 1), join, package, parity.

    python -m acr.experiments.f_aux.cache --stage build    # local, Windows + WSL Ubuntu
    python -m acr.experiments.f_aux.cache --stage package  # one PRIVATE Kaggle Input ZIP
    python -m acr.experiments.f_aux.cache --stage parity --input <installed input> --output <json>

Every clip is extracted alone by its own Sonic Annotator process; a launch only groups processes.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

import librosa
import numpy as np
import soundfile as sf

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json, write_rows
from acr.data import chroma, nnls
from acr.data.auxaudit.midi import parse
from acr.data.auxaudit.signal import HOP, clip_mask, level_db, mono, onsets
from acr.data.clip_cache import (
    FRAME_SECONDS,
    frame_times,
    label_frames,
    mask_empty_input,
    pack,
    resolve_duplicates,
    section_sha256,
    validate,
)
from acr.experiments.auxaudit.common import load as load_audit
from acr.experiments.auxaudit.jazznet_v11 import JazznetV11
from acr.experiments.auxaudit.note_range import segment_notes
from acr.experiments.auxaudit.pitch_check import THREAD_VARIABLES
from acr.experiments.auxaudit.v2_audit import pool_map
from acr.experiments.f_aux.protocol import PLAN, SOURCES, check_tools, load_plan, pinned
from acr.vocabulary import QUALITIES, encode

WORKERS = 6
CHUNK = 40
# One Sonic Annotator process per clip, exactly as chroma.extract runs it.
SCRIPT = """#!/bin/bash
set -e
export VAMP_PATH="$1"
for wave in "$4"/*.wav; do
  values=$("$2" -t "$3" "$wave" -w csv --csv-stdout 2> /dev/null)
  printf '%s\n' "$values" > "${wave%.wav}.csv"
done
"""


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# Selection -----------------------------------------------------------------------------------


def jazznet_clips(plan):
    """Clip -> kind, audio path and every labelled chord with its exclusion reason (or '')."""
    spec, cap = plan["auxiliary"]["jazznet"], plan["auxiliary"]["midi_cap"]
    dataset = JazznetV11(load_audit(pinned(spec["audit_config"]))["v11"])
    clips = {}
    admitted = [(r, "") for r in rows(pinned(spec["segments"]))]
    excluded = [(r, "range") for r in rows(pinned(spec["range_excluded"]))]
    names = sorted({row["file"] for row, _ in admitted + excluded})
    with ThreadPoolExecutor(WORKERS) as pool:  # opening thousands of small files is slow
        audio = dict(zip(names, pool.map(lambda n: sha256_file(dataset.audio[n]), names)))
        midi = dict(zip(names, pool.map(lambda n: dataset.midi[n].read_bytes(), names)))
    notes = {n: parse(raw) for n, raw in midi.items()}
    for row, reason in admitted + excluded:
        name = row["file"]
        label, start, end = encode(row["label"]), float(row["start_s"]), float(row["end_s"])
        if label <= 0:
            raise ValueError("Audit segment without a chord label: " + row["key"])
        if name not in clips:
            progression = dataset.meta[name]["type"] == "progression"
            clips[name] = dict(
                clip=name,
                source="jazznet",
                kind="progression" if progression else "chord",
                path=dataset.audio[name].as_posix(),
                sha256=audio[name],
                segments=[],
            )
        pin = row.get("audio_sha256_16")
        if pin and not clips[name]["sha256"].startswith(pin):
            raise ValueError("jazznet audio differs from its audit receipt: " + name)
        high = segment_notes(notes[name], start, end)["high"]
        clips[name]["segments"].append(
            dict(
                start=start,
                end=end,
                label=label,
                high=high,
                reason=reason or ("midi cap" if high > cap else ""),
            )
        )
    for clip in clips.values():
        clip["segments"].sort(key=lambda s: s["start"])
    groups = read_json(pinned(spec["conflicts"]))["within_duplicates"]
    if (len(groups), sum(map(len, groups))) != (spec["conflict_groups"], spec["conflict_clips"]):
        raise ValueError("Pinned same-audio groups differ from the protocol counts")
    return clips, groups


def guitar_clips(plan):
    spec, clips = plan["auxiliary"]["guitar"], {}
    for row in rows(pinned(spec["clips"])):
        if row["rule"]:
            continue
        if sha256_file(row["file"]) != row["sha256"]:
            raise ValueError("Guitar audio differs from its audit receipt: " + row["clip"])
        clips[row["clip"]] = dict(
            clip=row["clip"],
            source="guitar",
            kind="chord",
            path=row["file"],
            sha256=row["sha256"],
            segments=[
                dict(start=0.0, end=float("inf"), label=encode(row["label"]), high=0, reason="")
            ],
            receipt_seconds=float(row["kept_seconds"]),
        )
    if len(clips) != spec["usable_clips"]:
        raise ValueError("Unexpected number of usable guitar clips")
    return clips


# Masks and labels ----------------------------------------------------------------------------


def audit_mask(samples, rate, kind, silence_db):
    """Audit keep mask: -40 dB for all clips, plus the first detected onset for one-chord clips."""
    if kind == "progression":  # v1.1 A5': chord spans start at the MIDI onsets
        return level_db(samples) >= silence_db
    detected = onsets(samples, rate)
    return clip_mask(samples, rate, silence_db, float(detected[0]) if len(detected) else 0.0)[0]


def kept_seconds(keep, samples, rate, start, end):
    """Audit seconds of one chord: kept hops that start inside [start, end)."""
    begins = np.arange(len(keep)) * HOP / rate
    lengths = np.clip(np.minimum(begins + HOP / rate, len(samples) / rate) - begins, 0, None)
    inside = (begins >= start - 1e-9) & (begins < end - 1e-9)
    return float(lengths[keep & inside].sum())


def label_clip(task):
    """Decode one clip; frame labels at the stride-2 chroma grid and audit seconds per chord."""
    clip, silence_db = task
    samples, rate = mono(Path(clip["path"]).read_bytes())
    keep = audit_mask(samples, rate, clip["kind"], silence_db)
    seconds = [kept_seconds(keep, samples, rate, s["start"], s["end"]) for s in clip["segments"]]
    native = int(np.ceil(np.ceil(len(samples) * nnls.RATE / rate) / nnls.STEP))
    times = frame_times((native + 1) // 2)
    usable = [(s["start"], s["end"], s["label"]) for s in clip["segments"] if not s["reason"]]
    return clip["clip"], label_frames(times, usable, keep, rate), seconds


# Extraction ----------------------------------------------------------------------------------


def verify_tools(tools):
    for key, path in (
        ("host_sha256", chroma.local_path(tools["host"])),
        (
            "host_binary_sha256",
            chroma.local_path(tools["host"]).parent / "usr/bin/sonic-annotator",
        ),
        ("plugin_sha256", chroma.local_path(tools["plugin"]) / "nnls-chroma.so"),
        ("transform_sha256", chroma.local_path(tools["transform"])),
    ):
        if sha256_file(path) != tools[key]:
            raise ValueError("NNLS runtime changed: " + key)


@contextmanager
def single_threaded():
    """One BLAS/numba thread in every worker spawned inside."""
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def extract_chunk(task):
    """[(name, stride-2 chroma)] of a few audio files."""
    clips, tools = task
    return extract_waves(((name, *mono(Path(path).read_bytes())) for name, path in clips), tools)


def extract_waves(waves, tools, stride=2):
    """[(name, chroma of every `stride`-th frame)] of (name, mono samples, rate).

    The steps of chroma.extract. One Sonic Annotator process per recording, all in one launch.
    """
    verify_tools(tools)
    result = []
    with tempfile.TemporaryDirectory(prefix="f-aux-") as temporary:
        folder, names, durations = Path(temporary), [], []
        for index, (name, samples, rate) in enumerate(waves):
            names.append(name)
            samples = librosa.resample(
                samples, orig_sr=rate, target_sr=nnls.RATE, res_type="soxr_hq"
            )
            durations.append(len(samples) / nnls.RATE)
            padded = np.pad(samples, (0, nnls.BLOCK))
            sf.write(folder / f"{index:04d}.wav", padded, nnls.RATE, subtype="FLOAT")
        if not names:
            return []
        script = folder / "extract.sh"
        script.write_text(SCRIPT, encoding="utf-8", newline="\n")
        subprocess.run(
            [
                *(["wsl", "-d", "Ubuntu", "--exec"] if os.name == "nt" else []),
                "bash",
                chroma.linux_path(script),
                tools["plugin"],
                tools["host"],
                tools["transform"],
                chroma.linux_path(folder),
            ],
            check=True,
            capture_output=True,
        )
        for index, name in enumerate(names):
            text = (folder / f"{index:04d}.csv").read_text(encoding="utf-8")
            times, x = nnls.parse_csv(text)
            result.append((name, x[times < durations[index]][::stride]))
    return result


def extract_all(clips, tools, workers=WORKERS):
    """Clip name -> stride-2 chroma for [(name, path)]."""
    tasks = [(clips[i : i + CHUNK], tools) for i in range(0, len(clips), CHUNK)]
    result, started = {}, time.monotonic()
    with single_threaded(), ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(extract_chunk, tasks):
            result.update(part)
            elapsed = time.monotonic() - started
            print(f"extract: {len(result)}/{len(clips)} clips, {elapsed:.0f} s", flush=True)
    return result


# Build ---------------------------------------------------------------------------------------


def seconds_table(clips, seconds, conflict, copies):
    """Jazznet audit hours after each rule, in the order the rules are applied."""
    table = defaultdict(float)
    dropped = set(conflict) | set(copies)
    for name, clip in clips.items():
        for segment, value in zip(clip["segments"], seconds[name]):
            table["after onset and -40 dB, " + clip["kind"]] += value
            if segment["reason"] == "range":
                continue
            table["after range_excluded"] += value
            if segment["reason"] == "midi cap":
                continue
            table["after MIDI cap"] += value
            if name not in dropped:
                table["after same-audio rules"] += value
    return {k: v / 3600 for k, v in table.items()}


def build(plan_path=PLAN, output=None, limit=None):
    plan = load_plan(plan_path)
    spec = plan["auxiliary"]
    output = Path(output or spec["cache_root"])
    if output.exists():
        raise FileExistsError("Preserve the existing auxiliary cache; choose a fresh output")
    tools = read_json(Path(plan["tools"]["root"]) / "tools.json")
    check_tools(plan, tools)
    verify_tools(tools)
    started = time.monotonic()
    jazznet, conflicts = jazznet_clips(plan)
    sources = dict(jazznet=jazznet, guitar=guitar_clips(plan))
    if limit:  # a few real clips, for a quick run of the whole path
        sources = {k: dict(sorted(v.items())[:: len(v) // limit]) for k, v in sources.items()}
        conflicts = []
    arrays, windows, table, summary = {}, {}, [], {}
    for source, clips in sources.items():
        audio = {n: c["sha256"] for n, c in clips.items()}
        labels = {
            n: [(s["start"], s["end"], s["label"]) for s in c["segments"]] for n, c in clips.items()
        }
        kept, conflict, copies = resolve_duplicates(
            audio, labels, conflicts if source == "jazznet" else ()
        )
        measured = pool_map(
            label_clip,
            [(c, spec["silence_db"]) for c in clips.values()],
            WORKERS,
            "label " + source,
        )
        y = {name: value for name, value, _ in measured}
        seconds = {name: value for name, _, value in measured}
        if source == "guitar" and any(
            abs(seconds[n][0] - c["receipt_seconds"]) > 1e-6 for n, c in clips.items()
        ):
            raise ValueError("Guitar mask differs from the audit receipt")
        used = [n for n in kept if (y[n] > 0).any()]
        x = extract_all([(n, clips[n]["path"]) for n in used], tools)
        for name in used:
            if len(x[name]) != len(y[name]) or not np.isfinite(x[name]).all():
                raise ValueError("Chroma and label frames differ: " + name)
        short = [i for i, n in enumerate(used) if clips[n]["kind"] != "progression"]
        whole = [[i] for i, n in enumerate(used) if clips[n]["kind"] == "progression"]
        joined = pack([len(y[used[i]]) for i in short], spec["packing_seed"], spec["window_frames"])
        windows[source] = whole + [[short[i] for i in w] for w in joined]
        if any(len(y[n]) > spec["window_frames"] for n in used):
            raise ValueError("A clip is longer than one window")
        offsets = np.cumsum([0] + [len(y[n]) for n in used])
        chroma_values = np.concatenate([x[n] for n in used])
        before = np.concatenate([y[n] for n in used])
        # v1.0.1: after packing, so clips, order, offsets and windows cannot change.
        after, masked = mask_empty_input(chroma_values, before)
        if not limit and masked != spec["empty_input"]["masked_frames"][source]:
            raise ValueError(f"{source}: {masked} empty labelled frames differ from the note")
        arrays[source] = dict(x=chroma_values, y=after, offsets=offsets)
        y = {n: after[a:b] for n, a, b in zip(used, offsets, offsets[1:])}
        if any(not any((y[used[i]] > 0).any() for i in w) for w in windows[source]):
            raise ValueError(source + ": a window lost all its labels")
        frames = Counter(arrays[source]["y"].tolist())
        quality = Counter()
        for label, count in frames.items():
            if label > 0:
                quality[QUALITIES[(label - 1) % 14]] += count
        labelled = sum(quality.values())
        summary[source] = dict(
            clips_with_audit_labels=len(clips),
            dropped_same_audio_different_labels=len(conflict),
            dropped_copies=len(copies),
            clips_without_labelled_frames=len(kept) - len(used),
            clips_used=len(used),
            clips_by_kind=dict(Counter(clips[n]["kind"] for n in used)),
            windows=len(windows[source]),
            windows_progression=len(whole),
            windows_joined=len(joined),
            clips_per_joined_window=dict(Counter(str(len(w)) for w in joined)),
            clip_frames=int(offsets[-1]),
            labelled_frames_before_empty_input_mask=int((before > 0).sum()),
            empty_input_frames_masked=masked,
            clips_left_without_label=sum(not (y[n] > 0).any() for n in used),
            labelled_frames=labelled,
            labelled_hours=labelled * FRAME_SECONDS / 3600,
            labelled_share_of_clip_frames=labelled / int(offsets[-1]),
            labelled_share_of_window_frames=labelled
            / (spec["window_frames"] * len(windows[source])),
            seconds_by_quality={q: quality[q] * FRAME_SECONDS for q in QUALITIES if quality[q]},
            audit_seconds_basis=(
                seconds_table(clips, seconds, conflict, copies)
                if source == "jazznet"
                else dict(kept=sum(seconds[n][0] for n in clips) / 3600)
            ),
        )
        table += [
            dict(
                source=source,
                clip=n,
                kind=clips[n]["kind"],
                frames=len(y[n]),
                labelled_frames=int((y[n] > 0).sum()),
                sha256=clips[n]["sha256"],
            )
            for n in used
        ]
    output.mkdir(parents=True)
    for source, values in arrays.items():
        np.savez_compressed(output / f"{source}.npz", **values)
    (output / "windows.json").write_text(json.dumps(windows) + "\n", encoding="utf-8", newline="\n")
    write_rows(output / "clips.csv", table)
    write_json(output / "summary.json", summary)
    meta = dict(
        status="complete",
        protocol=plan["protocol"],
        protocol_notes=plan["locked"]["protocol_notes"],
        empty_input=dict(
            rule=spec["empty_input"]["rule"],
            masked_frames={s: v["empty_input_frames_masked"] for s, v in summary.items()},
        ),
        limited_to=limit,
        auxiliary_sha256=section_sha256(spec),
        builder_sha256_lf={
            p: lf_sha256(p)
            for p in (
                "src/acr/data/clip_cache.py",
                "src/acr/experiments/f_aux/cache.py",
                "src/acr/data/chroma.py",
                "src/acr/data/nnls.py",
            )
        },
        tools={k: v for k, v in tools.items() if k not in ("host", "plugin", "transform")},
        numpy=np.__version__,
        librosa=librosa.__version__,
        elapsed_seconds=time.monotonic() - started,
        artifact_sha256={p.name: sha256_file(p) for p in sorted(output.iterdir())},
    )
    write_json(output / "metadata.json", meta)
    return validate(output), summary


# Kaggle Input and parity ---------------------------------------------------------------------


def probe_audio(plan):
    """The 10 + 10 audit probes from their existing pinned ZIPs: member -> bytes."""
    result = {}
    for item in plan["parity"]["archives"]:
        if sha256_file(item["path"]) != item["sha256"]:
            raise ValueError("Audit probe archive differs from its pin: " + item["path"])
        with zipfile.ZipFile(item["path"]) as archive:
            root = Path(item["path"]).stem
            manifest = json.loads(archive.read(root + "/manifest.json"))
            members = [f for f in manifest["files"] if f["member"].startswith(item["folder"] + "/")]
            for entry in members:
                raw = archive.read(root + "/" + entry["member"])
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError("Audit probe differs from its manifest: " + entry["member"])
                result[f"probes/{item['source']}/{Path(entry['member']).name}"] = raw
            if len(members) != plan["parity"]["probes"][item["source"]]:
                raise ValueError("Unexpected number of audit probes")
    return result


def probe_chroma(raw, tools):
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return chroma.extract(samples.mean(axis=1), rate, tools)[1]


def package(plan_path=PLAN, cache=None, output=None):
    plan = load_plan(plan_path)
    cache = Path(cache or plan["auxiliary"]["cache_root"])
    name = plan["inputs"]["name"]
    output = Path(output or f"runs/exports/{name}.zip")
    if output.exists():
        raise FileExistsError("Refusing to overwrite " + str(output))
    meta = validate(cache)
    if meta["limited_to"] or meta["auxiliary_sha256"] != section_sha256(plan["auxiliary"]):
        raise ValueError("Package only the full cache of this config")
    tools = read_json(Path(plan["tools"]["root"]) / "tools.json")
    check_tools(plan, tools)
    members = probe_audio(plan)
    reference = io.BytesIO()
    np.savez_compressed(
        reference, **{m.replace("/", "|"): probe_chroma(raw, tools) for m, raw in members.items()}
    )
    members["probes/reference.npz"] = reference.getvalue()
    for path in sorted(cache.iterdir()):
        members["cache/" + path.name] = path.read_bytes()
    head = dict(
        name=name,
        protocol=plan["protocol"],
        rights="PRIVATE: contains isolated-guitar-chords audio and features. Internal research "
        "only; do not publish or redistribute.",
        reference_tools=meta["tools"],
    )
    return dict(
        seal(head, members, output, (2026, 12, 24)),
        cache_metadata_sha256=sha256_file(cache / "metadata.json"),
    )


def seal(head, members, output, date):
    """Write `members` ({path: bytes}) and their manifest as one reproducible Kaggle Input ZIP."""
    name = head["name"]
    manifest = dict(
        head,
        files=[
            dict(member=m, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
            for m, raw in sorted(members.items())
        ],
    )
    members["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
        for member, raw in sorted(members.items()):
            info = zipfile.ZipInfo(f"{name}/{member}", date_time=(*date, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw)
    temporary.replace(output)
    return dict(
        path=str(output),
        bytes=output.stat().st_size,
        sha256=sha256_file(output),
        manifest_sha256=hashlib.sha256(members["manifest.json"]).hexdigest(),
    )


def compare_probes(reference, measured, maximum):
    """Largest absolute difference per probe; differing shapes always fail."""
    result = []
    for name in sorted(reference):
        a, b = reference[name], measured[name]
        same = a.shape == b.shape
        difference = float(np.abs(a.astype(np.float64) - b).max()) if same else None
        passed = same and bool(np.isfinite(b).all()) and difference <= maximum
        result.append(dict(probe=name, difference=difference, passed=passed))
    return dict(
        status="pass" if result and all(r["passed"] for r in result) else "fail",
        maximum_allowed=maximum,
        maximum=max((r["difference"] for r in result if r["passed"]), default=None),
        probes=result,
    )


def parity(input_root, output, plan_path=PLAN):
    """Extract the 20 probes here at rollon 1 and compare with the packaged WSL chroma."""
    plan, input_root = load_plan(plan_path), Path(input_root)
    tools = read_json(Path(plan["tools"]["root"]) / "tools.json")
    check_tools(plan, tools)
    with np.load(input_root / "probes/reference.npz", allow_pickle=False) as data:
        reference = {k.replace("|", "/"): data[k] for k in data.files}
    if len(reference) != sum(plan["parity"]["probes"].values()):
        raise ValueError("Unexpected number of parity probes")
    measured = {m: probe_chroma((input_root / m).read_bytes(), tools) for m in reference}
    result = compare_probes(reference, measured, plan["parity"]["maximum_absolute_difference"])
    write_json(Path(output), result)
    if result["status"] != "pass":
        raise ValueError("Parity failed; stop and send " + str(output))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--stage", choices=("build", "package", "parity"), required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "build":
        print(json.dumps(build(args.plan, args.output, args.limit)[1], indent=1))
    elif args.stage == "package":
        print(json.dumps(package(args.plan, args.input, args.output), indent=1))
    else:
        if args.input is None or args.output is None:
            parser.error("--input and --output are required for parity")
        result = parity(args.input, args.output, args.plan)
        print("parity", result["status"], "maximum difference", result["maximum"])


if __name__ == "__main__":
    main()
