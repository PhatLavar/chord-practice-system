"""Whole-recording rollon-1 caches shared by frame/event corpus controls."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

import librosa
import numpy as np
import soundfile as sf

from acr.data import nnls
from acr.data.billboard.admission import roles as billboard_roles, rollon_transform
from acr.data.billboard.audit import read_events
from acr.data.event_tokens import encode_events
from acr.data.guitarset.cqt import frame_labels, normalization, digest
from acr.data.guitarset.event_crops import canonical_intervals, crop_events, inspect_crop
from acr.data.multicorpus import read, recording_roles, selected_ids
from acr.data.swd import canonical_events
from acr.data.swd_cache import write_json, reference_prefix

CORPORA = ("guitarset", "swd", "billboard")


def linux_path(path):
    value = Path(path).resolve().as_posix()
    return "/mnt/" + value[0].lower() + value[2:] if os.name == "nt" else value


def local_path(value):
    return (
        Path(value[5].upper() + ":" + value[6:])
        if os.name == "nt" and value.startswith("/mnt/")
        else Path(value)
    )


def tools(base_root, destination):
    """Reuse pinned binaries, derive a separate transform, preserve historical caches."""
    base = read(Path(base_root) / "tools.json")
    if base["plugin_commit"] != nnls.PLUGIN_COMMIT:
        raise ValueError("Unexpected NNLS source revision")
    for path, key in (
        (local_path(base["host"]), "host_sha256"),
        (local_path(base["host"]).parent / "usr/bin/sonic-annotator", "host_binary_sha256"),
        (local_path(base["plugin"]) / "nnls-chroma.so", "plugin_sha256"),
        (local_path(base["transform"]), "transform_sha256"),
    ):
        if digest(path) != base[key]:
            raise ValueError("Reviewed NNLS binary or transform changed")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    transform = destination / "bothchroma-rollon1.ttl"
    content = rollon_transform(local_path(base["transform"]).read_text(encoding="utf-8"))
    if transform.exists() and transform.read_text(encoding="utf-8") != content:
        raise ValueError("Derived NNLS transform changed")
    transform.write_text(content, encoding="utf-8")
    result = dict(
        base,
        transform=linux_path(transform),
        transform_sha256=digest(transform),
        spectral_rollon_percent=1,
        defaults="NNLS defaults except rollon 1%; whole recording",
    )
    write_json(destination / "tools.json", result)
    return result


def extract(samples, rate, spec):
    if os.name != "nt":
        return nnls.extract(samples, rate, spec)
    samples = librosa.resample(samples, orig_sr=rate, target_sr=nnls.RATE, res_type="soxr_hq")
    duration = len(samples) / nnls.RATE
    for key, path in (
        ("host_sha256", local_path(spec["host"])),
        ("host_binary_sha256", local_path(spec["host"]).parent / "usr/bin/sonic-annotator"),
        ("plugin_sha256", local_path(spec["plugin"]) / "nnls-chroma.so"),
        ("transform_sha256", local_path(spec["transform"])),
    ):
        if digest(path) != spec[key]:
            raise ValueError("NNLS runtime changed")
    with tempfile.TemporaryDirectory() as temporary:
        wave = Path(temporary) / "input.wav"
        sf.write(wave, np.pad(samples, (0, nnls.BLOCK)), nnls.RATE, subtype="FLOAT")
        result = subprocess.run(
            [
                "wsl",
                "-d",
                "Ubuntu",
                "--",
                "env",
                "VAMP_PATH=" + spec["plugin"],
                spec["host"],
                "-t",
                spec["transform"],
                linux_path(wave),
                "-w",
                "csv",
                "--csv-stdout",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    times, x = nnls.parse_csv(result.stdout)
    return times[times < duration], x[times < duration]


def roster(corpus, smoke):
    if corpus != "billboard":
        all_roles = recording_roles(corpus)
    else:
        _, selected = billboard_roles("splits/billboard-v1.csv")
        all_roles = {
            rid: "train" if row["partition"] == "train_labeled" else "validation"
            for rid, row in selected.items()
        }
    return {rid: all_roles[rid] for rid in sorted(selected_ids(all_roles, smoke))}


def source_hashes(corpus):
    if corpus == "guitarset":
        return {
            "data/raw/guitarset/" + name: sha
            for name, sha in read("reports/p2/guitarset-inventory/summary.json")[
                "source_sha256"
            ].items()
        }
    if corpus == "billboard":
        return {
            "data/raw/" + name: sha
            for name, sha in read("reports/p0/summary.json")["source_sha256"].items()
        }
    # The existing SWD inventory pins the release ZIP, not merely individual waves.
    return {
        "data/raw/swd/"
        + nnls.ARCHIVE: read("reports/baselines/swd-inventory/summary.json")["archive_sha256"]
    }


def cache_path(plan, corpus, smoke):
    return Path(plan["cache_root"]) / ("smoke" if smoke else "full") / corpus


def commit_metadata(cache, meta):
    temporary = cache / "metadata.json.part"
    write_json(temporary, meta)
    temporary.replace(cache / "metadata.json")


def identity(plan, corpus, smoke, spec):
    files = [
        "src/acr/data/chroma.py",
        "src/acr/data/nnls.py",
        "src/acr/data/billboard/admission.py",
        "src/acr/data/guitarset/event_crops.py",
        "src/acr/data/guitarset/labels.py",
        "src/acr/data/event_tokens.py",
        "src/acr/data/swd.py",
    ]
    splits = [
        "splits/guitarset-player-v1.csv",
        "splits/swd-composition-v1.csv",
        "splits/billboard-v1.csv",
    ]
    pins = [plan["split_sha256_lf"][path] for path in splits]
    if pins[-1] != read(plan["admission_config"])["manifest_sha256_lf"]:
        raise ValueError("Billboard split differs from the reviewed B5 admission")
    for path, pin in zip(splits, pins, strict=True):
        if hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError("Frozen source partition changed: " + path)
    return dict(
        protocol="whole-record-nnls1-v1",
        corpus=corpus,
        smoke=smoke,
        roles=roster(corpus, smoke),
        tools={k: v for k, v in spec.items() if k not in ("host", "plugin", "transform")},
        sources=source_hashes(corpus),
        source_sha256_lf={
            p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files + splits
        },
    )


def records(corpus, roles):
    """Read annotation content only for the selected train/development roster."""
    if corpus == "billboard":
        with (
            tarfile.open("data/raw/full.tar.xz") as labels,
            tarfile.open("data/raw/billboard-2.0-chordino.tar.xz", "r|xz") as source,
        ):
            members = {Path(m.name).parent.name: m for m in labels if m.name.endswith("/full.lab")}
            for member in source:
                rid = Path(member.name).parent.name
                if not member.name.endswith("/bothchroma.csv") or rid not in roles:
                    continue
                events = read_events(labels.extractfile(members[rid]).read().decode().splitlines())
                times, x = nnls.parse_csv(source.extractfile(member).read().decode())
                reference = dict(
                    duration=events[-1][1],
                    events=[dict(time=a, duration=b - a, value=s) for a, b, s in events],
                )
                keep = times < reference["duration"]
                yield rid, reference, (times[keep], x[keep]), None
        return
    archive = (
        Path("data/raw")
        / corpus
        / ("audio_mono-mic.zip" if corpus == "guitarset" else nnls.ARCHIVE)
    )
    with zipfile.ZipFile(archive) as source:
        waves = nnls.audio_members(corpus, source)
        labels = (
            zipfile.ZipFile("data/raw/guitarset/annotation.zip") if corpus == "guitarset" else None
        )
        try:
            labs = (
                {
                    Path(name).stem: name
                    for name in labels.namelist()
                    if name.endswith(".jams") and not name.startswith("__MACOSX")
                }
                if labels
                else {}
            )
            for rid in roles:
                payload = source.read(waves[rid])
                samples, rate = sf.read(io.BytesIO(payload), dtype="float32")
                duration = len(samples) / rate
                if samples.ndim != 1:
                    raise ValueError("Expected admitted mono audio")
                if corpus == "guitarset":
                    document = json.loads(labels.read(labs[rid]))
                    layers = [
                        a
                        for a in document["annotations"]
                        if a["namespace"] == "chord"
                        and "Chord sheet-informed" in a["annotation_metadata"]["annotation_rules"]
                    ]
                    if len(layers) != 1:
                        raise ValueError("Ambiguous performed chord layer")
                    events = layers[0]["data"]
                else:
                    rows = list(
                        csv.DictReader(
                            io.StringIO(
                                source.read(f"02_Annotations/ann_audio_chord/{rid}.csv").decode(
                                    "utf-8-sig"
                                )
                            ),
                            delimiter=";",
                        )
                    )
                    events, _ = canonical_events(rows, duration)
                    if (
                        hashlib.sha256(payload).hexdigest()
                        != read("reports/baselines/swd-admission/admission.json")["records"][rid][
                            "audio_sha256"
                        ]
                    ):
                        raise ValueError("SWD waveform differs from admission")
                yield rid, dict(duration=duration, events=events), (samples, rate), hashlib.sha256(
                    payload
                ).hexdigest()
        finally:
            if labels:
                labels.close()


def geometry(times, reference):
    """Keep complete crop domains; token eligibility and observed duration are separate."""
    duration = reference["duration"]
    intervals, _ = canonical_intervals(reference["events"], duration)
    rows = []
    for crop in range(math.ceil(duration / 25.6)):
        start = crop * 256 / 10
        crop_duration = min(25.6, duration - start)
        end = min(start + crop_duration, duration)
        events = crop_events(intervals, start, end)
        # Absolute endpoint subtraction can spuriously produce 25.60000000000002.
        local = [
            dict(
                start=a, end=events[i + 1][0] if i + 1 < len(events) else crop_duration, label=label
            )
            for i, (a, label) in enumerate(events)
        ]
        inspected = inspect_crop(local, 0.0, crop_duration)
        observed = min(
            crop_duration, max(0.0, min(duration, float(times[-1]) + nnls.STEP / nnls.RATE) - start)
        )
        target = start + np.arange(257) / 10
        valid = (target <= end + 1e-9) & (target < duration)
        covered = not np.any(target[valid] > times[-1] + nnls.STEP / nnls.RATE + 1e-8)
        tokens = (
            encode_events(events, crop_duration, vocabulary_size=289)
            if inspected["accepted_289"] and covered
            else None
        )
        rows.append(
            dict(
                crop=crop,
                start=float(start),
                duration=crop_duration,
                observed_duration=observed,
                tokens=tokens,
                target_eligible=inspected["accepted_289"],
                feature_coverage=covered,
            )
        )
    return rows


def validate(cache, expected):
    meta = read(cache / "metadata.json")
    if meta["identity"] != expected or meta["status"] != "complete":
        raise ValueError("Chroma cache identity/status differs")
    if {p.name for p in cache.iterdir()} != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("Chroma cache inventory differs")
    for name, sha in meta["artifact_sha256"].items():
        if digest(cache / name) != sha:
            raise ValueError("Chroma cache artifact changed: " + name)
    return meta


def prepare(plan, corpus, smoke=False):
    spec = read(Path(plan["tools_root"]) / "tools.json")
    expected = identity(plan, corpus, smoke, spec)
    for name, sha in expected["sources"].items():
        if digest(Path(name)) != sha:
            raise ValueError("Raw corpus checksum mismatch: " + name)
    cache = cache_path(plan, corpus, smoke)
    if (cache / "metadata.json").exists():
        meta = read(cache / "metadata.json")
        if meta["identity"] != expected:
            raise ValueError("Partial/complete cache belongs to a different recipe")
        if meta["status"] not in ("preparing", "complete"):
            raise ValueError("Unknown cache status")
        if meta["status"] == "complete":
            return validate(cache, expected)
    else:
        if cache.exists():
            raise FileExistsError("Cache directory has no identity; preserve it")
        cache.mkdir(parents=True)
        meta = dict(status="preparing", identity=expected, artifact_sha256={})
        commit_metadata(cache, meta)
    allowed = {rid + suffix for rid in expected["roles"] for suffix in (".npz", ".npz.part")} | {
        "metadata.json",
        "metadata.json.part",
        "references.json",
        "index.json",
        "audio.json",
    }
    if {p.name for p in cache.iterdir()} - allowed:
        raise ValueError("Unexpected files in partial cache")
    for name, sha in meta["artifact_sha256"].items():
        if digest(cache / name) != sha:
            raise ValueError("Sealed partial feature changed")
    references, index, audio_hashes = {}, [], {}
    for number, (rid, reference, source, audio_sha) in enumerate(
        records(corpus, expected["roles"]), 1
    ):
        name = rid + ".npz"
        if name in meta["artifact_sha256"]:
            with np.load(cache / name, allow_pickle=False) as arrays:
                times = arrays["times"]
        else:
            times, x = source if corpus == "billboard" else extract(*source, spec)
            y = frame_labels(times, reference["events"])
            with (cache / (name + ".part")).open("wb") as stream:
                np.savez_compressed(stream, times=times, x=x, y=y)
            (cache / (name + ".part")).replace(cache / name)
            meta["artifact_sha256"][name] = digest(cache / name)
            commit_metadata(cache, meta)
        references[rid] = reference
        if audio_sha:
            audio_hashes[rid] = audio_sha
        for row in geometry(times, reference):
            index.append(
                dict(recording=rid, partition=expected["roles"][rid], feature=len(index), **row)
            )
        print(
            "Prepared whole-record chroma", corpus, number, "/", len(expected["roles"]), flush=True
        )
    if set(references) != set(expected["roles"]):
        raise ValueError("Incomplete chroma record roster")
    for name, value in (
        ("references.json", references),
        ("index.json", index),
        ("audio.json", audio_hashes),
    ):
        write_json(cache / name, value)
        meta["artifact_sha256"][name] = digest(cache / name)
    meta.update(status="complete", numpy=np.__version__, librosa=librosa.__version__)
    commit_metadata(cache, meta)
    return validate(cache, expected)


class EventFeatures:
    def __init__(self, arrays, rows, references):
        self.arrays, self.rows, self.references = arrays, rows, references

    def __getitem__(self, key):
        corpus, number = key
        row = self.rows[corpus][number]
        times, x = self.arrays[corpus][row["recording"]]
        target = row["start"] + np.arange(257) / 10
        end = row["start"] + row["duration"]
        valid = (
            (target <= end + 1e-9)
            & (target < self.references[corpus][row["recording"]]["duration"])
            & (target <= times[-1] + nnls.STEP / nnls.RATE + 1e-8)
        )
        result = np.zeros((257, 24), dtype=np.float32)
        result[valid] = nnls.align(times, x, target[valid])[0]
        return result


def inputs(plan, family, arm, smoke):
    train, validation, references, metadata, native, rows = {}, {}, {}, {}, {}, {}
    songs, fitted, seen = {}, {}, {}
    spec = read(Path(plan["tools_root"]) / "tools.json")
    for corpus in CORPORA:
        cache = cache_path(plan, corpus, smoke)
        metadata[corpus] = validate(cache, identity(plan, corpus, smoke, spec))
        roles = metadata[corpus]["identity"]["roles"]
        references[corpus] = read(cache / "references.json")
        native[corpus], songs[corpus] = {}, {}
        for rid in roles:
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as data:
                x, times, y = data["x"], data["times"], data["y"]
            fingerprint = hashlib.sha256(times.tobytes() + x.tobytes()).hexdigest()
            if fingerprint in seen and seen[fingerprint] != (corpus, roles[rid]):
                raise ValueError("Identical feature sequences across corpus/partition")
            seen[fingerprint] = (corpus, roles[rid])
            native[corpus][rid] = times, x
            coverage = min(
                references[corpus][rid]["duration"], float(times[::2][-1]) + 2048 / 22050
            )
            songs[corpus][rid] = dict(
                x=x[::2].copy(), times=times[::2], y=y[::2], coverage_end=coverage
            )
            if roles[rid] == "train" and corpus != "billboard":
                fitted[corpus + "/" + rid] = songs[corpus][rid]
        rows[corpus] = read(cache / "index.json")
        references[corpus] = {
            rid: r for rid, r in references[corpus].items() if roles[rid] == "validation"
        }
    hashes = [read(cache_path(plan, c, smoke) / "audio.json") for c in ("guitarset", "swd")]
    if set(hashes[0].values()) & set(hashes[1].values()):
        raise ValueError("Exact waveform overlap between GuitarSet and SWD")
    stats = normalization(fitted, {rid: "train" for rid in fitted}) if family == "btc" else None
    all_references = {c: read(cache_path(plan, c, smoke) / "references.json") for c in CORPORA}
    features = EventFeatures(native, rows, all_references)
    for corpus in CORPORA:
        roles = metadata[corpus]["identity"]["roles"]
        if family == "btc":
            for song in songs[corpus].values():
                song["x"] = ((song["x"] - stats["mean"]) / stats["std"]).astype(np.float32)
            train[corpus] = {rid: s for rid, s in songs[corpus].items() if roles[rid] == "train"}
            validation[corpus] = {
                rid: s for rid, s in songs[corpus].items() if roles[rid] == "validation"
            }
        else:
            indexed = [dict(row, feature=(corpus, i)) for i, row in enumerate(rows[corpus])]
            train[corpus] = [
                row for row in indexed if row["partition"] == "train" and row["tokens"] is not None
            ]
            validation[corpus] = [row for row in indexed if row["partition"] == "validation"]
        if smoke:
            limit = 108 * 2048 / 22050 if family == "btc" else 25.6
            references[corpus] = {
                rid: reference_prefix(ref, min(ref["duration"], limit))
                for rid, ref in references[corpus].items()
            }
            if family == "btc":
                for rid, song in validation[corpus].items():
                    for key in ("x", "times", "y"):
                        song[key] = song[key][:108]
                    song["coverage_end"] = min(
                        song["coverage_end"], references[corpus][rid]["duration"]
                    )
            else:
                validation[corpus] = [row for row in validation[corpus] if row["crop"] == 0]
        if not train[corpus] or not validation[corpus]:
            raise ValueError("Missing train/development examples")
    return dict(
        train=train,
        validation=validation,
        references=references,
        metadata=metadata,
        normalization=stats,
        features=features,
        save_frame_logits=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("configs/baselines/billboard-mixture.json")
    )
    parser.add_argument("--corpus", choices=CORPORA, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(read(args.plan), args.corpus, args.smoke)
