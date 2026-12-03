"""SWD adapters for the existing BTC and native TE-DS training contracts."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import librosa
import numpy as np
import soundfile as sf
import torch

from acr.data.event_tokens import encode_events
from acr.data.guitarset.cqt import digest, extract, frame_labels, normalization
from acr.data.guitarset.event_crops import crop_events, inspect_crop
from acr.data.swd import ARCHIVE, FOLDS, download, local_intervals
from acr.models.ted import load_author, verify_source

ADMISSION = Path("reports/baselines/swd-admission")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def selected_roles(smoke):
    admission = json.loads((ADMISSION / "admission.json").read_text())
    roles = {rid: r["partition"] for rid, r in admission["records"].items()}
    if smoke:
        roles = {
            rid: part
            for part in ("train", "validation")
            for rid in sorted(k for k, v in roles.items() if v == part)[:2]
        }
    return roles


def settings(cfg, family):
    data = json.loads(Path(cfg["data_config"]).read_text()) if family == "btc" else cfg["data"]
    if data.get("corpus") != "swd" or data["fold"] != 0 or data["folds_path"] != FOLDS.as_posix():
        raise ValueError("Expected frozen SWD composition fold 0")
    if family == "btc":
        expected = dict(
            sample_rate=22050,
            hop_length=2048,
            n_bins=144,
            bins_per_octave=24,
            fmin=32.70319566257483,
        )
        if any(data[k] != v for k, v in expected.items()):
            raise ValueError("Unsupported SWD BTC front end")
    elif family == "ted":
        if (
            cfg["audio"]
            != dict(
                sample_rate=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
            )
            or cfg["vocabulary_size"] != 289
            or data["crop_samples"] != 1128960
            or data["right_pad_audio_tails"] is not True
            or data["augmentation"] != "none"
            or data["scalar_normalization"] is not False
            or data["validation_ce"]
            != "encodable crops only; all audio for free-running evaluation"
        ):
            raise ValueError("Unsupported SWD native event policy")
    else:
        raise ValueError("Expected btc or ted")
    return data


def cache_identity(cfg, family, smoke):
    data = settings(cfg, family)
    files = [
        "src/acr/data/swd.py",
        "src/acr/data/swd_cache.py",
        "src/acr/data/guitarset/cqt.py",
        "src/acr/data/guitarset/labels.py",
        "src/acr/data/guitarset/event_crops.py",
        "src/acr/data/event_tokens.py",
        "src/acr/models/ted.py",
        FOLDS.as_posix(),
        *[
            (ADMISSION / name).as_posix()
            for name in ("admission.json", "references.json", "crops.json")
        ],
    ]
    result = dict(
        family=family,
        data=data,
        smoke=smoke,
        smoke_policy="first 25.6 seconds of two recordings per partition" if smoke else None,
        source_sha256_lf={
            name: hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in files
        },
        librosa=librosa.__version__,
        soundfile=sf.__version__,
        numpy=np.__version__,
    )
    if family == "ted":
        result.update(
            audio=cfg["audio"],
            vocabulary_size=289,
            torch=torch.__version__,
            upstream_commit=verify_source(Path(cfg["upstream"]))["commit"],
        )
    return result


def load_cache(cache, cfg, smoke=False, family="ted"):
    meta = json.loads((cache / "metadata.json").read_text())
    if meta["status"] != "complete" or meta["identity"] != cache_identity(cfg, family, smoke):
        raise ValueError("SWD cache source/config/mode mismatch")
    if meta["recordings"] != selected_roles(smoke):
        raise ValueError("SWD cache partition IDs changed")
    if {p.name for p in cache.iterdir()} != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("SWD cache inventory mismatch")
    for name, checksum in meta["artifact_sha256"].items():
        if digest(cache / name) != checksum:
            raise ValueError("SWD cache artifact changed: " + name)
    references = json.loads((cache / "references.json").read_text())
    if family == "ted":
        index = json.loads((cache / "index.json").read_text())
        features = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
        if features.shape != (sum(r["feature"] is not None for r in index), 257, 144):
            raise ValueError("SWD native CQT geometry mismatch")
        if any(r["feature"] is None for r in index if r["partition"] == "validation"):
            raise ValueError("Missing free-running validation audio")
        return features, index, references, meta
    songs = {}
    for rid in meta["recordings"]:
        with np.load(cache / (rid + ".npz"), allow_pickle=False) as arrays:
            songs[rid] = {key: arrays[key] for key in ("x", "y", "times")}
    fitted = normalization(songs, meta["recordings"])
    if fitted != meta["normalization"]:
        raise ValueError("SWD train-only normalization provenance changed")
    for song in songs.values():
        song["x"] = ((song["x"] - fitted["mean"]) / fitted["std"]).astype(np.float32)
    return songs, references, meta


def reference_prefix(reference, duration):
    return dict(
        duration=duration,
        events=[
            dict(e, duration=min(e["time"] + e["duration"], duration) - e["time"])
            for e in reference["events"]
            if e["time"] < duration
        ],
    )


def prepare(raw, cache, cfg, family, smoke=False):
    if cache.exists():
        load_cache(cache, cfg, smoke, family)
        return
    identity = cache_identity(cfg, family, smoke)
    data_cfg = settings(cfg, family)
    download(raw)
    admission = json.loads((ADMISSION / "admission.json").read_text())
    raw_refs = json.loads((ADMISSION / "references.json").read_text())
    decisions = json.loads((ADMISSION / "crops.json").read_text())
    roles = selected_roles(smoke)
    references = {
        rid: (
            reference_prefix(raw_refs[rid], min(raw_refs[rid]["duration"], 25.6))
            if smoke
            else raw_refs[rid]
        )
        for rid in roles
    }
    rows = [r for r in decisions if r["recording"] in roles and (not smoke or r["crop"] == 0)]
    cache.mkdir(parents=True)
    index, songs = [], {}
    if family == "ted":
        torch.set_num_threads(4)
        author = load_author(Path(cfg["upstream"]), vocabulary_size=289)
        extractor = author.CqtLayer(
            **dict(sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True)
        )
        features = np.lib.format.open_memmap(
            cache / "features.npy",
            mode="w+",
            dtype="float32",
            shape=(
                sum(r["accepted_289"] or r["partition"] == "validation" for r in rows),
                257,
                144,
            ),
        )
        position = 0
    with zipfile.ZipFile(raw / ARCHIVE) as archive:
        for number, (rid, part) in enumerate(sorted(roles.items()), 1):
            waveform = archive.read(f"01_RawData/audio_wav/{rid}.wav")
            if hashlib.sha256(waveform).hexdigest() != admission["records"][rid]["audio_sha256"]:
                raise ValueError("SWD waveform identity changed")
            samples, rate = sf.read(io.BytesIO(waveform), dtype="float32")
            if rate != 22050 or samples.ndim != 1 or not np.isfinite(samples).all():
                raise ValueError("Invalid SWD waveform")
            if smoke:
                samples = samples[:564480]
            reference = references[rid]
            if len(samples) / rate != reference["duration"]:
                raise ValueError("SWD waveform/reference domain mismatch")
            if family == "btc":
                x, times, _ = extract(samples, rate, data_cfg)
                songs[rid] = dict(x=x, times=times, y=frame_labels(times, reference["events"]))
                np.savez_compressed(cache / (rid + ".npz"), **songs[rid])
            else:
                for row in (r for r in rows if r["recording"] == rid):
                    item = dict(row, feature=None, tokens=None)
                    local = local_intervals(reference["events"], row["start"])
                    checked = inspect_crop(local, 0.0, row["duration"])
                    if checked["accepted_289"] != row["accepted_289"]:
                        raise ValueError("SWD target admission changed")
                    if row["accepted_289"] or part == "validation":
                        begin = round(row["start"] * rate)
                        length = round(row["duration"] * rate)
                        clip = librosa.resample(
                            samples[begin : begin + length],
                            orig_sr=rate,
                            target_sr=44100,
                            res_type="soxr_hq",
                        )
                        if len(clip) != length * 2:
                            raise ValueError("SWD resampling length changed")
                        padded = np.pad(clip, (0, 1128960 - len(clip)))
                        with torch.no_grad():
                            x = extractor(torch.from_numpy(padded).unsqueeze(0))[0].T.numpy()
                        if x.shape != (257, 144) or not np.isfinite(x).all():
                            raise ValueError("Invalid SWD native CQT")
                        features[position] = x
                        item["feature"] = position
                        position += 1
                    if row["accepted_289"]:
                        item["tokens"] = encode_events(
                            crop_events(local, 0.0, row["duration"]),
                            row["duration"],
                            vocabulary_size=289,
                        )
                        sha = hashlib.sha256(
                            json.dumps(item["tokens"], separators=(",", ":")).encode()
                        ).hexdigest()
                        if sha != row["tokens_289_sha256"]:
                            raise ValueError("SWD frozen target hash changed")
                    index.append(item)
            print(f"Prepared {family} SWD {number}/{len(roles)}", flush=True)
    if family == "ted":
        features.flush()
        del features
        write_json(cache / "index.json", index)
    write_json(cache / "references.json", references)
    meta = dict(
        status="complete",
        identity=identity,
        recordings=roles,
        artifact_sha256={p.name: digest(p) for p in sorted(cache.iterdir())},
    )
    if family == "btc":
        meta["normalization"] = normalization(songs, roles)
    write_json(cache / "metadata.json", meta)
    load_cache(cache, cfg, smoke, family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("btc", "ted"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/swd"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.raw, args.cache, json.loads(args.config.read_text()), args.model, args.smoke)
