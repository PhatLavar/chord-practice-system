"""Native per-crop TE-DS features, immutable targets and original raw references."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import soundfile as sf
import torch

from acr.data.event_tokens import encode_events
from acr.data.guitarset.cqt import INVENTORY, digest
from acr.data.guitarset.event_crops import (
    CROP_SAMPLES,
    FOLDS,
    SAMPLE_RATE,
    archive_members,
    audit,
    canonical_intervals,
    crop_events,
)
from acr.models.ted import load_author, verify_source


def cache_identity(cfg, smoke):
    data = cfg["data"]
    if (
        data["fold"] != 0
        or data["folds_path"] != FOLDS.as_posix()
        or data["crop_samples"] != CROP_SAMPLES
        or data["right_pad_audio_tails"] is not True
        or data["augmentation"] != "none"
        or data["scalar_normalization"] is not False
    ):
        raise ValueError("Unsupported event-data policy")
    manifest = verify_source(Path(cfg["upstream"]))
    return dict(
        audio=cfg["audio"],
        data=cfg["data"],
        vocabulary_size=cfg["vocabulary_size"],
        smoke=smoke,
        folds_sha256=digest(FOLDS),
        release_manifest_sha256=digest(INVENTORY),
        upstream_commit=manifest["commit"],
        source_sha256_lf={
            name: hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in (
                "src/acr/data/guitarset/ted_cache.py",
                "src/acr/data/guitarset/event_crops.py",
                "src/acr/data/event_tokens.py",
                "src/acr/models/ted.py",
            )
        },
    )


def load_cache(cache, cfg, smoke=False):
    meta = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if meta["identity"] != cache_identity(cfg, smoke) or meta["status"] != "complete":
        raise ValueError("TE-DS cache source/config/mode mismatch")
    expected = set(meta["artifact_sha256"]) | {"metadata.json"}
    if {p.name for p in cache.iterdir()} != expected:
        raise ValueError("TE-DS cache inventory mismatch")
    for name, checksum in meta["artifact_sha256"].items():
        if digest(cache / name) != checksum:
            raise ValueError("TE-DS cache artifact changed: " + name)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    references = json.loads((cache / "references.json").read_text(encoding="utf-8"))
    x = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (sum(row["feature"] is not None for row in index), 257, 144):
        raise ValueError("Invalid TE-DS feature geometry")
    return x, index, references, meta


def prepare(raw, cache, cfg, smoke=False, device="cpu"):
    if cache.exists():
        load_cache(cache, cfg, smoke)
        return
    if cfg["audio"] != dict(
        sample_rate=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
    ):
        raise ValueError("Expected the admitted native log-CQT recipe")
    if cfg["data"]["crop_samples"] != CROP_SAMPLES or cfg["vocabulary_size"] != 289:
        raise ValueError("Expected admitted 25.6-second unknown-289 crops")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Unavailable extraction device")
    identity = cache_identity(cfg, smoke)
    summary, rows = audit(raw)
    if smoke:
        selected = {
            rid
            for part in ("train", "validation")
            for rid in sorted(
                rid for rid, r in summary["recordings"].items() if r["partition"] == part
            )[:2]
        }
        rows = [row for row in rows if row["recording"] in selected]
    if not smoke and (
        summary["counts"]["train"]["accepted_289_crops"] != 394
        or summary["counts"]["validation"]["crops"] != 100
    ):
        raise ValueError("Admission inventory changed")
    if any(not row["accepted_289"] for row in rows if row["partition"] == "validation"):
        raise ValueError("Validation CE contract changed; do not drop validation inputs")
    cache.mkdir(parents=True)
    torch.set_num_threads(4)
    author = load_author(Path(cfg["upstream"]), vocabulary_size=289)
    extractor = author.CqtLayer(
        sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
    )
    features = np.lib.format.open_memmap(
        cache / "features.npy",
        mode="w+",
        dtype="float32",
        shape=(sum(row["accepted_289"] for row in rows), 257, 144),
    )
    references, index, position = {}, [], 0
    with zipfile.ZipFile(raw / "annotation.zip") as annotations, zipfile.ZipFile(
        raw / "audio_mono-mic.zip"
    ) as audio:
        labels, waves = archive_members(annotations, ".jams"), archive_members(
            audio, ".wav", "_mic"
        )
        for rid in sorted({row["recording"] for row in rows}):
            doc = json.loads(annotations.read(labels[rid]))
            events = next(
                layer["data"]
                for layer in doc["annotations"]
                if layer["namespace"] == "chord"
                and "Chord sheet-informed" in layer["annotation_metadata"]["annotation_rules"]
            )
            raw_audio = audio.read(waves[rid])
            if hashlib.sha256(raw_audio).hexdigest() != summary["recordings"][rid]["audio_sha256"]:
                raise ValueError("Audio identity changed")
            samples, rate = sf.read(io.BytesIO(raw_audio), dtype="float32")
            if rate != SAMPLE_RATE or samples.ndim != 1 or not np.isfinite(samples).all():
                raise ValueError("Invalid waveform")
            duration = len(samples) / rate
            references[rid] = dict(duration=duration, events=events)
            intervals, _ = canonical_intervals(events, duration)
            for row in (row for row in rows if row["recording"] == rid):
                item = dict(row, feature=None, tokens=None)
                if row["accepted_289"]:
                    begin, length = round(row["start"] * rate), round(row["duration"] * rate)
                    clip = samples[begin : begin + length]
                    if len(clip) != length:
                        raise ValueError("Crop exceeds waveform")
                    padded = np.pad(clip, (0, CROP_SAMPLES - length))
                    with torch.no_grad():
                        x = extractor(torch.from_numpy(padded).unsqueeze(0).to(device))
                    x = x[0].T.cpu().numpy()
                    if x.shape != (257, 144) or not np.isfinite(x).all():
                        raise ValueError("Invalid native CQT")
                    features[position] = x
                    item["feature"] = position
                    item["tokens"] = encode_events(
                        crop_events(intervals, row["start"], row["start"] + row["duration"]),
                        row["duration"],
                        vocabulary_size=289,
                    )
                    position += 1
                    if position % 20 == 0 or smoke:
                        print(f"Prepared {position}/{len(features)} native crops", flush=True)
                index.append(item)
    features.flush()
    del features
    for name, value in (("index", index), ("references", references), ("admission", summary)):
        (cache / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    meta = dict(
        status="complete",
        identity=identity,
        extraction_device=device,
        torch=torch.__version__,
        numpy=np.__version__,
        soundfile=sf.__version__,
        artifact_sha256={p.name: digest(p) for p in sorted(cache.iterdir())},
    )
    (cache / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    load_cache(cache, cfg, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/baselines/ted-b1-guitarset.json")
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw/guitarset"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.raw, args.cache, json.loads(args.config.read_text()), args.smoke, args.device)
