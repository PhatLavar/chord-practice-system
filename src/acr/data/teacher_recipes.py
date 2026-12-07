"""Paired CQT/NNLS event clips from original and fixed augmented training waveforms."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from acr.data import chroma, nnls
from acr.data.event_tokens import encode_events, ROOT_OFFSET
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.event_crops import canonical_intervals, crop_events, inspect_crop
from acr.data.multicorpus import read, recording_roles, selected_ids
from acr.models.ted import load_author, verify_source
from acr.data.swd_cache import write_json, reference_prefix

PLAN = Path("configs/baselines/ted-augmentation.json")
CORPORA = ("guitarset", "swd")
SAMPLES = 1128960


def load_plan(path=PLAN):
    plan = read(path)
    expected = dict(
        method="frozen_waveform_pitch_and_crop_bank",
        semitones=[-2, 0, 2],
        crop_grid_seconds=0.1,
        attempts=16,
        fallback="original admitted crop start; retain sampled pitch",
        views_per_training_slot=1,
    )
    if (
        plan["protocol"] != "b6-paired-waveform-augmentation-v1"
        or plan["seed"] != 20261119
        or plan["corpora"] != list(CORPORA)
        or plan["augmentation"] != expected
        or plan["conditions"]
        != ["cqt_control", "cqt_augmented", "chroma_control", "chroma_augmented"]
    ):
        raise ValueError("Expected the declared B6 four-condition screen")
    for key in ("cache_root", "tools_root", "upstream"):
        value = Path(plan[key])
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("Use repository-relative roots")
    return plan


def roles(corpus, smoke):
    source = recording_roles(corpus)
    return {rid: source[rid] for rid in sorted(selected_ids(source, smoke))}


def cache_path(plan, corpus, smoke):
    return Path(plan["cache_root"]) / ("smoke" if smoke else "full") / corpus


def tokens_for_crop(intervals, start, duration):
    events = crop_events(intervals, start, start + duration)
    local = [
        dict(start=a, end=events[i + 1][0] if i + 1 < len(events) else duration, label=label)
        for i, (a, label) in enumerate(events)
    ]
    checked = inspect_crop(local, 0.0, duration)
    if not checked["accepted_289"]:
        return None
    tokens = encode_events(events, duration, vocabulary_size=289)
    return tokens if len(tokens) <= 512 else None


def transpose_tokens(tokens, semitones):
    if type(semitones) is not int:
        raise ValueError("Expected integer semitone shift")
    shifted = list(tokens)
    for position in range(2, len(shifted) - 1, 3):
        root = shifted[position] - ROOT_OFFSET
        if not 0 <= root <= 12:
            raise ValueError("Invalid root in event tokens")
        if root < 12:
            shifted[position] = ROOT_OFFSET + (root + semitones) % 12
    return shifted


def augmented_crop(intervals, row, total, seed, settings):
    rng = np.random.default_rng(seed)
    shift = int(rng.choice(settings["semitones"]))
    maximum = max(0, int(math.floor((total - row["duration"]) * 10 + 1e-8)))
    for attempt in range(1, settings["attempts"] + 1):
        start = int(rng.integers(maximum + 1)) / 10
        tokens = tokens_for_crop(intervals, start, row["duration"])
        if tokens is not None:
            return dict(
                start=start,
                duration=row["duration"],
                tokens=transpose_tokens(tokens, shift),
                semitones=shift,
                attempts=attempt,
                fallback=False,
            )
    return dict(
        start=row["start"],
        duration=row["duration"],
        tokens=transpose_tokens(row["tokens"], shift),
        semitones=shift,
        attempts=settings["attempts"],
        fallback=True,
    )


def waveform(samples, rate, start, duration, shift):
    begin, length = round(start * rate), round(duration * rate)
    clip = samples[begin : begin + length]
    if len(clip) != length or not len(clip) or not np.isfinite(clip).all():
        raise ValueError("Invalid source crop")
    clip = librosa.resample(clip, orig_sr=rate, target_sr=44100, res_type="soxr_hq")
    if shift:
        clip = librosa.effects.pitch_shift(clip, sr=44100, n_steps=shift, res_type="soxr_hq")
    if abs(len(clip) / 44100 - duration) > 1 / rate + 1 / 44100 or len(clip) > SAMPLES:
        raise ValueError("Waveform transform changed the time domain")
    return np.asarray(clip, dtype=np.float32)


def extract_pair(clip, duration, extractor, tools):
    padded = np.pad(clip, (0, SAMPLES - len(clip)))
    with torch.no_grad():
        cqt = extractor(torch.from_numpy(padded).unsqueeze(0))[0].T.numpy()
    times, values = chroma.extract(padded, 44100, tools)
    target = np.arange(257) / 10
    chromatic, _ = nnls.align(times, values, target)
    valid = target < duration
    for array, width in ((cqt, 144), (chromatic, 24)):
        if array.shape != (257, width) or not np.isfinite(array).all():
            raise ValueError("Invalid paired feature geometry")
        array[~valid] = 0
    return cqt.astype(np.float32), chromatic.astype(np.float32)


def identity(plan, corpus, smoke, spec):
    sources = [
        "src/acr/data/teacher_recipes.py",
        "src/acr/data/chroma.py",
        "src/acr/data/nnls.py",
        "src/acr/data/guitarset/event_crops.py",
        "src/acr/data/guitarset/labels.py",
        "src/acr/data/event_tokens.py",
        "src/acr/models/ted.py",
        "src/acr/data/swd.py",
    ]
    for path, sha in plan["split_sha256_lf"].items():
        if hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha:
            raise ValueError("Frozen split changed")
    return dict(
        protocol=plan["protocol"],
        plan=plan,
        corpus=corpus,
        smoke=smoke,
        roles=roles(corpus, smoke),
        raw_sources=chroma.source_hashes(corpus),
        tools={k: v for k, v in spec.items() if k not in ("host", "plugin", "transform")},
        source_sha256_lf={
            p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sources
        },
        upstream=verify_source(Path(plan["upstream"])),
        torch=torch.__version__,
        numpy=np.__version__,
        librosa=librosa.__version__,
        soundfile=sf.__version__,
    )


def validate(cache, expected):
    metadata = read(cache / "metadata.json")
    if metadata["identity"] != expected or metadata["status"] != "complete":
        raise ValueError("Recipe cache identity/status changed")
    if {p.name for p in cache.iterdir()} != set(metadata["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("Recipe cache inventory changed")
    for name, sha in metadata["artifact_sha256"].items():
        if digest(cache / name) != sha:
            raise ValueError("Recipe artifact changed: " + name)
    return metadata


def seal(cache, metadata):
    write_json(cache / "metadata.json.part", metadata)
    (cache / "metadata.json.part").replace(cache / "metadata.json")


def prepare(plan, corpus, smoke=False):
    spec = read(Path(plan["tools_root"]) / "tools.json")
    expected = identity(plan, corpus, smoke, spec)
    for path, sha in expected["raw_sources"].items():
        if digest(Path(path)) != sha:
            raise ValueError("Raw source checksum mismatch")
    cache = cache_path(plan, corpus, smoke)
    if (cache / "metadata.json").exists():
        metadata = read(cache / "metadata.json")
        if metadata["identity"] != expected:
            raise ValueError("Partial/complete recipe belongs to a different source")
        if metadata["status"] == "complete":
            return validate(cache, expected)
        if metadata["status"] != "preparing":
            raise ValueError("Unknown preparation state")
    else:
        if cache.exists():
            raise FileExistsError("Preserve cache without an identity")
        cache.mkdir(parents=True)
        metadata = dict(status="preparing", identity=expected, artifact_sha256={})
        seal(cache, metadata)
    allowed = {rid + suffix for rid in expected["roles"] for suffix in (".npz", ".npz.part")} | {
        "metadata.json",
        "metadata.json.part",
        "index.json",
        "references.json",
        "audio.json",
    }
    if {p.name for p in cache.iterdir()} - allowed:
        raise ValueError("Unexpected partial preparation files")
    for name, sha in metadata["artifact_sha256"].items():
        if digest(cache / name) != sha:
            raise ValueError("Sealed record changed")
    torch.set_num_threads(4)
    author = load_author(Path(plan["upstream"]), vocabulary_size=289)
    extractor = author.CqtLayer(
        sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
    )
    references, index, audio = {}, [], {}
    for number, (rid, reference, source, audio_sha) in enumerate(
        chroma.records(corpus, expected["roles"]), 1
    ):
        samples, rate = source
        intervals, _ = canonical_intervals(reference["events"], reference["duration"])
        rows = []
        limit = 1 if smoke else math.ceil(reference["duration"] / 25.6)
        for crop in range(limit):
            start = crop * 256 / 10
            duration = min(25.6, reference["duration"] - start)
            tokens = tokens_for_crop(intervals, start, duration)
            row = dict(
                recording=rid,
                crop=crop,
                start=start,
                duration=duration,
                observed_duration=duration,
                partition=expected["roles"][rid],
                tokens=tokens,
            )
            rows.append(dict(row, view="control", feature=len(rows)))
            if row["partition"] == "train" and tokens is not None:
                seed = int.from_bytes(
                    hashlib.sha256(f"{plan['seed']}/{corpus}/{rid}/{crop}".encode()).digest()[:8],
                    "little",
                )
                changed = augmented_crop(
                    intervals, row, reference["duration"], seed, plan["augmentation"]
                )
                rows.append(dict(row, **changed, view="augmented", feature=len(rows)))
        name = rid + ".npz"
        if name not in metadata["artifact_sha256"]:
            pairs = {}
            for row in rows:
                clip = waveform(
                    samples, rate, row["start"], row["duration"], row.get("semitones", 0)
                )
                cqt, chromatic = extract_pair(clip, row["duration"], extractor, spec)
                pairs[str(row["feature"]) + "_cqt"] = cqt
                pairs[str(row["feature"]) + "_chroma"] = chromatic
                row["waveform_sha256"] = hashlib.sha256(clip.tobytes()).hexdigest()
            pairs["rows_json"] = np.asarray(json.dumps(rows))
            with (cache / (name + ".part")).open("wb") as stream:
                np.savez_compressed(stream, **pairs)
            (cache / (name + ".part")).replace(cache / name)
            metadata["artifact_sha256"][name] = digest(cache / name)
            seal(cache, metadata)
        else:
            with np.load(cache / name, allow_pickle=False) as arrays:
                previous = json.loads(str(arrays["rows_json"]))
            if [{k: v for k, v in r.items() if k != "waveform_sha256"} for r in previous] != rows:
                raise ValueError("Recovered view geometry/targets changed")
            rows = previous
        references[rid] = reference
        audio[rid] = audio_sha
        index.extend(rows)
        print("Prepared paired E recipe", corpus, number, "/", len(expected["roles"]), flush=True)
    if set(references) != set(expected["roles"]):
        raise ValueError("Incomplete waveform roster")
    for name, value in (
        ("references.json", references),
        ("index.json", index),
        ("audio.json", audio),
    ):
        write_json(cache / name, value)
        metadata["artifact_sha256"][name] = digest(cache / name)
    metadata["status"] = "complete"
    seal(cache, metadata)
    return validate(cache, expected)


class Features:
    def __init__(self, arrays):
        self.arrays = arrays

    def __getitem__(self, key):
        return self.arrays[key]


def inputs(plan, condition, smoke):
    if condition not in plan["conditions"]:
        raise ValueError("Unknown E recipe condition")
    representation, policy = condition.split("_")
    view = "control" if policy == "control" else "augmented"
    spec = read(Path(plan["tools_root"]) / "tools.json")
    train, validation, references, metadata, arrays = {}, {}, {}, {}, {}
    for corpus in CORPORA:
        cache = cache_path(plan, corpus, smoke)
        metadata[corpus] = validate(cache, identity(plan, corpus, smoke, spec))
        index = read(cache / "index.json")
        refs = read(cache / "references.json")
        references[corpus] = {
            rid: ref
            for rid, ref in refs.items()
            if metadata[corpus]["identity"]["roles"][rid] == "validation"
        }
        if smoke:
            references[corpus] = {
                rid: reference_prefix(ref, min(ref["duration"], 25.6))
                for rid, ref in references[corpus].items()
            }
        train[corpus], validation[corpus] = [], []
        for rid in metadata[corpus]["identity"]["roles"]:
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as stored:
                for row in (r for r in index if r["recording"] == rid):
                    if row["partition"] == "train" and (
                        row["view"] != view or row["tokens"] is None
                    ):
                        continue
                    if row["partition"] == "validation" and row["view"] != "control":
                        raise ValueError("Augmentation entered validation")
                    key = (corpus, rid, row["feature"])
                    x = stored[str(row["feature"]) + "_" + representation]
                    if (
                        x.shape != (257, 144 if representation == "cqt" else 24)
                        or not np.isfinite(x).all()
                    ):
                        raise ValueError("Invalid recipe feature")
                    arrays[key] = x
                    target = train[corpus] if row["partition"] == "train" else validation[corpus]
                    target.append(dict(row, feature=key))
        if not train[corpus] or not validation[corpus]:
            raise ValueError("Missing admitted train/validation examples")
    return dict(
        train=train,
        validation=validation,
        references=references,
        metadata=metadata,
        normalization=None,
        features=Features(arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--corpus", choices=CORPORA, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(load_plan(args.plan), args.corpus, args.smoke)
