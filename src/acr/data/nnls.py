"""Pinned NNLS bass/treble chroma for the controlled CQT comparison."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

import librosa
import numpy as np
import soundfile as sf

from acr.data.guitarset.cqt import digest
from acr.data.guitarset.event_crops import archive_members
from acr.data.multicorpus import read
from acr.data.swd import ARCHIVE

PLUGIN_COMMIT = "4c5f214a75cb354f8d8c933e161377c5b4d83713"
HOST_ARCHIVE = "sonic-annotator-1.7.0-linux64-static.tar.gz"
HOST_SHA256 = "ec7838368aa6b20a039d04ebd5d91f4efd26e9c79f713b70843e35880151b919"
OUTPUT = "vamp:nnls-chroma:nnls-chroma:bothchroma"
RATE, STEP, BLOCK = 44100, 2048, 16384


def bootstrap(root):
    """Build the author plugin; install compiler/SDK with apt before calling this."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("NNLS setup requires Linux x86_64 (Kaggle or Ubuntu WSL)")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / HOST_ARCHIVE
    if not archive.exists():
        url = (
            "https://github.com/sonic-visualiser/sonic-annotator/releases/download/"
            "sonic-annotator-1.7/" + HOST_ARCHIVE
        )
        temporary = archive.with_suffix(".part")
        with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        temporary.replace(archive)
    if digest(archive) != HOST_SHA256:
        raise ValueError("Sonic Annotator archive checksum mismatch")
    binaries = root / "host"
    if not binaries.exists():
        binaries.mkdir()
        with tarfile.open(archive) as source:
            source.extractall(binaries, filter="data")
    hosts = list(binaries.glob("*/sonic-annotator"))
    if len(hosts) != 1:
        raise ValueError("Expected exactly one Sonic Annotator executable")
    host = hosts[0]
    host.chmod(host.stat().st_mode | 0o111)
    # The official "static" archive contains an AppImage; Kaggle has no FUSE mount.
    unpacked = binaries / "squashfs-root" / "AppRun"
    if not unpacked.exists():
        subprocess.run(
            [str(host), "--appimage-extract"],
            cwd=binaries,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    host = unpacked
    plugin = root / "plugin"
    if not plugin.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/c4dm/nnls-chroma.git", str(plugin)], check=True
        )
        subprocess.run(
            ["git", "-C", str(plugin), "checkout", "--detach", PLUGIN_COMMIT], check=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(plugin), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PLUGIN_COMMIT or subprocess.check_output(
        ["git", "-C", str(plugin), "diff", "HEAD", "--"], text=True
    ):
        raise ValueError("NNLS author source differs from the pinned revision")
    library = plugin / "nnls-chroma.so"
    if not library.exists():
        subprocess.run(
            [
                "make",
                "-f",
                "Makefile.linux",
                "-j2",
                "VAMP_SDK_DIR=/usr/include",
                "BOOST_ROOT=/usr/include",
            ],
            cwd=plugin,
            check=True,
        )
    env = dict(os.environ, VAMP_PATH=str(plugin))
    available = subprocess.check_output([str(host), "-l"], env=env, text=True)
    if OUTPUT not in available:
        raise RuntimeError("Pinned NNLS bothchroma output is unavailable")
    template = subprocess.check_output([str(host), "-s", OUTPUT], env=env, text=True)
    for key, value in (("step_size", STEP), ("block_size", BLOCK)):
        template, count = re.subn(r"(vamp:" + key + r'\s+")[0-9.]+', rf"\g<1>{value}", template)
        if count != 1:
            raise ValueError("Unexpected Sonic Annotator template: " + key)
    template = template.replace(
        ":transform a vamp:Transform ;",
        f':transform a vamp:Transform ;\n    vamp:sample_rate "{RATE}"^^xsd:float ;',
    )
    transform = root / "bothchroma.ttl"
    transform.write_text(template, encoding="utf-8")
    record = dict(
        host=str(host),
        plugin=str(plugin),
        transform=str(transform),
        host_sha256=digest(host),
        host_binary_sha256=digest(host.parent / "usr/bin/sonic-annotator"),
        plugin_sha256=digest(library),
        plugin_commit=revision,
        transform_sha256=digest(transform),
        sample_rate=RATE,
        step=STEP,
        block=BLOCK,
        right_analysis_pad_samples=BLOCK,
        bin_order="bass A,Bb,B,C,C#,D,Eb,E,F,F#,G,Ab; then treble in the same order",
        output=OUTPUT,
        defaults="author NNLS defaults; normalization none; global tuning",
    )
    (root / "tools.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_csv(text):
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or any(len(row) != 26 for row in rows):
        raise ValueError("Expected Sonic CSV: source, timestamp, 24 chroma values")
    values = np.asarray([[float(value) for value in row[1:]] for row in rows], dtype=np.float64)
    times, chroma = values[:, 0], values[:, 1:]
    if (
        not np.isfinite(values).all()
        or np.any(np.diff(times) <= 0)
        or abs(times[0]) > 1e-8
        or np.any(chroma < 0)
        or (len(times) > 1 and not np.allclose(np.diff(times), STEP / RATE, atol=2e-8, rtol=0))
    ):
        raise ValueError("Invalid NNLS timestamps or nonnegative chroma")
    return times, chroma.astype(np.float32)


def align(times, chroma, target):
    """Nearest native frame; retain each family's original timestamp grid."""
    target = np.asarray(target, dtype=np.float64)
    if len(times) != len(chroma) or chroma.shape[1:] != (24,) or not len(times):
        raise ValueError("Expected matched NNLS timestamps and 24D values")
    if not np.isfinite(target).all() or np.any(np.diff(target) < 0):
        raise ValueError("Invalid target grid")
    right = np.searchsorted(times, target).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(abs(times[left] - target) <= abs(times[right] - target), left, right)
    distances = abs(times[indices] - target)
    # Final grid points may fall just beyond the last emitted native frame.
    if len(target) and (target[0] < -1e-8 or distances.max() > STEP / RATE + 1e-8):
        raise ValueError("NNLS does not cover the requested original time grid")
    return chroma[indices].copy(), float(distances.max(initial=0))


def extract(samples, rate, tools):
    samples = np.asarray(samples)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected finite nonempty mono audio")
    host, plugin, transform = (Path(tools[key]) for key in ("host", "plugin", "transform"))
    for path, key in (
        (host, "host_sha256"),
        (host.parent / "usr/bin/sonic-annotator", "host_binary_sha256"),
        (plugin / "nnls-chroma.so", "plugin_sha256"),
        (transform, "transform_sha256"),
    ):
        if digest(path) != tools[key]:
            raise ValueError("NNLS executable or transform changed")
    # Explicit resampling avoids differences in host-selected resampling policy.
    samples = librosa.resample(samples, orig_sr=rate, target_sr=RATE, res_type="soxr_hq")
    duration = len(samples) / RATE
    # This host/plugin combination otherwise omits several final analysis frames.
    samples = np.pad(samples, (0, BLOCK))
    with tempfile.TemporaryDirectory() as temporary:
        wave = Path(temporary) / "input.wav"
        sf.write(wave, samples, RATE, subtype="FLOAT")
        result = subprocess.run(
            [str(host), "-t", str(transform), str(wave), "-w", "csv", "--csv-stdout"],
            env=dict(os.environ, VAMP_PATH=str(plugin)),
            text=True,
            capture_output=True,
            check=True,
        )
    times, chroma = parse_csv(result.stdout)
    keep = times < duration
    return times[keep], chroma[keep]


def audio_members(corpus, archive):
    if corpus == "guitarset":
        return archive_members(archive, ".wav", "_mic")
    return {
        Path(name).stem: name
        for name in archive.namelist()
        if name.startswith("01_RawData/audio_wav/") and name.endswith(".wav")
    }


def identity(native, tools, family, corpus, ids):
    return dict(
        native_metadata_sha256=digest(native / "metadata.json"),
        tools={
            key: value for key, value in tools.items() if key not in ("host", "plugin", "transform")
        },
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        family=family,
        corpus=corpus,
        ids=sorted(ids),
        alignment="nearest native NNLS timestamp; original CQT frame/crop geometry and targets",
    )


def validate(cache, expected):
    meta = read(cache / "metadata.json")
    if meta["identity"] != expected or meta["status"] != "complete":
        raise ValueError("NNLS cache provenance differs; use a fresh cache directory")
    if {p.name for p in cache.iterdir()} != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("NNLS cache inventory differs")
    for name, checksum in meta["artifact_sha256"].items():
        if digest(cache / name) != checksum:
            raise ValueError("NNLS cache artifact changed: " + name)
    return meta


def prepare(native, cache, tools, family, corpus, ids):
    """Reuse admitted labels/crops; extract only train/development validation audio."""
    expected = identity(native, tools, family, corpus, ids)
    if cache.exists():
        return validate(cache, expected)
    cache.mkdir(parents=True)
    references = read(native / "references.json")
    index = read(native / "index.json") if family == "ted" else None
    source = (
        Path("data/raw") / corpus / ("audio_mono-mic.zip" if corpus == "guitarset" else ARCHIVE)
    )
    if corpus == "guitarset":
        admitted = read(native / ("metadata.json" if family == "btc" else "admission.json"))
    else:
        admitted = read("reports/baselines/swd-admission/admission.json")
    maximum = 0.0
    with zipfile.ZipFile(source) as archive:
        members = audio_members(corpus, archive)
        for number, rid in enumerate(sorted(ids), 1):
            raw = archive.read(members[rid])
            if corpus == "guitarset":
                checksum = (
                    admitted["audio_sha256"][rid]
                    if family == "btc"
                    else admitted["recordings"][rid]["audio_sha256"]
                )
            else:
                checksum = admitted["records"][rid]["audio_sha256"]
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError("Chroma audio differs from admitted CQT audio")
            samples, rate = sf.read(io.BytesIO(raw), dtype="float32")
            if samples.ndim != 1 or abs(len(samples) / rate - references[rid]["duration"]) > 1e-7:
                raise ValueError("Original mono audio/duration changed")
            if family == "btc":
                with np.load(native / (rid + ".npz"), allow_pickle=False) as original:
                    times, y = original["times"], original["y"]
                native_times, values = extract(samples, rate, tools)
                x, error = align(native_times, values, times)
                maximum = max(maximum, error)
                np.savez_compressed(cache / (rid + ".npz"), x=x, times=times, y=y)
            else:
                for row in (r for r in index if r["recording"] == rid and r["feature"] is not None):
                    start, length = round(row["start"] * rate), round(row["duration"] * rate)
                    clip = librosa.resample(
                        samples[start : start + length],
                        orig_sr=rate,
                        target_sr=RATE,
                        res_type="soxr_hq",
                    )
                    if len(clip) > 1128960:
                        raise ValueError("Event clip exceeds 25.6 seconds")
                    clip = np.pad(clip, (0, 1128960 - len(clip)))
                    native_times, values = extract(clip, RATE, tools)
                    x, error = align(native_times, values, np.arange(257) / 10)
                    maximum = max(maximum, error)
                    np.save(cache / (str(row["feature"]) + ".npy"), x, allow_pickle=False)
            print(f"NNLS {family}/{corpus}: {number}/{len(ids)}", flush=True)
    meta = dict(
        status="complete",
        identity=expected,
        maximum_alignment_seconds=maximum,
        librosa=librosa.__version__,
        soundfile=sf.__version__,
        artifact_sha256={p.name: digest(p) for p in sorted(cache.iterdir())},
    )
    (cache / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return validate(cache, expected)
