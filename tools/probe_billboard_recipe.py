"""Prepare/replay two predetermined train recordings with the proposed NNLS recipe."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

import librosa
import numpy as np
import soundfile as sf

from acr.data import nnls
from acr.data.billboard.admission import rollon_transform
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read, recording_roles
from acr.training.btc import write_json

WORK = Path("runs/billboard-recipe-probes")
REPORT = Path("reports/baselines/billboard-admission/recipe-probes.json")


def linux_path(path):
    value = Path(path).resolve().as_posix()
    return "/mnt/" + value[0].lower() + value[2:] if os.name == "nt" else value


def local_path(value):
    return (
        Path(value[5].upper() + ":" + value[6:])
        if os.name == "nt" and value.startswith("/mnt/")
        else Path(value)
    )


def prepare(work):
    if work.exists():
        raise FileExistsError("Preserve probes; use an unused work directory")
    work.mkdir(parents=True)
    tools = read("runs/external/nnls-tools/tools.json")
    for name, key in (
        (local_path(tools["host"]), "host_sha256"),
        (local_path(tools["host"]).parent / "usr/bin/sonic-annotator", "host_binary_sha256"),
        (local_path(tools["plugin"]) / "nnls-chroma.so", "plugin_sha256"),
        (local_path(tools["transform"]), "transform_sha256"),
    ):
        if digest(name) != tools[key]:
            raise ValueError("Reviewed NNLS binary/transform changed")
    original = local_path(tools["transform"]).read_text(encoding="utf-8")
    transform = work / "bothchroma-rollon1.ttl"
    transform.write_text(rollon_transform(original), encoding="utf-8")
    derived = dict(
        tools,
        transform=linux_path(transform),
        transform_sha256=digest(transform),
        spectral_rollon_percent=1,
        defaults="author NNLS defaults except rollon 1%; full-recording extraction",
    )
    write_json(work / "tools-rollon1.json", derived)
    jobs, recordings = [], {}
    for corpus in ("guitarset", "swd"):
        rid = min(rid for rid, part in recording_roles(corpus).items() if part == "train")
        metadata = read(
            "data/processed/"
            + ("guitarset-cqt-player" if corpus == "guitarset" else "swd-btc")
            + "/metadata.json"
        )
        archive = (
            Path("data/raw")
            / corpus
            / ("audio_mono-mic.zip" if corpus == "guitarset" else nnls.ARCHIVE)
        )
        with zipfile.ZipFile(archive) as source:
            payload = source.read(nnls.audio_members(corpus, source)[rid])
        expected = (
            metadata["audio_sha256"][rid]
            if corpus == "guitarset"
            else read("reports/baselines/swd-admission/admission.json")["records"][rid][
                "audio_sha256"
            ]
        )
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Probe waveform differs from admitted training recording")
        audio, rate = sf.read(io.BytesIO(payload), dtype="float32")
        assert audio.ndim == 1
        audio = librosa.resample(audio, orig_sr=rate, target_sr=nnls.RATE, res_type="soxr_hq")
        duration = len(audio) / nnls.RATE
        recordings[corpus] = dict(
            id=rid, partition="train", audio_sha256=expected, duration=duration
        )
        for condition in ("full-rollon0", "full-rollon1", "crop-rollon1"):
            crop = (
                audio
                if condition.startswith("full")
                else np.pad(audio[:1128960], (0, max(0, 1128960 - len(audio))))
            )
            path = work / (corpus + "-" + condition + ".wav")
            sf.write(path, np.pad(crop, (0, nnls.BLOCK)), nnls.RATE, subtype="FLOAT")
            jobs.append(
                dict(
                    key=corpus + "/" + condition,
                    corpus=corpus,
                    condition=condition,
                    duration=duration if condition.startswith("full") else 25.6,
                    wav=linux_path(path),
                    wave_sha256=digest(path),
                    csv=linux_path(path.with_suffix(".csv")),
                    transform=(
                        tools["transform"]
                        if condition.endswith("rollon0")
                        else derived["transform"]
                    ),
                )
            )
    write_json(
        work / "jobs.json", dict(tools=tools, derived=derived, recordings=recordings, jobs=jobs)
    )
    script = """import json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
queue=json.loads(Path(sys.argv[1]).read_text())
def run(job):
    with open(job['csv'],'w') as out,open(job['csv']+'.log','w') as err:
        subprocess.run([queue['tools']['host'],'-t',job['transform'],job['wav'],'-w','csv','--csv-stdout'],env=dict(os.environ,VAMP_PATH=queue['tools']['plugin']),stdout=out,stderr=err,check=True)
    return job['key']
with ThreadPoolExecutor(2) as pool:
    for name in pool.map(run,queue['jobs']): print('Extracted',name,flush=True)
"""
    (work / "extract_jobs.py").write_text(script, encoding="utf-8")
    return len(jobs)


def extract(work):
    command = ["python3", linux_path(work / "extract_jobs.py"), linux_path(work / "jobs.json")]
    if os.name == "nt":
        command = ["wsl", "-d", "Ubuntu", "--", *command]
    subprocess.run(command, check=True)


def score(work, output):
    queue = read(work / "jobs.json")
    arrays = {}
    report = dict(
        status="passed",
        recordings=queue["recordings"],
        tools=queue["tools"],
        derived=queue["derived"],
        probes={},
        scope="Two predetermined train-source feature probes, no model/training/normalization fitting; not exact historical Billboard reproduction",
        runtime=dict(numpy=np.__version__, librosa=librosa.__version__, soundfile=sf.__version__),
        source_sha256_lf={
            p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (
                "src/acr/data/nnls.py",
                "src/acr/data/billboard/admission.py",
                "tools/probe_billboard_recipe.py",
            )
        },
    )
    for job in queue["jobs"]:
        assert digest(local_path(job["wav"])) == job["wave_sha256"]
        path = local_path(job["csv"])
        times, x = nnls.parse_csv(path.read_text())
        keep = times < job["duration"]
        times, x = times[keep], x[keep]
        arrays[job["key"]] = (times, x)
        report["probes"][job["key"]] = dict(
            wave_sha256=job["wave_sha256"],
            frames=len(times),
            width=x.shape[1],
            csv_sha256=digest(path),
            minimum=float(x.min()),
            maximum=float(x.max()),
            last_frame_seconds=float(times[-1]),
        )
    for corpus in ("guitarset", "swd"):
        a, x = arrays[corpus + "/full-rollon0"]
        b, y = arrays[corpus + "/full-rollon1"]
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(y).all() and np.all(y >= 0)
        target = np.arange(257) / 10
        valid = target < min(25.6 + 1e-9, queue["recordings"][corpus]["duration"])
        target = target[valid]
        full, error = nnls.align(b, y, target)
        event_input = np.zeros((257, 24), dtype=np.float32)
        event_input[valid] = full
        assert np.isfinite(event_input).all() and np.all(event_input[~valid] == 0)
        assert np.allclose(np.diff(b[::2]), 2048 / 22050, atol=2e-8, rtol=0)
        times, z = arrays[corpus + "/crop-rollon1"]
        cropped, _ = nnls.align(times, z, target)
        report["probes"][corpus + "/comparison"] = dict(
            rollon_changed_values=int((x != y).sum()),
            rollon_mean_absolute_difference=float(np.abs(x - y).mean()),
            rollon_maximum_absolute_difference=float(np.abs(x - y).max()),
            crop_scope_changed_values=int((full != cropped).sum()),
            crop_scope_mean_absolute_difference=float(np.abs(full - cropped).mean()),
            E_shape=list(event_input.shape),
            E_valid_frames=len(target),
            E_zero_padded_frames=257 - len(target),
            E_maximum_alignment_seconds=error,
            F_shape=list(y[::2].shape),
        )
    write_json(output, report)
    print(json.dumps(report["probes"], indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "extract", "score"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.phase == "prepare":
        print("Prepared", prepare(args.work), "NNLS probes")
    elif args.phase == "extract":
        extract(args.work)
    else:
        score(args.work, args.output)
