"""A7 NNLS probe (Kaggle CPU, Linux x86_64): pinned acr.data.nnls on the packaged probe audio.

    python -m acr.experiments.auxaudit.probe --input <expanded input dir> --tools <dir> \
        --output <fresh dir> [--smoke]

Checks per probe: extraction succeeds, values finite and non-negative, frame count equals
ceil(resampled samples / 2048) within +-1 frame; records CPU seconds per audio hour (parent +
Sonic Annotator children). The hard criterion is "extraction fails on any probe".
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import time
import zipfile

import librosa
import numpy as np
import soundfile as sf

from acr.common.archives import check_names
from acr.data import nnls

INPUT_NAME = "aux-audit-v1-nnls-probe"
RESULTS_NAME = "aux-audit-v1-nnls-probe-results.zip"


def cpu_seconds():
    """Parent plus reaped-children CPU time (Linux); parent process time elsewhere."""
    try:
        import resource
    except ImportError:
        return time.process_time()
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def install(root, destination, manifest_sha256, input_name=INPUT_NAME):
    """Find the Kaggle Input (ZIP or expanded), copy it and verify every file hash."""
    root, destination = Path(root), Path(destination)
    if not destination.exists():
        zips = sorted(p for p in root.rglob(input_name + ".zip") if p.is_file())
        folders = sorted(
            p.parent for p in root.rglob("manifest.json") if p.parent.name == input_name
        )
        if len(zips) + len(folders) != 1:
            raise FileNotFoundError(f"Attach exactly one {input_name}.zip; found {zips + folders}")
        temporary = destination.with_name(destination.name + ".part")
        if temporary.exists():
            shutil.rmtree(temporary)
        if zips:
            with zipfile.ZipFile(zips[0]) as archive:
                names = archive.namelist()
                check_names(names, input_name + "/")
                for name in names:
                    if name.endswith("/"):
                        continue
                    target = temporary / name[len(input_name) + 1 :]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
        else:
            shutil.copytree(folders[0], temporary)
        temporary.replace(destination)
    text = (destination / "manifest.json").read_bytes()
    if hashlib.sha256(text).hexdigest() != manifest_sha256:
        raise ValueError("Probe manifest differs from the notebook pin")
    manifest = json.loads(text)
    for item in manifest["files"]:
        if (
            hashlib.sha256((destination / item["member"]).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Probe audio hash differs: " + item["member"])
    return destination, manifest


def expected_frames(samples, rate):
    resampled = librosa.resample(samples, orig_sr=rate, target_sr=nnls.RATE, res_type="soxr_hq")
    return math.ceil(len(resampled) / nnls.STEP), len(resampled) / nnls.RATE


def probe_one(path, tools, tolerance, seconds=None):
    raw = path.read_bytes()
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if seconds is not None:
        samples = samples[: int(seconds * rate)]
    expected, duration = expected_frames(samples, rate)
    start_cpu, start_wall = cpu_seconds(), time.perf_counter()
    row = dict(native_rate=rate, audio_seconds=duration, expected_frames=expected)
    try:
        times, chroma = nnls.extract(samples, rate, tools)
    except Exception as error:  # noqa: BLE001 - failure is the measurement
        row.update(extraction_ok=False, error=f"{type(error).__name__}: {error}")
        return row
    cpu = cpu_seconds() - start_cpu
    frames = len(times)
    row.update(
        extraction_ok=True,
        nnls_frames=frames,
        frame_difference=frames - expected,
        frames_ok=abs(frames - expected) <= tolerance,
        finite=bool(np.isfinite(chroma).all()),
        non_negative=bool((chroma >= 0).all()),
        shape=list(chroma.shape),
        cpu_seconds=cpu,
        wall_seconds=time.perf_counter() - start_wall,
        cpu_seconds_per_audio_hour=cpu / duration * 3600 if duration else None,
    )
    return row


def run(input_dir, manifest, tools, output, tolerance=1, smoke=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh probe output directory")
    output.mkdir(parents=True)
    rows, seen = [], set()
    for item in manifest["files"]:
        if smoke and item["dataset"] in seen:
            continue
        seen.add(item["dataset"])
        path = Path(input_dir) / item["member"]
        row = dict(item, **probe_one(path, tools, tolerance, 5 if smoke else None))
        rows.append(row)
        print(item["dataset"], item["member"], row["extraction_ok"], row.get("nnls_frames"))
    summary = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        rows_ = [r for r in rows if r["dataset"] == dataset]
        failed = [r["member"] for r in rows_ if not r["extraction_ok"]]
        total_audio = sum(r["audio_seconds"] for r in rows_ if r["extraction_ok"])
        total_cpu = sum(r["cpu_seconds"] for r in rows_ if r["extraction_ok"])
        summary[dataset] = dict(
            status="fail" if failed else "pass",
            smoke=smoke,
            hard_criterion="extraction fails on any probe",
            failed_probes=failed,
            all_finite=all(r.get("finite", False) for r in rows_),
            all_non_negative=all(r.get("non_negative", False) for r in rows_),
            all_frames_within_tolerance=all(r.get("frames_ok", False) for r in rows_),
            frame_tolerance=tolerance,
            cpu_seconds_per_audio_hour=total_cpu / total_audio * 3600 if total_audio else None,
            probes=rows_,
            environment=dict(
                platform=platform.platform(),
                machine=platform.machine(),
                librosa=librosa.__version__,
                soundfile=sf.__version__,
                tools={k: v for k, v in tools.items() if k not in ("host", "plugin", "transform")},
                nnls_source_sha256_lf=hashlib.sha256(
                    Path(nnls.__file__).read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest(),
            ),
        )
        (output / f"nnls_probe-{dataset}.json").write_text(
            json.dumps(summary[dataset], indent=2) + "\n", encoding="utf-8"
        )
    return summary


def export(work, output, results_name=RESULTS_NAME, extras=()):
    """Results ZIP: full and smoke probe JSON plus the NNLS tools record; never overwrites.

    `extras`: (path, name) files added under the results root (v1.1: manifest.json, run.json).
    """
    work, output = Path(work), Path(output)
    if output.name != results_name or output.exists():
        raise ValueError(f"Use a fresh output path named {results_name}")
    files = sorted(work.glob("*/out/nnls_probe-*.json"))
    if not files:
        raise FileNotFoundError("No probe outputs to export")
    temporary = output.with_name(output.name + ".part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, f"{results_name[:-4]}/{path.relative_to(work).as_posix()}")
        tools = work.parent / "external/nnls-tools/tools.json"
        if tools.exists():
            archive.write(tools, f"{results_name[:-4]}/tools.json")
        for path, name in extras:
            archive.write(path, f"{results_name[:-4]}/{name}")
    temporary.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input-name", default=INPUT_NAME)
    args = parser.parse_args()
    tools = json.loads((args.tools / "tools.json").read_text(encoding="utf-8"))
    input_dir, manifest = install(
        args.input, args.output.parent / "input", args.manifest_sha256, args.input_name
    )
    summary = run(input_dir, manifest, tools, args.output, smoke=args.smoke)
    print(json.dumps({k: v["status"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
