"""Replay selected b11/b12 checkpoints on CPU using validated feature provenance."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

import librosa
import numpy as np
import soundfile as sf
import torch

from acr.data import nnls
from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.models.btc import BTCFrame, predict_frames, btc_symbols
from acr.models.ted import greedy_tokens, load_author
from acr.evaluation.guitarset import timeline
from acr.evaluation.intervals import score as score_intervals
from acr.training.btc import write_json
from verify_mixture import state_digest

JOB_SCRIPT = """import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
queue=json.loads(Path(sys.argv[1]).read_text())
def extract(job):
    with open(job["csv"],"w") as out, open(job["csv"]+".log","w") as err:
        subprocess.run([queue["tools"]["host"],"-t",queue["tools"]["transform"],job["wave"],"-w","csv","--csv-stdout"],env=dict(os.environ,VAMP_PATH=queue["tools"]["plugin"]),stdout=out,stderr=err,check=True)
    return job["key"]
with ThreadPoolExecutor(4) as pool:
    for i,key in enumerate(pool.map(extract,queue["jobs"]),1):
        if i%20==0 or i==len(queue["jobs"]): print("NNLS replay",i,"/",len(queue["jobs"]),flush=True)
"""


def linux_path(path):
    value = Path(path).resolve().as_posix()
    return "/mnt/" + value[0].lower() + value[2:] if os.name == "nt" else value


def prepare(results, work):
    """Only admitted validation recordings are read; no training or feature-statistic fitting."""
    work.mkdir(parents=True, exist_ok=True)
    queue_path = work / "jobs.json"
    if queue_path.exists():
        raise FileExistsError(
            "Replay preparation already exists; use the score phase or a fresh workspace"
        )
    tools = read("runs/external/nnls-tools/tools.json")
    jobs = []
    with zipfile.ZipFile(results) as z:
        root = z.namelist()[0].split("/")[0] + "/"
        get = lambda name: json.loads(z.read(root + name))
        frame = get("full/chroma/btc/train/inputs.json")
        swd = read("reports/baselines/swd-admission/admission.json")
        for corpus in ("guitarset", "swd"):
            archive_path = (
                Path("data/raw")
                / corpus
                / ("audio_mono-mic.zip" if corpus == "guitarset" else nnls.ARCHIVE)
            )
            spec = get("full/chroma/ted/train/run.json")["identity"]["plan"]["sources"][corpus]
            index = get("inputs/" + spec["ted_cache"] + "/index.json")
            references = frame["validation_references"][corpus]
            with zipfile.ZipFile(archive_path) as source:
                members = nnls.audio_members(corpus, source)
                for rid in sorted(references):
                    data = source.read(members[rid])
                    expected = (
                        frame["metadata"][corpus]["audio_sha256"][rid]
                        if corpus == "guitarset"
                        else swd["records"][rid]["audio_sha256"]
                    )
                    assert hashlib.sha256(data).hexdigest() == expected
                    samples, rate = sf.read(io.BytesIO(data), dtype="float32")
                    assert (
                        samples.ndim == 1
                        and abs(len(samples) / rate - references[rid]["duration"]) < 1e-8
                    )
                    clips = [("btc", None, samples, rate, len(samples) / rate)]
                    for row in index:
                        if row["recording"] != rid or row["partition"] != "validation":
                            continue
                        start, length = round(row["start"] * rate), round(row["duration"] * rate)
                        clip = librosa.resample(
                            samples[start : start + length],
                            orig_sr=rate,
                            target_sr=44100,
                            res_type="soxr_hq",
                        )
                        clip = np.pad(clip, (0, 1128960 - len(clip)))
                        clips.append(("ted", row, clip, 44100, 25.6))
                    for family, row, clip, sr, duration in clips:
                        key = (
                            corpus
                            + "--"
                            + family
                            + "--"
                            + rid
                            + ("--" + str(row["crop"]) if row else "")
                        )
                        wave = work / (key + ".wav")
                        clip = librosa.resample(
                            clip, orig_sr=sr, target_sr=44100, res_type="soxr_hq"
                        )
                        sf.write(wave, np.pad(clip, (0, nnls.BLOCK)), 44100, subtype="FLOAT")
                        jobs.append(
                            dict(
                                key=key,
                                corpus=corpus,
                                family=family,
                                recording=rid,
                                row=row,
                                duration=duration,
                                wave=linux_path(wave),
                                csv=linux_path(work / (key + ".csv")),
                            )
                        )
            print("Prepared validation audio", corpus, len(references), flush=True)
    write_json(queue_path, dict(tools=tools, jobs=jobs, source_results_sha256=digest(results)))
    (work / "extract_jobs.py").write_text(JOB_SCRIPT, encoding="utf-8")
    return len(jobs)


def extract(work):
    command = ["python3", linux_path(work / "extract_jobs.py"), linux_path(work / "jobs.json")]
    if os.name == "nt":
        command = ["wsl", "-d", "Ubuntu", "--", *command]
    subprocess.run(command, check=True)


def score(results, checkpoints, work, output, seed=None):
    torch.set_num_threads(4)
    queue = read(work / "jobs.json")
    if seed is None:
        assert queue["source_results_sha256"] == digest(results)
    else:
        assert seed in (20261120, 20261121)
        assert (
            queue["source_results_sha256"]
            == read("reports/baselines/frontend-comparison/result-verification.json")[
                "results_sha256"
            ]
        )
    report = dict(
        scope="Selected frozen checkpoints; CPU inference without optimization, reselection, target normalization fitting or protected GuitarSet test data.",
        results_sha256=digest(results),
        checkpoints_sha256=digest(checkpoints),
        torch=torch.__version__,
        numpy=np.__version__,
        librosa=librosa.__version__,
        helper_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        families={},
        cqt_event_reuse={},
        feature_reconstruction={},
        feature_source_results_sha256=queue["source_results_sha256"],
        seed=seed or 20261119,
        metadata_serialization_differences=[],
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = z.namelist()[0].split("/")[0] + "/"
        input_root = root
        if seed is not None:
            root += f"seed{seed}/"
        get = lambda name: json.loads(
            z.read((input_root if name.startswith("inputs/") else root) + name)
        )
        if seed is not None:
            # Reuse only the already reconstructed, identical admitted feature recipe/roster.
            anchor_path = Path("runs/imports/b4-cqt-chroma-fe-seed20261119-results.zip")
            assert digest(anchor_path) == queue["source_results_sha256"]
            with zipfile.ZipFile(anchor_path) as anchor:
                aroot = anchor.namelist()[0].split("/")[0] + "/"
                for family in ("btc", "ted"):
                    for condition in ("cqt", "chroma"):
                        stem = f"full/{condition}/{family}/train/"
                        prior_run = json.loads(anchor.read(aroot + stem + "run.json"))
                        run = get(stem + "run.json")
                        assert get(stem + "inputs.json") == json.loads(
                            anchor.read(aroot + stem + "inputs.json")
                        )
                        current = run["identity"]["frontend"]["chroma_metadata"]
                        previous = prior_run["identity"]["frontend"]["chroma_metadata"]
                        for corpus in current:
                            a = current[corpus]["identity"]["native_metadata_sha256"]
                            b = previous[corpus]["identity"]["native_metadata_sha256"]
                            assert a == run["identity"]["cache_metadata_sha256"][corpus][family]
                            assert (
                                b == prior_run["identity"]["cache_metadata_sha256"][corpus][family]
                            )
                            if a != b:
                                report["metadata_serialization_differences"].append(
                                    dict(
                                        family=family,
                                        corpus=corpus,
                                        current=a,
                                        historical=b,
                                        parsed_metadata_and_feature_hashes_identical=True,
                                    )
                                )
                                previous[corpus]["identity"]["native_metadata_sha256"] = a
                        assert current == previous
        for job in queue["jobs"]:
            times, values = nnls.parse_csv((work / (job["key"] + ".csv")).read_text())
            keep = times < job["duration"]
            target = np.arange(257) / 10 if job["family"] == "ted" else None
            if target is None:
                prediction = (
                    root
                    + "full/chroma/btc/train/selected/"
                    + job["corpus"]
                    + "/"
                    + job["recording"]
                    + ".npz"
                )
                with np.load(io.BytesIO(z.read(prediction)), allow_pickle=False) as arrays:
                    target, y = arrays["times"], arrays["reference"]
            x, error = nnls.align(times[keep], values[keep], target)
            if job["family"] == "ted":
                path = work / (job["key"] + ".npy")
                np.save(path, x, allow_pickle=False)
                filename = str(job["row"]["feature"]) + ".npy"
            else:
                path = work / (job["key"] + ".npz")
                np.savez_compressed(path, x=x, times=target, y=y)
                filename = job["recording"] + ".npz"
            meta = get("full/chroma/" + job["family"] + "/train/run.json")["identity"]["frontend"][
                "chroma_metadata"
            ][job["corpus"]]
            record = report["feature_reconstruction"].setdefault(
                job["family"] + "/" + job["corpus"],
                dict(files=0, exact_artifact_hashes=0, maximum_alignment_seconds=0.0),
            )
            record["files"] += 1
            record["exact_artifact_hashes"] += int(
                digest(path) == meta["artifact_sha256"][filename]
            )
            record["maximum_alignment_seconds"] = max(record["maximum_alignment_seconds"], error)

        conditions = [("cqt", "btc"), ("chroma", "btc"), ("chroma", "ted")]
        if seed is not None:
            conditions.append(("cqt", "ted"))
        for condition, family in conditions:
            stem = "full/" + condition + "/" + family + "/train/"
            run = get(stem + "run.json")
            cfg = get(
                "inputs/" + run["identity"]["plan"]["sources"]["guitarset"][family + "_config"]
            )
            cfg["model"] = run["identity"]["frontend"]["model_config"]
            model = (
                BTCFrame(cfg["model"])
                if family == "btc"
                else load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
                    **cfg["model"]
                )
            )
            saved = torch.load(
                io.BytesIO(weights.read(root + stem + "best.pt")),
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            before = state_digest(model.state_dict())
            assert before == get(stem + "metrics.json")["selected_state_sha256"]
            measured = dict(state_sha256=before, corpora={})
            inputs = get(stem + "inputs.json")
            for corpus in ("guitarset", "swd"):
                started = time.perf_counter()
                changed = decisions = 0
                maximum_error = 0.0
                totals = {}
                if family == "btc":
                    for rid in sorted(inputs["validation_references"][corpus]):
                        cache = (
                            (
                                Path("data/processed/guitarset-cqt-player")
                                if corpus == "guitarset"
                                else Path("data/processed/swd-btc")
                            )
                            if condition == "cqt"
                            else work
                        )
                        file = (
                            cache / (rid + ".npz")
                            if condition == "cqt"
                            else work / (corpus + "--btc--" + rid + ".npz")
                        )
                        with np.load(file, allow_pickle=False) as data:
                            x, times, labels = data["x"], data["times"], data["y"]
                        norm = inputs["normalization"]
                        logits = predict_frames(
                            model, ((x - norm["mean"]) / norm["std"]).astype(np.float32)
                        ).numpy()
                        with np.load(
                            io.BytesIO(
                                z.read(root + stem + "selected/" + corpus + "/" + rid + ".npz")
                            ),
                            allow_pickle=False,
                        ) as expected:
                            np.testing.assert_array_equal(times, expected["times"])
                            np.testing.assert_array_equal(labels, expected["reference"])
                            decisions += len(times)
                            changed += int((logits.argmax(0) != expected["btc_prediction"]).sum())
                            maximum_error = max(
                                maximum_error, float(np.abs(logits - expected["btc_logits"]).max())
                            )
                        reference = inputs["validation_references"][corpus][rid]
                        intervals, names = timeline(
                            reference["events"],
                            reference["duration"],
                            [r["value"] for r in reference["events"]],
                            "X",
                        )
                        predicted = np.column_stack(
                            (times, np.r_[times[1:], reference["duration"]])
                        )
                        scored = score_intervals(
                            intervals,
                            names,
                            predicted,
                            btc_symbols(torch.from_numpy(logits).argmax(0)),
                        )["metrics"]
                        for metric, values in scored.items():
                            entry = totals.setdefault(
                                metric,
                                dict(
                                    correct_seconds=0.0, eligible_seconds=0.0, excluded_seconds=0.0
                                ),
                            )
                            for key in entry:
                                entry[key] += values[key]
                else:
                    crops = get(stem + "selected/" + corpus + "/crops.json")
                    jobs = [
                        j for j in queue["jobs"] if j["family"] == family and j["corpus"] == corpus
                    ]
                    assert len(jobs) == len(crops)
                    for job in jobs:
                        path = work / (job["key"] + ".npy")
                        if condition == "cqt":
                            cache = Path(
                                "data/processed/ted-guitarset-b1"
                                if corpus == "guitarset"
                                else "data/processed/swd-ted"
                            )
                            spec = run["identity"]["plan"]["sources"][corpus]
                            index = get("inputs/" + spec["ted_cache"] + "/index.json")
                            assert read(cache / "index.json") == index
                            path = cache / "features.npy"
                        array = np.load(path, allow_pickle=False, mmap_mode="r")
                        if condition == "cqt":
                            array = array[job["row"]["feature"]]
                        x = torch.from_numpy(np.array(array, copy=True)).unsqueeze(0)
                        generated = greedy_tokens(
                            model, x, job["row"]["duration"], max_tokens=512, vocabulary_size=289
                        )
                        expected = next(
                            r
                            for r in crops
                            if r["recording"] == job["recording"]
                            and r["crop"] == job["row"]["crop"]
                        )
                        changed += int(
                            generated["tokens"] != expected["tokens"]
                            or generated["forced_stop"] != expected["forced_stop"]
                        )
                        decisions += 1
                measured["corpora"][corpus] = dict(
                    decisions=decisions,
                    changed_decisions=changed,
                    max_absolute_logit_error=maximum_error if family == "btc" else None,
                    elapsed_seconds=time.perf_counter() - started,
                )
                if family == "btc":
                    expected = get(stem + "metrics.json")["selected"][corpus]["metrics"]
                    scores = {
                        m: v["correct_seconds"] / v["eligible_seconds"] for m, v in totals.items()
                    }
                    measured["corpora"][corpus]["metrics"] = scores
                    measured["corpora"][corpus]["score_delta_points"] = {
                        m: 100 * (value - expected[m]["score"]) for m, value in scores.items()
                    }
                print(
                    "Replayed", condition, family, corpus, measured["corpora"][corpus], flush=True
                )
            measured["state_unchanged"] = before == state_digest(model.state_dict())
            assert measured["state_unchanged"]
            report["families"][condition + "/" + family] = measured
            del model

        if seed is not None:
            write_json(output, report)
            return report
        prior = read("reports/baselines/b2-mixture/checkpoint-replay.json")
        with zipfile.ZipFile("runs/imports/b2-fe-mixture-seed20261119-results.zip") as old:
            oroot = old.namelist()[0].split("/")[0] + "/"
            new_run = get("full/cqt/ted/train/run.json")
            old_run = json.loads(old.read(oroot + "full/ted/mixture/train/run.json"))
            assert new_run["artifact_sha256"]["best.pt"] == old_run["artifact_sha256"]["best.pt"]
            assert (
                get("full/cqt/ted/train/metrics.json")["selected_state_sha256"]
                == prior["families"]["ted"]["state_sha256"]
            )
            shared = [
                p for p in new_run["artifact_sha256"] if p.startswith(("selected/", "terminal/"))
            ]
            assert all(
                new_run["artifact_sha256"][p] == old_run["artifact_sha256"][p] for p in shared
            )
            report["cqt_event_reuse"] = dict(
                identical_selected_checkpoint=True,
                identical_selected_and_terminal_output_files=len(shared),
                prior_report_sha256=digest(
                    Path("reports/baselines/b2-mixture/checkpoint-replay.json")
                ),
                prior_corpora={
                    c: {k: v for k, v in r.items() if k != "metrics"}
                    for c, r in prior["families"]["ted"]["corpora"].items()
                },
            )
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "extract", "score"))
    parser.add_argument("--seed", type=int, choices=(20261120, 20261121))
    parser.add_argument("--work", type=Path, default=Path("runs/b4-frontend-review"))
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b4-cqt-chroma-fe-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b4-cqt-chroma-fe-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/frontend-comparison/checkpoint-replay.json"),
    )
    args = parser.parse_args()
    if args.phase == "prepare":
        print("Prepared", prepare(args.results, args.work), "NNLS validation probes")
    elif args.phase == "extract":
        extract(args.work)
    else:
        score(args.results, args.checkpoints, args.work, args.output, args.seed)
