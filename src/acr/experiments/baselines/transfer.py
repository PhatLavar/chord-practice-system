"""Frozen GuitarSet/SWD cross-corpus inference with source-only BTC normalization."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np
import torch

from acr.data.guitarset.cqt import INVENTORY, digest, selected_records
from acr.data.guitarset.ted_cache import load_cache as load_guitar_events
from acr.data.swd_cache import load_cache as load_swd_events, selected_roles
from acr.evaluation.btc import evaluate as evaluate_frames
from acr.evaluation.ted import evaluate as evaluate_events
from acr.models.btc import BTCFrame, verify_vendor
from acr.models.ted import load_author
from acr.training.btc import finish, write_json
from acr.training.ted import state_hash

RECIPE = dict(
    sample_rate=22050, hop_length=2048, n_bins=144, bins_per_octave=24, fmin=32.70319566257483
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def roles(corpus):
    if corpus == "guitarset":
        return selected_records(0, folds_path=Path("splits/guitarset-player-v1.csv"))
    if corpus == "swd":
        return selected_roles(False)
    raise ValueError("Expected GuitarSet or SWD")


def frame_validation(cache, corpus):
    """Validate raw cache files; never fit or use the target corpus's scalar statistics."""
    meta = read(cache / "metadata.json")
    expected_roles = roles(corpus)
    if meta["recordings"] != expected_roles:
        raise ValueError("Frame cache partition IDs changed")
    if corpus == "guitarset":
        data, files = meta["config"], meta["cache_sha256"]
        if (
            meta["smoke"]
            or meta["folds_sha256"] != digest(Path(data["folds_path"]))
            or meta["source_sha256"] != read(INVENTORY)["source_sha256"]
        ):
            raise ValueError("GuitarSet frame source/fold changed")
    else:
        data, files = meta["identity"]["data"], meta["artifact_sha256"]
        if meta["status"] != "complete" or meta["identity"]["smoke"]:
            raise ValueError("Expected full SWD frame cache")
        for path, checksum in meta["identity"]["source_sha256_lf"].items():
            if (
                hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                != checksum
            ):
                raise ValueError("SWD frame source changed: " + path)
    if any(data[k] != v for k, v in RECIPE.items()):
        raise ValueError("Incompatible raw frame feature recipe")
    if {p.name for p in cache.iterdir()} != set(files) | {"metadata.json"}:
        raise ValueError("Frame cache inventory changed")
    for name, checksum in files.items():
        if digest(cache / name) != checksum:
            raise ValueError("Frame cache artifact changed: " + name)
    songs = {}
    for rid, part in expected_roles.items():
        if part == "validation":
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as arrays:
                songs[rid] = {key: arrays[key] for key in ("x", "y", "times")}
    refs = read(cache / "references.json")
    return songs, {rid: refs[rid] for rid in songs}, meta


def normalize_for_source(songs, stats):
    """Input raw log-CQT; apply only the frozen checkpoint's source-train mean/std."""
    if (
        stats["fit_partition"] != "train"
        or not math.isfinite(stats["mean"])
        or not math.isfinite(stats["std"])
        or stats["std"] <= 0
    ):
        raise ValueError("Invalid source normalization")
    return {
        rid: dict(song, x=((song["x"] - stats["mean"]) / stats["std"]).astype(np.float32))
        for rid, song in songs.items()
    }


def validation_audio(index, refs, corpus):
    """Expose all validation audio geometry and remove reference token context."""
    expected = {rid for rid, p in roles(corpus).items() if p == "validation"}
    rows = [
        {k: v for k, v in r.items() if k != "tokens"}
        for r in index
        if r["partition"] == "validation"
    ]
    if {r["recording"] for r in rows} != expected or any(r["feature"] is None for r in rows):
        raise ValueError("Incomplete native validation audio")
    if len(rows) != (100 if corpus == "guitarset" else 66):
        raise ValueError("Native validation crop roster changed")
    return rows, {rid: refs[rid] for rid in expected}


def frozen_model(spec, seed):
    archive = Path(spec["archive"])
    if digest(archive) != spec["archive_sha256"]:
        raise ValueError("Frozen checkpoint archive changed")
    with zipfile.ZipFile(archive) as z:
        root = spec["root"] + "/"
        run = json.loads(z.read(root + spec["stage"] + "/run.json"))
        metrics = json.loads(z.read(root + spec["stage"] + "/metrics.json"))
        metadata = json.loads(z.read(root + spec["metadata"]))
        cfg = run["identity"]["config"]
        if run["status"] != "complete" or run["identity"]["smoke"] or cfg["seed"] != seed:
            raise ValueError("Expected a complete frozen full-condition checkpoint")
        data = z.read(root + spec["stage"] + "/best.pt")
        if hashlib.sha256(data).hexdigest() != spec["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint changed")
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if spec["family"] == "btc":
        verify_vendor()
        model = BTCFrame(cfg["model"])
        train_ids = sorted(rid for rid, p in roles(spec["training_corpus"]).items() if p == "train")
        if metadata["normalization"]["train_ids"] != train_ids:
            raise ValueError("Checkpoint normalization uses wrong source partition")
    else:
        model = load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
            **cfg["model"]
        )
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    if "selected_state_sha256" in metrics and state_hash(model) != metrics["selected_state_sha256"]:
        raise ValueError("Selected model state hash differs")
    return model, cfg, metadata, metrics, run


def run(plan_path, output):
    if output.exists():
        raise FileExistsError("Use a fresh cross-corpus output; no selection or partial resume")
    plan = read(plan_path)
    if plan["protocol"] != "b2-frozen-transfer-v1" or plan["device"] != "cpu":
        raise ValueError("Expected the frozen CPU transfer protocol")
    torch.set_num_threads(4)
    output.mkdir(parents=True)
    write_json(output / "plan.json", plan)
    raw, references, frame_meta, native, models = {}, {}, {}, {}, {}
    for corpus, path in plan["frames"].items():
        raw[corpus], references[corpus], frame_meta[corpus] = frame_validation(Path(path), corpus)
    # All four checkpoints are frozen before any transfer score is inspected.
    for key, spec in plan["models"].items():
        models[key] = frozen_model(spec, plan["seed"])
    for family in ("btc", "ted"):
        configs = [
            value[1] for key, value in models.items() if plan["models"][key]["family"] == family
        ]
        if len(configs) != 2 or configs[0]["model"] != configs[1]["model"]:
            raise ValueError("Source models have different architectures")
        if family == "ted" and configs[0]["audio"] != configs[1]["audio"]:
            raise ValueError("Native event front ends differ")
    for corpus, path in plan["events"].items():
        cfg = models["E_" + corpus][1]
        loader = load_guitar_events if corpus == "guitarset" else load_swd_events
        x, index, refs, meta = loader(Path(path), cfg)
        rows, refs = validation_audio(index, refs, corpus)
        if refs != references[corpus]:
            raise ValueError("Frame/event raw reference pools differ")
        native[corpus] = (x, rows, refs, meta)
    result = dict(
        protocol=plan["protocol"],
        plan_sha256=digest(plan_path),
        runtime=dict(torch=torch.__version__, numpy=np.__version__),
        code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope=plan["policy"],
        cells={},
        checkpoint_states={},
        cache_metadata_sha256={
            kind: {c: digest(Path(p) / "metadata.json") for c, p in plan[kind].items()}
            for kind in ("frames", "events")
        },
    )
    for key, spec in plan["models"].items():
        model, cfg, meta, original, source_run = models[key]
        before = state_hash(model)
        result["checkpoint_states"][key] = dict(
            state_sha256=before,
            checkpoint_sha256=spec["checkpoint_sha256"],
            selected_epoch=original["best_epoch"],
            original_revision=source_run["identity"].get(
                "revision", source_run["identity"].get("git_revision")
            ),
            training_config=cfg,
            source_normalization=meta.get("normalization"),
        )
        for target in (
            spec["training_corpus"],
            "swd" if spec["training_corpus"] == "guitarset" else "guitarset",
        ):
            cell = key + "_to_" + target
            folder = output / cell
            folder.mkdir()
            started = time.perf_counter()
            if spec["family"] == "btc":
                songs = normalize_for_source(raw[target], meta["normalization"])
                metrics = evaluate_frames(model, songs, references[target], folder)
            else:
                x, rows, refs, _ = native[target]
                metrics = evaluate_events(model, x, rows, refs, "cpu", folder / "predictions")
            if before != state_hash(model):
                raise ValueError("Inference changed frozen model state")
            within = target == spec["training_corpus"]
            info = dict(
                model=key,
                training_corpus=spec["training_corpus"],
                evaluation_corpus=target,
                validation_recordings=len(references[target]),
                within_source=within,
                metrics=metrics,
                elapsed_seconds=time.perf_counter() - started,
                state_unchanged=True,
                normalization="exported source-train scalar" if spec["family"] == "btc" else "none",
            )
            if within:
                info["cpu_minus_original_gpu_score_points"] = {
                    k: 100 * (v["score"] - original["metrics"][k]["score"])
                    for k, v in metrics["metrics"].items()
                }
            write_json(folder / "metrics.json", info)
            result["cells"][cell] = info
            write_json(output / "matrix.json", result)
            print(
                cell, {k: round(v["score"], 6) for k, v in metrics["metrics"].items()}, flush=True
            )
        result["checkpoint_states"][key]["unchanged_after_both_evaluations"] = before == state_hash(
            model
        )
    write_json(output / "matrix.json", result)
    finish(
        output, dict(kind="cross-corpus-inference", identity=dict(plan_sha256=digest(plan_path)))
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/baselines/cross-corpus.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)
