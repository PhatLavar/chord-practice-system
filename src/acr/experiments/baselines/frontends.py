"""Paired CQT/NNLS-24 front ends, retaining the B2 optimization/evaluation protocol."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch

from acr.data import nnls
from acr.data.guitarset.cqt import digest, normalization
from acr.data.multicorpus import CORPORA, read, recording_roles, selected_ids
from acr.experiments.baselines import mixture
from acr.training import btc, ted


def load_plan(path):
    plan = read(path)
    if (
        plan["protocol"] != "b4-cqt-nnls24-guitarset-swd-v1"
        or plan["conditions"] != ["cqt", "chroma"]
        or plan["corpora"] != list(CORPORA)
        or plan["arm"] != "mixture"
        or plan["seed"] != 20261119
    ):
        raise ValueError("Expected the prespecified one-seed paired frontend screen")
    return plan


class ChromaEvents:
    def __init__(self, caches):
        self.caches = caches

    def __getitem__(self, key):
        corpus, index = key
        return np.load(self.caches[corpus] / (str(index) + ".npy"), allow_pickle=False)


class Frontend:
    def __init__(self, path, condition):
        self.path, self.plan = Path(path), load_plan(path)
        if condition not in self.plan["conditions"]:
            raise ValueError("Unknown frontend condition")
        self.condition = condition

    def base_plan(self):
        base = deepcopy(mixture.load_plan(self.plan["mixture_config"]))
        for corpus in CORPORA:
            for family in ("btc", "ted"):
                base["sources"][corpus][family + "_cache"] = (
                    Path(self.plan["native_cache_root"]) / corpus / family
                ).as_posix()
        return base

    def cache(self, corpus, family, smoke):
        return (
            Path(self.plan["chroma_cache_root"]) / ("smoke" if smoke else "full") / corpus / family
        )

    def configure(self, base, family, cfg, data, smoke):
        metadata = {}
        if self.condition == "chroma":
            tools = read(Path(self.plan["tools_root"]) / "tools.json")
            caches, fitted = {}, {}
            for corpus in CORPORA:
                native = Path(base["sources"][corpus][family + "_cache"])
                ids = selected_ids(recording_roles(corpus), smoke)
                cache = self.cache(corpus, family, smoke)
                metadata[corpus] = nnls.validate(
                    cache, nnls.identity(native, tools, family, corpus, ids)
                )
                caches[corpus] = cache
                if family == "btc":
                    for part in ("train", "validation"):
                        for rid, song in data[part][corpus].items():
                            with np.load(cache / (rid + ".npz"), allow_pickle=False) as arrays:
                                size = len(song["times"])
                                if not np.array_equal(
                                    arrays["times"][:size], song["times"]
                                ) or not np.array_equal(arrays["y"][:size], song["y"]):
                                    raise ValueError("Chroma changed frame timestamps/labels")
                                song["x"] = arrays["x"][:size].copy()
                            if part == "train":
                                fitted[corpus + "/" + rid] = song
            if family == "btc":
                stats = normalization(fitted, {rid: "train" for rid in fitted})
                for part in ("train", "validation"):
                    for songs in data[part].values():
                        for song in songs.values():
                            song["x"] = ((song["x"] - stats["mean"]) / stats["std"]).astype(
                                np.float32
                            )
                data["normalization"] = stats
                cfg["model"]["feature_size"] = 24
            else:
                data["features"] = ChromaEvents(caches)
                cfg["model"]["d_src_enc"] = 24
        cfg["frontend_condition"] = self.condition
        return (
            cfg,
            data,
            dict(
                plan=self.plan,
                condition=self.condition,
                plan_sha256=digest(self.path),
                chroma_metadata=metadata,
                model_config=cfg["model"],
            ),
        )

    def initialize(self, cfg, device, family):
        initializer = btc.initialize if family == "btc" else ted.initialize
        excluded = (
            ("model.self_attn_layers.embedding_proj.",)
            if family == "btc"
            else ("ln_src_enc.", "enc_emb.")
        )
        if self.condition == "cqt":
            model, optimizer = initializer(cfg, device)
            model.frontend_backbone_sha256 = backbone_hash(model, excluded)
            return model, optimizer
        native_cfg = deepcopy(cfg)
        key = "feature_size" if family == "btc" else "d_src_enc"
        native_cfg["model"][key] = 144
        native, _ = initializer(native_cfg, "cpu")
        model, optimizer = initializer(cfg, device)
        native_state, adapted = native.state_dict(), model.state_dict()
        # Same-shaped backbone/decoder tensors begin identically despite input RNG consumption.
        for name, value in native_state.items():
            if (
                not name.startswith(excluded)
                and name in adapted
                and value.shape == adapted[name].shape
            ):
                adapted[name].copy_(value)
        model.load_state_dict(adapted, strict=True)
        model.frontend_backbone_sha256 = backbone_hash(model, excluded)
        return model, optimizer


def backbone_hash(model, excluded):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(excluded):
            result.update(name.encode())
            result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def prepare(path, smoke=False):
    frontend = Frontend(path, "chroma")
    base = frontend.base_plan()
    tools = read(Path(frontend.plan["tools_root"]) / "tools.json")
    # Validate native caches, audio identities, splits and all crop/target inventories first.
    from acr.data.multicorpus import load_inputs

    for family in ("btc", "ted"):
        load_inputs(base, family, "mixture", smoke)
        for corpus in CORPORA:
            nnls.prepare(
                Path(base["sources"][corpus][family + "_cache"]),
                frontend.cache(corpus, family, smoke),
                tools,
                family,
                corpus,
                selected_ids(recording_roles(corpus), smoke),
            )


def run(path, condition, family, output, device, smoke, stage, profile=None):
    return mixture.run(
        path,
        family,
        "mixture",
        output,
        device,
        smoke,
        stage,
        profile,
        frontend=Frontend(path, condition),
    )


def compare(experiment, path, device, smoke=False):
    result = dict(protocol=load_plan(path), smoke=smoke, families={})
    for family in ("btc", "ted"):
        rows, histories, references = {}, {}, {}
        for condition in ("cqt", "chroma"):
            folder = experiment / condition / family
            for stage in ("profile", "train"):
                run(
                    path,
                    condition,
                    family,
                    folder / stage,
                    device,
                    smoke,
                    stage,
                    folder / "profile" if stage == "train" else None,
                )
            rows[condition] = read(folder / "train/metrics.json")
            histories[condition] = read(folder / "train/history.json")
            references[condition] = read(folder / "train/inputs.json")["validation_references"]
        initial = [read(experiment / c / family / "train/run.json") for c in ("cqt", "chroma")]
        if initial[0]["frontend_backbone_sha256"] != initial[1]["frontend_backbone_sha256"]:
            raise ValueError("Paired backbone/decoder initialization differs")
        if references["cqt"] != references["chroma"]:
            raise ValueError("Paired raw validation references differ")
        for native, chroma in zip(histories["cqt"], histories["chroma"], strict=True):
            for key in (
                "update",
                "learning_rate",
                "exposure",
                "sampled_sha256",
                "supervised_units",
            ):
                if native[key] != chroma[key]:
                    raise ValueError("Paired sampling/budget differs: " + key)
        deltas = {
            stage: {
                corpus: {
                    metric: 100
                    * (
                        rows["chroma"][stage][corpus]["metrics"][metric]["score"]
                        - rows["cqt"][stage][corpus]["metrics"][metric]["score"]
                    )
                    for metric in ("root", "majmin", "triads", "tetrads")
                }
                for corpus in CORPORA
            }
            for stage in ("selected", "terminal")
        }
        result["families"][family] = dict(conditions=rows, chroma_minus_cqt_points=deltas)
    return result


def export(experiment, path, destination):
    """Small review ZIP plus separately downloadable selected checkpoints."""
    destination = Path(destination)
    if destination.resolve().is_relative_to(experiment.resolve()):
        raise ValueError("Export ZIP must be outside the experiment directory")
    allowed = {
        "smoke",
        "full",
        "inputs",
        "smoke-summary.json",
        "full-summary.json",
        "export_manifest.json",
    }
    if {p.name for p in experiment.iterdir()} - allowed:
        raise ValueError("Unexpected files in frontend experiment")
    for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
        btc.write_json(
            experiment / (mode + "-summary.json"), compare(experiment / mode, path, device, smoke)
        )
    snapshot = experiment / "inputs"
    frontend = Frontend(path, "chroma")
    base = frontend.base_plan()
    paths = {
        path,
        Path(frontend.plan["mixture_config"]),
        *Path("src/acr").rglob("*.py"),
        Path("splits/guitarset-player-v1.csv"),
        Path("splits/swd-composition-v1.csv"),
        Path("requirements-audio.txt"),
        Path("requirements-eval.txt"),
        Path("src/acr/vendor/btc/LICENSE"),
        Path("src/acr/vendor/btc/UPSTREAM.json"),
        Path("src/acr/vendor/btc/UPSTREAM.md"),
        Path("reports/baselines/ted-source.json"),
        Path("docs/baselines/FRONTEND_COMPARISON_INSTRUCTION.md"),
        Path("docs/baselines/FRONTEND_COMPARISON_INSTRUCTION-VIE.md"),
    }
    for spec in base["sources"].values():
        for family in ("btc", "ted"):
            config = Path(spec[family + "_config"])
            paths.add(config)
            if family == "btc":
                paths.add(Path(read(config)["data_config"]))
            for name in ("metadata.json", "index.json", "references.json"):
                source = Path(spec[family + "_cache"]) / name
                if source.exists():
                    paths.add(source)
    for source in sorted(paths):
        target = snapshot / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()} != {
        p.as_posix() for p in paths
    }:
        raise ValueError("Unexpected files in frontend source snapshot")
    files = [
        p
        for p in sorted(experiment.rglob("*"))
        if p.is_file() and p.suffix != ".pt" and p.name != "export_manifest.json"
    ]
    if any(
        p.suffix not in {".json", ".csv", ".lab", ".npz", ".py", ".md", ".txt"}
        and p.name != "LICENSE"
        for p in files
    ):
        raise ValueError("Unexpected export type; source audio/features are excluded")
    btc.write_json(
        experiment / "export_manifest.json",
        {p.relative_to(experiment).as_posix(): digest(p) for p in files},
    )
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in files + [experiment / "export_manifest.json"]:
            archive.write(source, source.relative_to(experiment.parent))
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    checkpoints = sorted((experiment / "full").glob("*/*/train/best.pt"))
    if len(checkpoints) != 4:
        raise ValueError("Expected four selected checkpoints")
    with zipfile.ZipFile(weights, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in checkpoints:
            archive.write(source, source.relative_to(experiment.parent))
    for archive in (destination, weights):
        with zipfile.ZipFile(archive) as source:
            if source.testzip() is not None:
                raise ValueError("Frontend export CRC failed")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("configs/baselines/frontend-comparison.json")
    )
    parser.add_argument("--condition", choices=("cqt", "chroma"), required=True)
    parser.add_argument("--family", choices=("btc", "ted"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("profile", "train"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        args.plan,
        args.condition,
        args.family,
        args.output,
        args.device,
        args.smoke,
        args.stage,
        args.profile,
    )
