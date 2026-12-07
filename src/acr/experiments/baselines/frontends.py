"""Paired CQT/NNLS-24 front ends, retaining the B2 optimization/evaluation protocol."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import statistics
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
    if plan["protocol"] == "b4-cqt-nnls24-paired-seeds-v1":
        if set(plan) != {"protocol", "frontend_config", "seeds", "historical_report"}:
            raise ValueError("Repeat plan may only declare seeds and historical provenance")
        seeds = plan["seeds"]
        if seeds != [20261120, 20261121] or any(type(seed) is not int for seed in seeds):
            raise ValueError("Expected the two prespecified additional paired seeds")
        base = load_plan(plan["frontend_config"])
        return dict(
            base,
            **{
                **plan,
                "seed": seeds[0],
                "scope": "Two additional paired seeds; unchanged b11 recipe, shared caches. "
                "Historical 20261119 is separate; no new corpus or student.",
            },
        )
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
    def __init__(self, path, condition, seed=None):
        self.path, self.plan = Path(path), load_plan(path)
        if seed is not None:
            if type(seed) is not int or seed not in self.plan.get("seeds", [self.plan["seed"]]):
                raise ValueError("Seed is outside the declared frontend plan")
            self.plan["seed"] = seed
        if condition not in self.plan["conditions"]:
            raise ValueError("Unknown frontend condition")
        self.condition = condition

    def base_plan(self):
        base = deepcopy(mixture.load_plan(self.plan["mixture_config"]))
        base["seed"] = self.plan["seed"]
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

    def load_inputs(self, base, family, arm, smoke):
        from acr.data.multicorpus import load_inputs

        return load_inputs(base, family, arm, smoke)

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


def run(path, condition, family, output, device, smoke, stage, profile=None, seed=None):
    return mixture.run(
        path,
        family,
        "mixture",
        output,
        device,
        smoke,
        stage,
        profile,
        frontend=Frontend(path, condition, seed),
    )


def compare(experiment, path, device, smoke=False, seed=None):
    result = dict(protocol=Frontend(path, "cqt", seed).plan, smoke=smoke, families={})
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
                    seed,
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


def summarize_repeats(pairs):
    """Paired seed statistics in percentage points; smoke is never an accuracy result."""
    seeds = [pair["protocol"]["seed"] for pair in pairs]
    if seeds != [20261120, 20261121] or any(pair["smoke"] for pair in pairs):
        raise ValueError("Expected both full additional seed pairs in plan order")

    def stats(values):
        if not np.isfinite(values).all() or any(abs(value) > 100 for value in values):
            raise ValueError("Expected finite percentage points")
        return dict(
            values=values, mean=statistics.mean(values), sample_std=statistics.stdev(values)
        )

    families = {}
    for family in ("btc", "ted"):
        stages = {}
        for stage in ("selected", "terminal"):
            corpora = {}
            for corpus in (*CORPORA, "equal_corpus_mean"):
                metrics = {}
                for metric in ("root", "majmin", "triads", "tetrads"):
                    values = {}
                    for condition in ("cqt", "chroma"):
                        values[condition] = [
                            statistics.mean(
                                100
                                * pair["families"][family]["conditions"][condition][stage][c][
                                    "metrics"
                                ][metric]["score"]
                                for c in (CORPORA if corpus == "equal_corpus_mean" else (corpus,))
                            )
                            for pair in pairs
                        ]
                    deltas = [b - a for a, b in zip(values["cqt"], values["chroma"], strict=True)]
                    metrics[metric] = dict(
                        **{condition: stats(v) for condition, v in values.items()},
                        chroma_minus_cqt=stats(deltas),
                        positive_seeds=sum(value > 0 for value in deltas),
                    )
                corpora[corpus] = metrics
            stages[stage] = corpora
        families[family] = stages
    return dict(
        seeds=seeds,
        n=len(seeds),
        score_units="percent",
        delta_units="percentage points",
        families=families,
        scope="Two fresh paired seeds only; historical 20261119 is reported separately. "
        "Reused development splits; descriptive seed spread, no significance or non-inferiority claim.",
    )


def compare_repeats(experiment, path, device, smoke=False):
    seeds = load_plan(path)["seeds"]
    pairs = []
    for seed in seeds:
        root = experiment / ("seed" + str(seed)) / ("smoke" if smoke else "full")
        pairs.append(compare(root, path, device, smoke, seed))
    for family in ("btc", "ted"):
        identities, hashes = [], []
        for seed in seeds:
            root = experiment / ("seed" + str(seed)) / ("smoke" if smoke else "full")
            record = read(root / "cqt" / family / "train/run.json")
            identity = deepcopy(record["identity"])
            identity["plan"].pop("seed")
            identity["frontend"]["plan"].pop("seed")
            identities.append(identity)
            hashes.append(record["frontend_backbone_sha256"])
        if identities[0] != identities[1] or hashes[0] == hashes[1]:
            raise ValueError("Repeat inputs/runtime differ, or seeds did not change initialization")
    return pairs if smoke else summarize_repeats(pairs)


def export(experiment, path, destination):
    """Small review ZIP plus separately downloadable selected checkpoints."""
    destination = Path(destination)
    if destination.resolve().is_relative_to(experiment.resolve()):
        raise ValueError("Export ZIP must be outside the experiment directory")
    plan = load_plan(path)
    seeds = plan.get("seeds", [None])
    repeated = "seeds" in plan
    allowed = {
        "smoke",
        "full",
        "inputs",
        "smoke-summary.json",
        "full-summary.json",
        "export_manifest.json",
    }
    if repeated:
        allowed = {"seed" + str(seed) for seed in seeds} | {"inputs", "export_manifest.json"}
    if {p.name for p in experiment.iterdir()} - allowed:
        raise ValueError("Unexpected files in frontend experiment")
    for seed in seeds:
        root = experiment / ("seed" + str(seed)) if repeated else experiment
        if {p.name for p in root.iterdir()} - {
            "smoke",
            "full",
            "smoke-summary.json",
            "full-summary.json",
            "inputs",
            "export_manifest.json",
        }:
            raise ValueError("Unexpected files in seed experiment")
        for mode, device, smoke in (("smoke", "cpu", True), ("full", "cuda", False)):
            summary = compare(root / mode, path, device, smoke, seed)
            btc.write_json(root / (mode + "-summary.json"), summary)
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
    if repeated:
        paths.update(
            {
                Path(plan["frontend_config"]),
                Path(plan["historical_report"]),
                Path("docs/baselines/FRONTEND_REPEAT_INSTRUCTION.md"),
                Path("docs/baselines/FRONTEND_REPEAT_INSTRUCTION-VIE.md"),
            }
        )
        repeat_summary = compare_repeats(experiment, path, "cuda")
        compare_repeats(experiment, path, "cpu", smoke=True)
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
    if repeated:
        btc.write_json(snapshot / "repeat-summary.json", repeat_summary)
    expected_snapshot = {p.as_posix() for p in paths}
    if repeated:
        expected_snapshot.add("repeat-summary.json")
    if {
        p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()
    } != expected_snapshot:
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
    checkpoints = sorted(
        p
        for seed in seeds
        for p in ((experiment / ("seed" + str(seed)) if repeated else experiment) / "full").glob(
            "*/*/train/best.pt"
        )
    )
    if len(checkpoints) != 4 * len(seeds):
        raise ValueError("Expected four selected checkpoints per seed")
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
    parser.add_argument("--seed", type=int)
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
        args.seed,
    )
