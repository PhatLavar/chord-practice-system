"""Audit/rescore b11 or a b12 seed from its two ZIPs; never train or reselect."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

import numpy as np
import torch

from acr.data.multicorpus import CORPORA, read, recording_roles, selected_ids
from acr.experiments.baselines.frontends import Frontend
from acr.experiments.baselines.mixture import effective, learning_rate
from acr.training.btc import write_json
from verify_mixture import close, rescore, state_digest


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_members(archive):
    names = archive.namelist()
    assert len(names) == len(set(names))
    assert all(
        not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts and "\\" not in n
        for n in names
    )
    roots = {name.split("/")[0] for name in names}
    assert len(roots) == 1 and archive.testzip() is None
    return next(iter(roots)) + "/"


def verify(results, checkpoints, output, seed=None):
    torch.set_num_threads(4)
    plan_path = Path(
        "configs/baselines/frontend-comparison.json"
        if seed is None
        else "configs/baselines/frontend-repeats.json"
    )
    frontend = Frontend(plan_path, "cqt", seed)
    base = frontend.base_plan()
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        results_bytes=results.stat().st_size,
        checkpoints_bytes=checkpoints.stat().st_size,
        stages={},
        endpoints={},
        weights={},
        pairs={},
        controls={},
        audit_source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Independent exported decisions rescore and artifact/protocol audit; no training or reselection. Forward replay is separate evidence.",
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda name: json.loads(z.read(root + name))
        manifest = get("export_manifest.json")
        assert set(z.namelist()) == {root + n for n in manifest} | {root + "export_manifest.json"}
        for name, expected in manifest.items():
            assert hashlib.sha256(z.read(root + name)).hexdigest() == expected, name
        input_root = root
        if seed is not None:
            root += f"seed{seed}/"
            get = lambda name: json.loads(
                z.read((input_root if name.startswith("inputs/") else root) + name)
            )
        expected_weights = {
            root + f"full/{c}/{f}/train/best.pt" for c in ("cqt", "chroma") for f in ("btc", "ted")
        }
        all_weights = (
            expected_weights
            if seed is None
            else {
                input_root + f"seed{s}/full/{c}/{f}/train/best.pt"
                for s in (20261120, 20261121)
                for c in ("cqt", "chroma")
                for f in ("btc", "ted")
            }
        )
        assert set(weights.namelist()) == all_weights
        report.update(
            export_files=len(manifest),
            result_members=len(z.namelist()),
            checkpoint_members=len(weights.namelist()),
        )
        if seed is not None:
            prefix = f"seed{seed}/"
            manifest = {
                n.removeprefix(prefix): h
                for n, h in manifest.items()
                if n.startswith(prefix) or n.startswith("inputs/")
            }
        revision = get("full/cqt/btc/train/run.json")["identity"]["revision"]
        packed = subprocess.check_output(["git", "archive", revision, "src/acr"])
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            sources = {
                r.name: hashlib.sha256(
                    archive.extractfile(r).read().replace(b"\r\n", b"\n")
                ).hexdigest()
                for r in archive
                if r.isfile() and r.name.endswith(".py")
            }
        assert all(
            hashlib.sha256(z.read(input_root + "inputs/" + p).replace(b"\r\n", b"\n")).hexdigest()
            == h
            for p, h in sources.items()
        )
        assert get("inputs/" + plan_path.as_posix()) == read(plan_path)
        if seed is not None:
            assert get("inputs/" + frontend.plan["frontend_config"]) == read(
                frontend.plan["frontend_config"]
            )
        report.update(revision=revision, source_files=len(sources))
        cache_hashes = {
            c: {
                f: manifest["inputs/" + base["sources"][c][f + "_cache"] + "/metadata.json"]
                for f in ("btc", "ted")
            }
            for c in CORPORA
        }
        omitted = []

        for mode, smoke in (("smoke", True), ("full", False)):
            summary = get(mode + "-summary.json")
            assert summary["protocol"] == frontend.plan and summary["smoke"] == smoke
            for family in ("btc", "ted"):
                paired = {}
                for condition in ("cqt", "chroma"):
                    stem = f"{mode}/{condition}/{family}/"
                    records = [get(stem + stage + "/run.json") for stage in ("profile", "train")]
                    identity = records[0]["identity"]
                    assert identity == records[1]["identity"]
                    assert (
                        identity["plan"] == base
                        and identity["family"] == family
                        and identity["arm"] == "mixture"
                    )
                    cfg, settings = effective(base, family, "mixture", smoke)
                    assert identity["effective"] == settings and identity["smoke"] == smoke
                    assert (
                        identity["revision"] == revision and identity["source_sha256_lf"] == sources
                    )
                    assert identity["device"]["type"] == ("cpu" if smoke else "cuda")
                    assert identity["cache_metadata_sha256"] == cache_hashes
                    for name, value in identity["input_sha256"].items():
                        assert (
                            hashlib.sha256(z.read(input_root + "inputs/" + name)).hexdigest()
                            == value
                        )
                    declared = identity["frontend"]
                    assert declared["plan"] == frontend.plan and declared["condition"] == condition
                    assert declared["plan_sha256"] == manifest["inputs/" + plan_path.as_posix()]
                    width_key = "feature_size" if family == "btc" else "d_src_enc"
                    if condition == "chroma":
                        cfg["model"][width_key] = 24
                    assert declared["model_config"] == cfg["model"]
                    assert records[0]["initial_state_sha256"] == records[1]["initial_state_sha256"]
                    assert (
                        records[0]["frontend_backbone_sha256"]
                        == records[1]["frontend_backbone_sha256"]
                    )
                    assert (
                        records[1]["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                    )

                    inputs = get(stem + "train/inputs.json")
                    assert inputs == get(stem + "profile/inputs.json")
                    train_ids = {
                        c + "/" + rid
                        for c in CORPORA
                        for rid in selected_ids(recording_roles(c), smoke)
                        if recording_roles(c)[rid] == "train"
                    }
                    for corpus in CORPORA:
                        native = base["sources"][corpus][family + "_cache"]
                        assert inputs["metadata"][corpus] == get(
                            "inputs/" + native + "/metadata.json"
                        )
                        refs = get("inputs/" + native + "/references.json")
                        selected = {
                            rid
                            for rid in selected_ids(recording_roles(corpus), smoke)
                            if recording_roles(corpus)[rid] == "validation"
                        }
                        assert set(inputs["validation_references"][corpus]) == selected
                        if not smoke:
                            assert inputs["validation_references"][corpus] == {
                                rid: refs[rid] for rid in selected
                            }
                        if condition == "chroma":
                            cm = declared["chroma_metadata"][corpus]
                            assert (
                                cm["status"] == "complete"
                                and cm["identity"]["native_metadata_sha256"]
                                == cache_hashes[corpus][family]
                            )
                            assert set(cm["identity"]["ids"]) == selected_ids(
                                recording_roles(corpus), smoke
                            )
                            assert (
                                cm["identity"]["family"] == family
                                and cm["identity"]["corpus"] == corpus
                            )
                            assert (
                                cm["identity"]["source_sha256_lf"]
                                == sources["src/acr/data/nnls.py"]
                            )
                            assert 0 <= cm["maximum_alignment_seconds"] <= 2048 / 44100 + 1e-8
                    if family == "btc":
                        norm = inputs["normalization"]
                        assert (
                            norm["fit_partition"] == "train" and set(norm["train_ids"]) == train_ids
                        )
                        assert norm["std"] > 0 and np.isfinite(norm["mean"] + norm["std"])
                    else:
                        assert inputs["normalization"] is None

                    for stage, record in zip(("profile", "train"), records):
                        prefix = stem + stage + "/"
                        assert record["status"] == "complete" and record["kind"] == stage
                        inventory = {n[len(prefix) :] for n in manifest if n.startswith(prefix)}
                        expected = {
                            p for p in record["artifact_sha256"] if not p.endswith(".pt")
                        } | {"run.json"}
                        assert inventory == expected
                        for name, value in record["artifact_sha256"].items():
                            if name.endswith(".pt"):
                                full_name = root + prefix + name
                                if full_name in expected_weights:
                                    assert (
                                        hashlib.sha256(weights.read(full_name)).hexdigest() == value
                                    )
                                else:
                                    omitted.append(prefix + name)
                            else:
                                assert manifest[prefix + name] == value
                        report["stages"][mode + "/" + condition + "/" + family + "/" + stage] = (
                            dict(
                                artifacts=len(record["artifact_sha256"]),
                                elapsed_seconds=record["elapsed_seconds"],
                                peak_cuda_bytes=record["peak_cuda_bytes"],
                                parameter_count=record["parameter_count"],
                            )
                        )
                    metrics = get(stem + "train/metrics.json")
                    assert metrics == summary["families"][family]["conditions"][condition]
                    history = get(stem + "train/history.json")
                    assert [r["update"] for r in history] == list(
                        range(
                            settings["check_every"],
                            settings["updates"] + 1,
                            settings["check_every"],
                        )
                    )
                    best, best_update = None, 0
                    for row in history:
                        close(
                            row["learning_rate"],
                            learning_rate(
                                cfg["training"]["learning_rate"],
                                row["update"],
                                settings["base_updates"],
                            ),
                        )
                        close(row["selection"], np.mean(list(row["per_corpus_selection"].values())))
                        improves = best is None or (
                            row["selection"] > best if family == "btc" else row["selection"] < best
                        )
                        if improves:
                            best, best_update = row["selection"], row["update"]
                        assert row["selected"] == improves and row["best_update"] == best_update
                        for corpus in CORPORA:
                            assert (
                                row["exposure"][corpus]["examples"]
                                == row["update"] * settings["global_batch"] // 2
                            )
                    assert (
                        metrics["total_updates"] == settings["updates"]
                        and metrics["selected_update"] == best_update
                    )
                    close(metrics["selected_value"], best)
                    assert metrics["selected_state_sha256"] == next(
                        r["state_sha256"] for r in history if r["update"] == best_update
                    )
                    assert (
                        metrics["terminal_state_sha256"]
                        == records[1]["terminal_state_sha256"]
                        == history[-1]["state_sha256"]
                    )
                    paired[condition] = dict(
                        inputs=inputs, history=history, record=records[1], metrics=metrics
                    )

                    if not smoke:
                        weight = root + stem + "train/best.pt"
                        saved = torch.load(
                            io.BytesIO(weights.read(weight)), map_location="cpu", weights_only=True
                        )
                        assert saved["update"] == best_update
                        close(saved["selection"], best)
                        assert state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                        key = (
                            "model.self_attn_layers.embedding_proj.weight"
                            if family == "btc"
                            else "enc_emb.weight"
                        )
                        assert saved["state_dict"][key].shape[1] == (
                            144 if condition == "cqt" else 24
                        )
                        report["weights"][condition + "/" + family] = dict(
                            update=best_update,
                            state_sha256=metrics["selected_state_sha256"],
                            sha256=hashlib.sha256(weights.read(weight)).hexdigest(),
                            input_width=saved["state_dict"][key].shape[1],
                        )
                    for stage in ("selected", "terminal"):
                        for corpus in CORPORA:
                            name = f"{mode}/{condition}/{family}/{stage}/{corpus}"
                            measured = rescore(
                                z,
                                root + stem + "train/" + stage + "/" + corpus + "/",
                                family,
                                inputs["validation_references"][corpus],
                                metrics[stage][corpus],
                            )
                            measured.pop("per_song")
                            report["endpoints"][name] = measured
                    print(
                        "Verified",
                        mode,
                        condition,
                        family,
                        "selected update",
                        best_update,
                        flush=True,
                    )

                assert (
                    paired["cqt"]["inputs"]["validation_references"]
                    == paired["chroma"]["inputs"]["validation_references"]
                )
                assert (
                    paired["cqt"]["record"]["frontend_backbone_sha256"]
                    == paired["chroma"]["record"]["frontend_backbone_sha256"]
                )
                for a, b in zip(paired["cqt"]["history"], paired["chroma"]["history"], strict=True):
                    assert all(
                        a[k] == b[k]
                        for k in (
                            "update",
                            "learning_rate",
                            "exposure",
                            "sampled_sha256",
                            "supervised_units",
                        )
                    )
                if family == "btc":
                    assert (
                        paired["cqt"]["inputs"]["normalization"]["values"]
                        == 6 * paired["chroma"]["inputs"]["normalization"]["values"]
                    )
                for stage in ("selected", "terminal"):
                    for corpus in CORPORA:
                        for metric in ("root", "majmin", "triads", "tetrads"):
                            a = report["endpoints"][f"{mode}/cqt/{family}/{stage}/{corpus}"][
                                "metrics"
                            ][metric]["score"]
                            b = report["endpoints"][f"{mode}/chroma/{family}/{stage}/{corpus}"][
                                "metrics"
                            ][metric]["score"]
                            close(
                                100 * (b - a),
                                summary["families"][family]["chroma_minus_cqt_points"][stage][
                                    corpus
                                ][metric],
                            )
                report["pairs"][mode + "/" + family] = dict(
                    common_backbone_initialization=True,
                    identical_sampling_exposure_and_learning_rates=True,
                    identical_references=True,
                )

        report["intentionally_omitted_checkpoints"] = omitted
        report["full_summary"] = get("full-summary.json")
        report["status"] = "passed"
        report["independent_scoring"] = (
            "32 endpoints: smoke/full x CQT/chroma x F/E x selected/terminal x GuitarSet/SWD"
        )
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(20261120, 20261121))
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
        default=Path("reports/baselines/frontend-comparison/result-verification.json"),
    )
    args = parser.parse_args()
    verify(args.results, args.checkpoints, args.output, args.seed)
