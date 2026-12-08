"""Verify B20 archives, replay source draws and rescore decisions without training."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
import zipfile

import mir_eval
import numpy as np
import torch

from acr.data import chroma
from acr.data.swd_cache import reference_prefix
from acr.evaluation.agreement import continuous, read_lab
from acr.evaluation.guitarset import timeline
from acr.experiments.baselines import encoder_warmup as warmup, mixture
from acr.training.btc import write_json
from verify_billboard_mixture import rescore
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest


def history_check(rows, train, settings, seed, frame_prefix=False, prefix=False):
    """Reconstruct the actual draw stream, unit counts, quota and earliest CE minimum."""
    sampler = mixture.SourceSampler(
        {c: len(train[c]) for c in chroma.CORPORA},
        list(chroma.CORPORA),
        seed,
        dict(guitarset=1, swd=1, billboard=2),
    )
    counts = {c: dict(examples=0, supervised_units=0, unique_examples=0) for c in train}
    seen = {c: set() for c in train}
    stream = hashlib.sha256()
    every = 100 if prefix else settings["check_every"]
    updates = sorted(set(range(every, settings["updates"] + 1, every)) | {settings["updates"]})
    assert [r["update"] for r in rows] == updates
    by_step = {r["update"]: r for r in rows}
    units = best_step = 0
    best = None
    for step in range(1, settings["updates"] + 1):
        draws = sampler.draw(settings["global_batch"])
        stream.update(json.dumps(draws, separators=(",", ":")).encode())
        for corpus, i in draws:
            row = train[corpus][i]
            assert row["partition"] == "train" and row["feature_coverage"]
            # Strict eligible crops cover their 0.1-s grid; the right endpoint is context.
            n = (
                int((np.arange(257) / 10 < row["duration"] - 1e-9).sum())
                if frame_prefix
                else len(row["tokens"]) - 1
            )
            units += n
            counts[corpus]["examples"] += 1
            counts[corpus]["supervised_units"] += n
            seen[corpus].add(i)
            counts[corpus]["unique_examples"] = len(seen[corpus])
        if step not in by_step:
            continue
        row = by_step[step]
        assert row["sampled_sha256"] == stream.hexdigest()
        assert row["supervised_units"] == units
        units = 0
        loss = row["loss" if prefix else "training_loss"]
        assert math.isfinite(loss) and loss >= 0
        if prefix:
            assert row["exposure"] == {c: v["examples"] for c, v in counts.items()}
            assert row["units"] == ("frames" if frame_prefix else "tokens")
        else:
            assert row["exposure"] == counts
            close(row["learning_rate"], mixture.learning_rate(1e-5, step, settings["base_updates"]))
            assert set(row["per_corpus_selection"]) == {"billboard"}
            close(row["selection"], row["per_corpus_selection"]["billboard"])
            assert math.isfinite(row["selection"]) and row["selection"] >= 0
            improved = best is None or row["selection"] < best
            if improved:
                best, best_step = row["selection"], step
            assert row["selected"] == improved and row["best_update"] == best_step
    return dict(
        exposure=counts,
        sampled_sha256=stream.hexdigest(),
        selected_update=best_step,
        selected_value=best,
    )


def boundary_check(archive, prefix, references, tolerance):
    """Use independent maximum-cardinality matching, rather than B20's greedy loop."""
    reference = predicted = matched = 0
    no_chord_seconds = 0.0
    for rid, ref in references.items():
        ri, rl = timeline(ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X")
        ri, _ = continuous(ri, rl, ref["duration"])
        pi, pl = read_lab(archive.read(prefix + rid + ".lab"))
        pi, pl = continuous(pi, pl, ref["duration"])
        reference += len(ri) - 1
        predicted += len(pi) - 1
        matched += len(mir_eval.util.match_events(ri[1:, 0], pi[1:, 0], tolerance))
        no_chord_seconds += sum(float(b - a) for (a, b), label in zip(pi, pl) if label == "N")
    return dict(
        reference=reference,
        predicted=predicted,
        matched=matched,
        precision=matched / predicted if predicted else None,
        recall=matched / reference if reference else None,
        f1=2 * matched / (reference + predicted) if reference + predicted else None,
        predicted_N_seconds=no_chord_seconds,
    )


def screen_check(deltas, boundary_delta, screen):
    return dict(
        billboard_gain=deltas["billboard"] >= screen["billboard_tetrads_gain_points"],
        guitarset_transfer=deltas["guitarset"] >= -screen["maximum_transfer_drop_points"],
        swd_transfer=deltas["swd"] >= -screen["maximum_transfer_drop_points"],
        billboard_timing=boundary_delta >= -screen["maximum_billboard_boundary_f1_drop_points"],
    )


def verify(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve completed verification; choose a fresh output")
    torch.set_num_threads(4)
    plan = warmup.load_plan(warmup.PLAN)
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        endpoints={},
        boundaries={},
        weights={},
        comparisons={},
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Archive/source/config/cache/sampling/selection/checkpoint audit and independent full-timeline token reconstruction/rescore. No training, reselection or numerical model-forward replay. Prefix and terminal weight files are omitted by the export; their recorded state chain is checked but cannot independently replay those weights.",
    )
    with zipfile.ZipFile(results) as archive, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(archive)
        assert safe_members(weights) == root
        get = lambda name: json.loads(archive.read(root + name))
        manifest = get("export_manifest.json")
        assert set(archive.namelist()) == {root + p for p in manifest} | {
            root + "export_manifest.json"
        }
        for path, expected in manifest.items():
            assert hashlib.sha256(archive.read(root + path)).hexdigest() == expected, path
        assert set(weights.namelist()) == {
            root + f"full/{c}/train/best.pt" for c in warmup.CONDITIONS
        }
        revision = get("full/sequence_prefix/train/run.json")["identity"]["revision"]
        with tarfile.open(
            fileobj=io.BytesIO(subprocess.check_output(["git", "archive", revision]))
        ) as source:
            pinned = {
                m.name: source.extractfile(m).read().replace(b"\r\n", b"\n")
                for m in source
                if m.isfile()
            }
        code = {
            p: hashlib.sha256(b).hexdigest()
            for p, b in pinned.items()
            if p.startswith("src/acr/") and p.endswith(".py")
        }
        for path in manifest:
            if path.startswith("inputs/") and path.removeprefix("inputs/") in pinned:
                assert (
                    archive.read(root + path).replace(b"\r\n", b"\n")
                    == pinned[path.removeprefix("inputs/")]
                ), path
        assert get("inputs/" + warmup.PLAN.as_posix()) == plan
        report.update(
            revision=revision,
            result_members=len(manifest) + 1,
            checkpoint_members=2,
            source_files=len(code),
        )
        for mode, smoke in (("smoke", True), ("full", False)):
            study = warmup.Study(warmup.PLAN, "sequence_prefix", smoke)
            base = study.base_plan()
            for spec in base["sources"].values():
                for family in ("btc", "ted"):
                    spec[family + "_cache"] = Path(spec[family + "_cache"]).as_posix()
            cfg, settings = mixture.effective(base, "ted", "billboard", smoke)
            summary = get(mode + "/comparison.json")
            assert summary["plan"] == plan and summary["smoke"] == smoke
            banks = {}
            for corpus in chroma.CORPORA:
                cache = base["sources"][corpus]["ted_cache"]
                metadata = get("inputs/" + cache + "/metadata.json")
                assert metadata["status"] == "complete"
                assert metadata["identity"]["roles"] == chroma.roster(corpus, smoke)
                assert metadata["identity"]["sources"] == chroma.source_hashes(corpus)
                for path, expected in metadata["identity"]["source_sha256_lf"].items():
                    assert (
                        hashlib.sha256(
                            archive.read(root + "inputs/" + path).replace(b"\r\n", b"\n")
                        ).hexdigest()
                        == expected
                    )
                for name in ("references.json", "index.json", "audio.json"):
                    assert (
                        manifest["inputs/" + cache + "/" + name]
                        == metadata["artifact_sha256"][name]
                    )
                references = {
                    rid: ref
                    for rid, ref in get("inputs/" + cache + "/references.json").items()
                    if metadata["identity"]["roles"][rid] == "validation"
                }
                if smoke:
                    references = {
                        rid: reference_prefix(ref, min(ref["duration"], 25.6))
                        for rid, ref in references.items()
                    }
                index = get("inputs/" + cache + "/index.json")
                banks[corpus] = dict(
                    metadata=metadata,
                    references=references,
                    train=[
                        r for r in index if r["partition"] == "train" and r["tokens"] is not None
                    ],
                    validation=[
                        r
                        for r in index
                        if r["partition"] == "validation" and (not smoke or r["crop"] == 0)
                    ],
                )
            pairs = []
            for condition in warmup.CONDITIONS:
                stem = f"{mode}/{condition}/"
                records = {s: get(stem + s + "/run.json") for s in ("prefix", "profile", "train")}
                prefix, profile, trained = (records[s] for s in ("prefix", "profile", "train"))
                assert profile["identity"] == trained["identity"]
                assert prefix["identity"]["condition"] == condition
                assert prefix["identity"]["model_config"] == dict(cfg["model"], d_src_enc=24)
                assert (
                    trained["initial_state_sha256"]
                    == profile["initial_state_sha256"]
                    == prefix["terminal_state_sha256"]
                )
                assert prefix["initial_encoder_sha256"] != prefix["terminal_encoder_sha256"]
                if condition == "frame_prefix":
                    assert (
                        prefix["initial_nonencoder_sha256"] == prefix["terminal_nonencoder_sha256"]
                    )
                for stage, record in records.items():
                    identity = record["identity"]
                    assert record["status"] == "complete" and record["kind"] == stage
                    assert identity["revision"] == revision and identity["source_sha256_lf"] == code
                    assert (
                        identity["plan"] == base
                        and identity["family"] == "ted"
                        and identity["arm"] == "billboard"
                    )
                    assert identity["smoke"] == smoke and identity["device"]["type"] == (
                        "cpu" if smoke else "cuda"
                    )
                    expected = warmup.prefix_settings(study) if stage == "prefix" else settings
                    assert identity["effective"] == expected
                    for path, expected in identity["input_sha256"].items():
                        assert manifest["inputs/" + path] == expected
                    for corpus in chroma.CORPORA:
                        cache = base["sources"][corpus]["ted_cache"]
                        assert identity["cache_metadata_sha256"][corpus] == {
                            f: manifest["inputs/" + cache + "/metadata.json"]
                            for f in ("btc", "ted")
                        }
                    where = stem + stage + "/"
                    assert {p.removeprefix(where) for p in manifest if p.startswith(where)} == {
                        p for p in record["artifact_sha256"] if not p.endswith(".pt")
                    } | {"run.json"}
                    for path, expected in record["artifact_sha256"].items():
                        if not path.endswith(".pt"):
                            assert manifest[where + path] == expected
                    report["stages"][stem + stage] = {
                        k: record[k] for k in ("elapsed_seconds", "peak_cuda_bytes")
                    }
                frontend = trained["identity"]["frontend"]
                assert frontend["condition"] == condition and frontend["warmup"] == plan
                assert frontend["model_config"] == dict(cfg["model"], d_src_enc=24)
                assert frontend["selection_sources"] == ["billboard"]
                assert (
                    frontend["warmup_plan_sha256"]
                    == prefix["identity"]["warmup_plan_sha256"]
                    == manifest["inputs/" + warmup.PLAN.as_posix()]
                )
                assert frontend["prefix_run_sha256"] == manifest[stem + "prefix/run.json"]
                assert frontend["prefix_state_sha256"] == prefix["terminal_state_sha256"]
                assert trained["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                inputs = get(stem + "train/inputs.json")
                assert (
                    inputs == get(stem + "profile/inputs.json") and inputs["normalization"] is None
                )
                for corpus, bank in banks.items():
                    assert inputs["metadata"][corpus] == bank["metadata"]
                    assert inputs["validation_references"][corpus] == bank["references"]
                    assert prefix["identity"]["train_roster"][corpus] == [
                        [r["recording"], r["crop"]] for r in bank["train"]
                    ]
                train_rows = {c: bank["train"] for c, bank in banks.items()}
                prefix_draws = history_check(
                    get(stem + "prefix/history.json"),
                    train_rows,
                    warmup.prefix_settings(study),
                    plan["seed"],
                    condition == "frame_prefix",
                    True,
                )
                assert prefix["sampled_sha256"] == prefix_draws["sampled_sha256"]
                assert prefix["exposure"] == {
                    c: v["examples"] for c, v in prefix_draws["exposure"].items()
                }
                history = get(stem + "train/history.json")
                draws = history_check(history, train_rows, settings, plan["seed"])
                metrics = get(stem + "train/metrics.json")
                assert metrics == summary["conditions"][condition]
                assert (
                    metrics["selected_update"] == draws["selected_update"]
                    and metrics["exposure"] == draws["exposure"]
                )
                assert metrics["total_updates"] == settings["updates"]
                close(metrics["selected_value"], draws["selected_value"])
                assert (
                    metrics["terminal_state_sha256"]
                    == trained["terminal_state_sha256"]
                    == history[-1]["state_sha256"]
                )
                selected = next(r for r in history if r["update"] == draws["selected_update"])
                assert selected["state_sha256"] == metrics["selected_state_sha256"]
                if not smoke:
                    payload = weights.read(root + stem + "train/best.pt")
                    assert (
                        hashlib.sha256(payload).hexdigest() == trained["artifact_sha256"]["best.pt"]
                    )
                    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    assert saved["update"] == draws["selected_update"]
                    assert state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                    close(saved["selection"], draws["selected_value"])
                    report["weights"][condition] = dict(
                        checkpoint_sha256=trained["artifact_sha256"]["best.pt"],
                        state_sha256=metrics["selected_state_sha256"],
                        selected_update=draws["selected_update"],
                    )
                for endpoint in ("selected", "terminal"):
                    for corpus, bank in banks.items():
                        key = stem + endpoint + "/" + corpus
                        where = root + stem + f"train/{endpoint}/{corpus}/"
                        report["endpoints"][key] = rescore(
                            archive,
                            where,
                            "ted",
                            bank["references"],
                            metrics[endpoint][corpus],
                            bank["validation"],
                        )
                        report["boundaries"][key] = boundary_check(
                            archive,
                            where,
                            bank["references"],
                            plan["screen"]["boundary_tolerance_seconds"],
                        )
                for key, value in summary["boundaries"][condition].items():
                    close(report["boundaries"][stem + "selected/billboard"][key], value)
                pairs.append((prefix, history, inputs))
                print("Verified", mode, condition, "selected", draws["selected_update"], flush=True)
            assert pairs[0][0]["initial_state_sha256"] == pairs[1][0]["initial_state_sha256"]
            assert pairs[0][2] == pairs[1][2]
            assert pairs[0][0]["exposure"] == pairs[1][0]["exposure"]
            assert pairs[0][0]["sampled_sha256"] == pairs[1][0]["sampled_sha256"]
            for a, b in zip(pairs[0][1], pairs[1][1], strict=True):
                assert all(
                    a[k] == b[k] for k in ("update", "learning_rate", "sampled_sha256", "exposure")
                )
            deltas = {
                c: 100
                * (
                    report["endpoints"][f"{mode}/frame_prefix/selected/{c}"]["metrics"]["tetrads"][
                        "score"
                    ]
                    - report["endpoints"][f"{mode}/sequence_prefix/selected/{c}"]["metrics"][
                        "tetrads"
                    ]["score"]
                )
                for c in chroma.CORPORA
            }
            boundary_delta = 100 * (
                report["boundaries"][f"{mode}/frame_prefix/selected/billboard"]["f1"]
                - report["boundaries"][f"{mode}/sequence_prefix/selected/billboard"]["f1"]
            )
            for c, value in deltas.items():
                close(value, summary["selected_tetrads_delta_points"][c])
            close(boundary_delta, summary["billboard_boundary_f1_delta_points"])
            gates = screen_check(deltas, boundary_delta, plan["screen"])
            assert summary["screen_pass"] == all(gates.values())
            report["comparisons"][mode] = dict(
                selected_tetrads_delta_points=deltas,
                billboard_boundary_f1_delta_points=boundary_delta,
                gates=gates,
                screen_pass=all(gates.values()),
            )
        passed = report["comparisons"]["full"]["screen_pass"]
        report.update(
            status="passed verification",
            development_screen="passed" if passed else "failed",
            decision=(
                "Confirm with matched seeds before promotion; no B20 checkpoint promoted yet."
                if passed
                else "Stop this E warmup branch; retain frozen F and provisional E, return to prespecifying student controls. No B20 checkpoint promoted."
            ),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b20-e-encoder-warmup-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b20-e-encoder-warmup-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/e-encoder-warmup/result-verification.json"),
    )
    args = parser.parse_args()
    verify(args.results, args.checkpoints, args.output)
