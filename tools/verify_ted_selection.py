"""Independently verify the returned b10 archive; no training or checkpoint reselection."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

import numpy as np
import torch

from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import CORPORA, recording_roles
from acr.data.swd_cache import reference_prefix
from acr.experiments.baselines.mixture import effective, learning_rate
from acr.training.btc import write_json
from verify_mixture import close, rescore, state_digest


def verify(archive):
    torch.set_num_threads(4)
    result = dict(
        archive_sha256=digest(archive),
        archive_bytes=archive.stat().st_size,
        stages={},
        predictions={},
        checkpoint_states={},
        histories={},
    )
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(
            not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts for n in names
        )
        roots = {n.split("/")[0] for n in names}
        assert len(roots) == 1
        root = roots.pop() + "/"

        def get(path):
            return json.loads(z.read(root + path))

        export = get("export_manifest.json")
        assert set(names) == {root + n for n in export} | {root + "export_manifest.json"}
        assert all(PurePosixPath(n).suffix in {".json", ".csv", ".pt", ".lab"} for n in names)
        for name, expected in export.items():
            assert hashlib.sha256(z.read(root + name)).hexdigest() == expected, name
        assert z.testzip() is None
        result.update(export_files=len(export), lab_files=sum(n.endswith(".lab") for n in names))
        print("Verified CRC and all export hashes:", len(export), flush=True)

        plan = get("inputs/configs/baselines/mixture.json")
        audit = get("inputs/configs/baselines/ted-selection.json")
        revision = get("full/train/run.json")["identity"]["revision"]
        for path in ("configs/baselines/mixture.json", "configs/baselines/ted-selection.json"):
            original = subprocess.check_output(["git", "show", revision + ":" + path])
            assert json.loads(original) == get("inputs/" + path)
        assert (
            hashlib.sha256(
                z.read(root + "inputs/" + audit["base_plan"]).replace(b"\r\n", b"\n")
            ).hexdigest()
            == audit["base_plan_sha256_lf"]
        )
        packed = subprocess.check_output(["git", "archive", revision, "src/acr"])
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            sources = {
                r.name: hashlib.sha256(
                    tar.extractfile(r).read().replace(b"\r\n", b"\n")
                ).hexdigest()
                for r in tar
                if r.isfile() and r.name.endswith(".py")
            }
        result.update(revision=revision, source_files=len(sources))
        for name in export:
            if name.startswith(("inputs/configs/", "inputs/splits/", "inputs/reports/")):
                original = subprocess.check_output(["git", "show", revision + ":" + name[7:]])
                assert original == z.read(root + name), name

        indices = {c: get(f"inputs/sources/{c}/index.json") for c in CORPORA}
        references = {c: get(f"inputs/sources/{c}/references.json") for c in CORPORA}
        for mode, smoke in (("smoke", True), ("full", False)):
            cfg, settings = effective(plan, "ted", "mixture", smoke)
            profile, trained = [get(f"{mode}/{stage}/run.json") for stage in ("profile", "train")]
            identity = profile["identity"]
            assert identity == trained["identity"]
            assert identity["source_sha256_lf"] == sources and identity["revision"] == revision
            assert identity["recognition_selection"] == audit and identity["plan"] == plan
            assert identity["family"] == "ted" and identity["arm"] == "mixture"
            assert identity["smoke"] == smoke and identity["effective"] == settings
            assert identity["device"]["type"] == ("cpu" if smoke else "cuda")
            assert profile["initial_state_sha256"] == trained["initial_state_sha256"]
            assert trained["profile_manifest_sha256"] == export[f"{mode}/profile/run.json"]
            assert profile["profile"]["examples"] == settings["global_batch"]
            for path, sha in identity["input_sha256"].items():
                assert export["inputs/" + path] == sha
            for corpus in CORPORA:
                for family, filename in (("btc", "btc-metadata.json"), ("ted", "metadata.json")):
                    assert (
                        identity["cache_metadata_sha256"][corpus][family]
                        == export[f"inputs/sources/{corpus}/{filename}"]
                    )
            for stage, record in (("profile", profile), ("train", trained)):
                stem = f"{mode}/{stage}/"
                assert record["status"] == "complete" and record["kind"] == stage
                actual = {n[len(stem) :] for n in export if n.startswith(stem)}
                assert actual == set(record["artifact_sha256"]) | {"run.json"}
                assert all(export[stem + p] == sha for p, sha in record["artifact_sha256"].items())
                result["stages"][mode + "/" + stage] = {
                    k: record[k] for k in ("elapsed_seconds", "peak_cuda_bytes")
                }

            inputs = get(f"{mode}/train/inputs.json")
            assert inputs["normalization"] is None
            pools, validation = {}, {}
            for corpus in CORPORA:
                roles = recording_roles(corpus)
                assert set(references[corpus]) == set(roles)
                assert all(roles[r["recording"]] == r["partition"] for r in indices[corpus])
                selected = (
                    set(roles)
                    if not smoke
                    else {
                        rid
                        for part in ("train", "validation")
                        for rid in sorted(k for k, v in roles.items() if v == part)[:2]
                    }
                )
                rows = [
                    r
                    for r in indices[corpus]
                    if r["recording"] in selected and (not smoke or r["crop"] == 0)
                ]
                pools[corpus] = [
                    r for r in rows if r["partition"] == "train" and r["tokens"] is not None
                ]
                validation[corpus] = [r for r in rows if r["partition"] == "validation"]
                expected_refs = (
                    {
                        r["recording"]: reference_prefix(
                            references[corpus][r["recording"]], r["duration"]
                        )
                        for r in validation[corpus]
                    }
                    if smoke
                    else {
                        rid: references[corpus][rid]
                        for rid, part in roles.items()
                        if part == "validation"
                    }
                )
                assert inputs["validation_references"][corpus] == expected_refs
                assert inputs["metadata"][corpus] == get(f"inputs/sources/{corpus}/metadata.json")

            def score_cell(stem, expected):
                scored = {}
                for corpus in CORPORA:
                    prefix = root + stem + "/" + corpus + "/"
                    crops = json.loads(z.read(prefix + "crops.json"))
                    roster = {(r["recording"], r["crop"]): r for r in validation[corpus]}
                    assert len(crops) == len(roster)
                    assert {(r["recording"], r["crop"]) for r in crops} == set(roster)
                    for row in crops:
                        original = roster[row["recording"], row["crop"]]
                        assert (row["start"], row["duration"]) == (
                            original["start"],
                            original["duration"],
                        )
                        assert len(row["tokens"]) <= settings["max_tokens"]
                    scored[corpus] = rescore(
                        z, prefix, "ted", inputs["validation_references"][corpus], expected[corpus]
                    )
                    x_seconds = 0.0
                    for rid in inputs["validation_references"][corpus]:
                        for line in z.read(prefix + rid + ".lab").decode().splitlines():
                            a, b, label = line.split()
                            if label == "X":
                                x_seconds += float(b) - float(a)
                    scored[corpus]["X_seconds"] = x_seconds
                    if "/checks/" in stem or "/profile/" in stem:
                        scored[corpus].pop("per_song")
                result["predictions"][stem] = scored
                return sum(scored[c]["metrics"]["tetrads"]["score"] for c in CORPORA) / 2

            history = get(f"{mode}/train/history.json")
            measured = get(f"{mode}/train/metrics.json")
            candidate = measured["recognition_selection"]
            assert [r["update"] for r in history] == list(
                range(settings["check_every"], settings["updates"] + 1, settings["check_every"])
            )
            rng = {c: np.random.default_rng(plan["seed"] + i) for i, c in enumerate(CORPORA)}
            counts, tokens, seen = Counter(), Counter(), {c: set() for c in CORPORA}
            sampled = hashlib.sha256()
            ce_best = rec_best = None
            best_ce_step = best_rec_step = None
            table, interval_tokens = [], 0
            by_step = {r["update"]: r for r in history}
            for step in range(1, settings["updates"] + 1):
                draws = {
                    c: rng[c].integers(len(pools[c]), size=settings["global_batch"] // 2)
                    for c in CORPORA
                }
                ordered = [
                    (c, int(draws[c][i]))
                    for i in range(settings["global_batch"] // 2)
                    for c in CORPORA
                ]
                sampled.update(json.dumps(ordered, separators=(",", ":")).encode())
                for corpus, i in ordered:
                    counts[corpus] += 1
                    units = len(pools[corpus][i]["tokens"]) - 1
                    tokens[corpus] += units
                    interval_tokens += units
                    seen[corpus].add(i)
                if step not in by_step:
                    continue
                row = by_step[step]
                close(
                    row["learning_rate"],
                    learning_rate(cfg["training"]["learning_rate"], step, settings["base_updates"]),
                    1e-15,
                )
                assert (
                    row["sampled_sha256"] == sampled.hexdigest()
                    and row["supervised_units"] == interval_tokens
                )
                interval_tokens = 0
                for c in CORPORA:
                    assert row["exposure"][c] == dict(
                        examples=counts[c], supervised_units=tokens[c], unique_examples=len(seen[c])
                    )
                stem = f"{mode}/train/checks/u{step:06d}"
                expected = get(stem + "/metrics.json")
                recognition = score_cell(stem, expected)
                ce = sum(row["per_corpus_selection"].values()) / 2
                close(ce, row["selection"], 1e-14)
                close(recognition, row["recognition"]["value"], 1e-14)
                assert row["recognition"]["per_corpus"] == {
                    c: expected[c]["metrics"]["tetrads"]["score"] for c in CORPORA
                }
                better_ce = ce_best is None or ce < ce_best
                better_rec = rec_best is None or recognition > rec_best
                if better_ce:
                    ce_best, best_ce_step = ce, step
                if better_rec:
                    rec_best, best_rec_step = recognition, step
                assert row["selected"] == better_ce and row["best_update"] == best_ce_step
                assert (
                    row["recognition"]["selected"] == better_rec
                    and row["recognition"]["best_update"] == best_rec_step
                )
                assert row["state_sha256"] == row["recognition"]["state_sha256"]
                table.append(
                    dict(
                        update=step,
                        ce=ce,
                        equal_corpus_tetrads=recognition,
                        tetrads={c: expected[c]["metrics"]["tetrads"]["score"] for c in CORPORA},
                    )
                )
            assert measured["total_updates"] == settings["updates"]
            assert measured["exposure"] == history[-1]["exposure"]
            assert (
                measured["selected_update"] == best_ce_step
                and candidate["selected_update"] == best_rec_step
            )
            assert measured["selected_value"] == ce_best and candidate["selected_value"] == rec_best
            close(candidate["selected_ce"], by_step[best_rec_step]["selection"], 1e-14)
            assert (
                candidate["selected_ce_per_corpus"]
                == by_step[best_rec_step]["per_corpus_selection"]
            )
            assert candidate["per_corpus"] == by_step[best_rec_step]["recognition"]["per_corpus"]
            base_budget = get(f"{mode}/train/base-budget.json")
            assert base_budget["update"] == settings["base_updates"]
            assert base_budget["state_sha256"] == by_step[settings["base_updates"]]["state_sha256"]
            assert (
                base_budget["sampled_sha256"] == by_step[settings["base_updates"]]["sampled_sha256"]
            )
            assert base_budget["best_update"] == best_ce_step
            assert base_budget["selected_state_sha256"] == measured["selected_state_sha256"]
            for name, state, update in (
                ("best.pt", measured["selected_state_sha256"], best_ce_step),
                ("best-recognition.pt", candidate["selected_state_sha256"], best_rec_step),
                ("last.pt", measured["terminal_state_sha256"], settings["updates"]),
            ):
                saved = torch.load(
                    io.BytesIO(z.read(root + f"{mode}/train/" + name)),
                    map_location="cpu",
                    weights_only=True,
                )
                assert saved["update"] == update and state_digest(saved["state_dict"]) == state
                assert by_step[update]["state_sha256"] == state
                result["checkpoint_states"][mode + "/" + name] = state
            for endpoint, expected, update in (
                ("selected", measured["selected"], best_ce_step),
                ("recognition-selected", candidate["selected"], best_rec_step),
                ("terminal", measured["terminal"], settings["updates"]),
            ):
                assert expected == get(f"{mode}/train/checks/u{update:06d}/metrics.json")
                score_cell(f"{mode}/train/{endpoint}", expected)
            score_cell(
                f"{mode}/profile/recognition", get(f"{mode}/profile/recognition/metrics.json")
            )
            assert measured["validation_ce_coverage"] == {
                c: dict(
                    audio_crops=len(validation[c]),
                    scored_crops=sum(r["tokens"] is not None for r in validation[c]),
                )
                for c in CORPORA
            }
            summary = get(mode + "-summary.json")
            assert (
                summary["control_update"] == best_ce_step
                and summary["candidate_update"] == best_rec_step
            )
            control_value = (
                sum(measured["selected"][c]["metrics"]["tetrads"]["score"] for c in CORPORA) / 2
            )
            close(summary["control_tetrads"], control_value)
            close(summary["candidate_tetrads"], rec_best)
            assert summary["same_selected_state"] == (
                measured["selected_state_sha256"] == candidate["selected_state_sha256"]
            )
            assert summary["per_corpus_delta_points"] == {
                c: 100
                * (
                    candidate["selected"][c]["metrics"]["tetrads"]["score"]
                    - measured["selected"][c]["metrics"]["tetrads"]["score"]
                )
                for c in CORPORA
            }
            close(
                summary["recognition_observation_seconds"],
                sum(r["recognition"]["elapsed_seconds"] for r in history),
            )
            result["histories"][mode] = table
            result.setdefault("runtime", {})[mode] = {
                k: identity[k] for k in ("torch", "numpy", "python", "mir_eval", "device")
            }
            result.setdefault("summary", {})[mode] = summary
            print("Verified", mode, len(history), "observations and all endpoints", flush=True)

        prior_path = Path("runs/imports/b2-fe-mixture-seed20261119-results.zip")
        prior_audit = json.loads(Path("reports/baselines/b2-mixture/verification.json").read_text())
        assert digest(prior_path) == prior_audit["archive_sha256"]
        with zipfile.ZipFile(prior_path) as old:
            old_root = "b2-fe-mixture-seed20261119/"
            equal = {}
            for mode in ("smoke", "full"):
                old_stem = old_root + f"{mode}/ted/mixture/train/"
                original = json.loads(old.read(old_stem + "history.json"))
                current = get(f"{mode}/train/history.json")
                assert original == [
                    {k: v for k, v in row.items() if k != "recognition"} for row in current
                ]
                original_run = json.loads(old.read(old_stem + "run.json"))
                assert (
                    original_run["initial_state_sha256"]
                    == get(f"{mode}/train/run.json")["initial_state_sha256"]
                )
                for c in CORPORA:
                    assert old.read(old_root + f"inputs/sources/{c}/ted/metadata.json") == z.read(
                        root + f"inputs/sources/{c}/metadata.json"
                    )
                equal[mode] = dict(all_observed_states_losses_ce_lr_sampling_exposure_exact=True)
            old_stem = old_root + "full/ted/mixture/train/selected/"
            files = [n[len(old_stem) :] for n in old.namelist() if n.startswith(old_stem)]
            assert all(
                old.read(old_stem + n) == z.read(root + "full/train/selected/" + n) for n in files
            )
            assert (
                result["checkpoint_states"]["full/best.pt"]
                == prior_audit["checkpoint_states"]["full/ted/mixture/train/best.pt"]
            )
            result["historical_b2_match"] = dict(
                trajectory=equal,
                selected_output_files_byte_identical=len(files),
                prior_archive_sha256=prior_audit["archive_sha256"],
                inference_replay="Reuse verified selected E replay: same checkpoint state, exact cache bytes and full output files; no redundant inference or training.",
            )
    result["audit_source_sha256_lf"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Preserve existing audits; use a fresh report path")
    checked = verify(args.archive)
    write_json(args.report, checked)
    print(json.dumps(checked["summary"]["full"], indent=2))
