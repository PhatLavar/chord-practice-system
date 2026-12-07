"""Audit/rescore B14 exports and optionally replay fixed selected-weight samples."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
import time
import zipfile

import numpy as np
import torch

from acr.data import chroma, teacher_recipes as data
from acr.data.event_tokens import decode_events
from acr.data.guitarset.event_crops import canonical_intervals
from acr.data.multicorpus import read
from acr.data.swd_cache import reference_prefix
from acr.evaluation.ted_unknown import phase, target_summary
from acr.experiments.baselines import mixture, recipes
from acr.models.ted import greedy_tokens, load_author
from acr.training.btc import write_json
from verify_billboard_mixture import rescore
from verify_frontends import checksum, safe_members
from verify_mixture import close, state_digest


def audit_bank(get, manifest, plan, corpus, smoke, sources):
    cache = data.cache_path(plan, corpus, smoke).as_posix()
    meta = get("inputs/" + cache + "/metadata.json")
    identity = meta["identity"]
    assert meta["status"] == "complete" and identity["plan"] == plan
    assert identity["roles"] == data.roles(corpus, smoke)
    assert identity["raw_sources"] == chroma.source_hashes(corpus)
    assert identity["tools"]["spectral_rollon_percent"] == 1
    assert identity["upstream"] == read("reports/baselines/ted-source.json")
    for name, sha in identity["source_sha256_lf"].items():
        assert sources[name] == sha
    for name in ("references.json", "index.json", "audio.json"):
        assert manifest["inputs/" + cache + "/" + name] == meta["artifact_sha256"][name]
    refs, index, audio = (
        get("inputs/" + cache + "/" + name)
        for name in ("references.json", "index.json", "audio.json")
    )
    assert set(refs) == set(audio) == set(identity["roles"])
    expected_files = {rid + ".npz" for rid in refs} | {
        "references.json",
        "index.json",
        "audio.json",
    }
    assert set(meta["artifact_sha256"]) == expected_files
    expected = []
    for rid, ref in refs.items():
        intervals, _ = canonical_intervals(ref["events"], ref["duration"])
        feature = 0
        for crop in range(1 if smoke else math.ceil(ref["duration"] / 25.6)):
            start = crop * 256 / 10
            duration = min(25.6, ref["duration"] - start)
            tokens = data.tokens_for_crop(intervals, start, duration)
            row = dict(
                recording=rid,
                crop=crop,
                start=start,
                duration=duration,
                observed_duration=duration,
                partition=identity["roles"][rid],
                tokens=tokens,
            )
            expected.append(dict(row, view="control", feature=feature))
            feature += 1
            if row["partition"] == "train" and tokens is not None:
                seed = int.from_bytes(
                    hashlib.sha256(f"{plan['seed']}/{corpus}/{rid}/{crop}".encode()).digest()[:8],
                    "little",
                )
                changed = data.augmented_crop(
                    intervals, row, ref["duration"], seed, plan["augmentation"]
                )
                expected.append(dict(row, **changed, view="augmented", feature=feature))
                feature += 1
    assert [{k: v for k, v in row.items() if k != "waveform_sha256"} for row in index] == expected
    assert all(len(row["waveform_sha256"]) == 64 for row in index)
    assert all(row["view"] == "control" for row in index if row["partition"] == "validation")
    train = {
        view: [
            r
            for r in index
            if r["partition"] == "train" and r["view"] == view and r["tokens"] is not None
        ]
        for view in ("control", "augmented")
    }
    assert [(r["recording"], r["crop"]) for r in train["control"]] == [
        (r["recording"], r["crop"]) for r in train["augmented"]
    ]
    valid = [r for r in index if r["partition"] == "validation"]
    selected = {rid: ref for rid, ref in refs.items() if identity["roles"][rid] == "validation"}
    if smoke:
        selected = {
            rid: reference_prefix(ref, min(ref["duration"], 25.6)) for rid, ref in selected.items()
        }
    return dict(
        metadata=meta,
        train=train,
        validation=valid,
        references=selected,
        all_references=refs,
        index=index,
        summary=dict(
            recordings=len(refs),
            views=len(index),
            training_slots=len(train["control"]),
            validation_crops=len(valid),
            CE_validation_crops=sum(r["tokens"] is not None for r in valid),
            augmented_shifts=dict(Counter(str(r["semitones"]) for r in train["augmented"])),
            fallbacks=sum(r["fallback"] for r in train["augmented"]),
        ),
    )


def history_check(history, settings, cfg, train):
    sampler = mixture.SourceSampler(
        {c: len(rows) for c, rows in train.items()}, list(data.CORPORA), 20261119
    )
    exposure = {c: dict(examples=0, supervised_units=0, unique_examples=0) for c in data.CORPORA}
    seen = {c: set() for c in data.CORPORA}
    stream = hashlib.sha256()
    by_update = {row["update"]: row for row in history}
    assert list(by_update) == list(
        range(settings["check_every"], settings["updates"] + 1, settings["check_every"])
    )
    best, step = None, 0
    for update in range(1, settings["updates"] + 1):
        draws = sampler.draw(settings["global_batch"])
        stream.update(json.dumps(draws, separators=(",", ":")).encode())
        for corpus, i in draws:
            exposure[corpus]["examples"] += 1
            exposure[corpus]["supervised_units"] += len(train[corpus][i]["tokens"]) - 1
            seen[corpus].add(i)
            exposure[corpus]["unique_examples"] = len(seen[corpus])
        if update not in by_update:
            continue
        row = by_update[update]
        assert row["exposure"] == exposure and row["sampled_sha256"] == stream.hexdigest()
        close(
            row["learning_rate"],
            mixture.learning_rate(
                cfg["training"]["learning_rate"], update, settings["base_updates"]
            ),
        )
        assert set(row["per_corpus_selection"]) == set(data.CORPORA)
        close(row["selection"], np.mean(list(row["per_corpus_selection"].values())))
        improves = best is None or row["selection"] < best
        if improves:
            best, step = row["selection"], update
        assert row["selected"] == improves and row["best_update"] == step
    return step, best


def diagnostic_check(diagnostic, indices, endpoints):
    report = {}
    for corpus in data.CORPORA:
        row = diagnostic["corpora"][corpus]
        tf = row["teacher_forced"]
        targets = [r for r in indices[corpus]["validation"] if r["tokens"] is not None]
        counts = Counter(
            phase(i, token) for r in targets for i, token in enumerate(r["tokens"][1:])
        )
        assert tf["crops"] == len(targets) and tf["tokens"] == sum(counts.values())
        for name, count in counts.items():
            group = tf["groups"][name]
            assert group["tokens"] == count and 0 <= group["grammar_correct"] <= count
            close(group["ce_sum"] / count, group["ce"])
            close(group["grammar_correct"] / count, group["grammar_accuracy"])
        close(sum(g["ce_sum"] for g in tf["groups"].values()) / tf["tokens"], tf["ce"])
        close(row["predicted_X_seconds"], endpoints[corpus]["predicted_X_seconds"])
        close(row["reference_seconds"], endpoints[corpus]["seconds"])
        assert row["validation_crops"] == len(indices[corpus]["validation"])
        report[corpus] = dict(
            token_ce=tf["ce"],
            first_root_replay=tf["replay"],
            continuation=tf["extras"].get("continuation", {}),
            generated_single_X_crops=row["generated_single_X_crops"],
            predicted_X_seconds=row["predicted_X_seconds"],
        )
    return report


def verify(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve completed verification")
    torch.set_num_threads(4)
    report = dict(
        status="running",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        stages={},
        banks={},
        endpoints={},
        weights={},
        diagnostics={},
        verifier_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Independent artifact/source/target/sampling audit and full timeline rescore. Numerical all-crop teacher-forced probabilities are not replayed here.",
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        manifest = get("export_manifest.json")
        assert set(z.namelist()) == {root + p for p in manifest} | {root + "export_manifest.json"}
        for path, sha in manifest.items():
            assert hashlib.sha256(z.read(root + path)).hexdigest() == sha, path
        plan = get("full-summary.json")["plan"]
        assert plan == data.load_plan()
        expected_weights = {root + f"full/{c}/train/best.pt" for c in plan["conditions"]}
        assert set(weights.namelist()) == expected_weights
        revision = get("full/cqt_control/train/run.json")["identity"]["revision"]
        with tarfile.open(
            fileobj=io.BytesIO(subprocess.check_output(["git", "archive", revision, "src/acr"]))
        ) as archive:
            sources = {
                m.name: hashlib.sha256(
                    archive.extractfile(m).read().replace(b"\r\n", b"\n")
                ).hexdigest()
                for m in archive
                if m.isfile() and m.name.endswith(".py")
            }
        for name, sha in sources.items():
            assert (
                hashlib.sha256(z.read(root + "inputs/" + name).replace(b"\r\n", b"\n")).hexdigest()
                == sha
            )
        report.update(
            revision=revision,
            source_files=len(sources),
            result_members=len(z.namelist()),
            checkpoint_members=len(weights.namelist()),
        )
        for mode, smoke in (("smoke", True), ("full", False)):
            banks = {c: audit_bank(get, manifest, plan, c, smoke, sources) for c in data.CORPORA}
            for corpus, bank in banks.items():
                report["banks"][mode + "/" + corpus] = bank["summary"]
            summary = get(mode + "-summary.json")
            assert summary["plan"] == plan and summary["smoke"] == smoke
            records, inputs, histories = {}, {}, {}
            for condition in plan["conditions"]:
                stem = f"{mode}/{condition}/"
                profile, train = [get(stem + s + "/run.json") for s in ("profile", "train")]
                identity = profile["identity"]
                assert identity == train["identity"]
                study = recipes.Study(data.PLAN, condition, smoke)
                base = study.base_plan()
                assert (
                    identity["plan"] == base
                    and identity["family"] == "ted"
                    and identity["arm"] == "mixture"
                )
                cfg, settings = mixture.effective(base, "ted", "mixture", smoke)
                assert identity["effective"] == settings and identity["smoke"] == smoke
                assert identity["revision"] == revision and identity["source_sha256_lf"] == sources
                assert identity["device"]["type"] == ("cpu" if smoke else "cuda")
                view = "control" if condition.endswith("_control") else "augmented"
                cfg["model"]["d_src_enc"] = 144 if condition.startswith("cqt_") else 24
                declared = identity["frontend"]
                assert (
                    declared["model_config"] == cfg["model"]
                    and declared["condition"] == condition
                    and declared["plan"] == plan
                )
                assert declared["plan_sha256"] == manifest["inputs/" + data.PLAN.as_posix()]
                assert profile["initial_state_sha256"] == train["initial_state_sha256"]
                assert train["profile_manifest_sha256"] == manifest[stem + "profile/run.json"]
                for name, sha in identity["input_sha256"].items():
                    assert manifest["inputs/" + name] == sha
                for stage, r in (("profile", profile), ("train", train)):
                    assert r["status"] == "complete" and r["kind"] == stage
                    prefix = stem + stage + "/"
                    assert {p.removeprefix(prefix) for p in manifest if p.startswith(prefix)} == {
                        p for p in r["artifact_sha256"] if not p.endswith(".pt")
                    } | {"run.json"}
                    for name, sha in r["artifact_sha256"].items():
                        if root + prefix + name in expected_weights:
                            assert (
                                hashlib.sha256(weights.read(root + prefix + name)).hexdigest()
                                == sha
                            )
                        elif not name.endswith(".pt"):
                            assert manifest[prefix + name] == sha
                    report["stages"][prefix.rstrip("/")] = {
                        k: r[k] for k in ("elapsed_seconds", "peak_cuda_bytes", "parameter_count")
                    }
                inp = get(stem + "train/inputs.json")
                assert inp == get(stem + "profile/inputs.json") and inp["normalization"] is None
                for corpus, bank in banks.items():
                    cache = data.cache_path(plan, corpus, smoke).as_posix()
                    assert (
                        inp["metadata"][corpus] == bank["metadata"]
                        and inp["validation_references"][corpus] == bank["references"]
                    )
                    assert identity["cache_metadata_sha256"][corpus] == {
                        f: manifest["inputs/" + cache + "/metadata.json"] for f in ("btc", "ted")
                    }
                    assert declared["training_targets"][corpus] == target_summary(
                        bank["train"][view]
                    )
                    assert declared["train_slots"][corpus] == [
                        [r["recording"], r["crop"]] for r in bank["train"][view]
                    ]
                metrics, history = get(stem + "train/metrics.json"), get(
                    stem + "train/history.json"
                )
                assert metrics == summary["conditions"][condition]
                selected, best = history_check(
                    history, settings, cfg, {c: bank["train"][view] for c, bank in banks.items()}
                )
                assert (
                    metrics["total_updates"] == settings["updates"]
                    and metrics["selected_update"] == selected
                )
                close(metrics["selected_value"], best)
                assert metrics["selected_state_sha256"] == next(
                    r["state_sha256"] for r in history if r["update"] == selected
                )
                assert (
                    metrics["terminal_state_sha256"]
                    == train["terminal_state_sha256"]
                    == history[-1]["state_sha256"]
                )
                if not smoke:
                    payload = weights.read(root + stem + "train/best.pt")
                    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    assert (
                        saved["update"] == selected
                        and state_digest(saved["state_dict"]) == metrics["selected_state_sha256"]
                    )
                    close(saved["selection"], best)
                    assert (
                        saved["state_dict"]["enc_emb.weight"].shape[1] == cfg["model"]["d_src_enc"]
                    )
                    report["weights"][condition] = dict(
                        update=selected,
                        state_sha256=metrics["selected_state_sha256"],
                        checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                    )
                selected_endpoints = {}
                for endpoint in ("selected", "terminal"):
                    for corpus, bank in banks.items():
                        measured = rescore(
                            z,
                            root + stem + "train/" + endpoint + "/" + corpus + "/",
                            "ted",
                            inp["validation_references"][corpus],
                            metrics[endpoint][corpus],
                            bank["validation"],
                        )
                        report["endpoints"][
                            mode + "/" + condition + "/" + endpoint + "/" + corpus
                        ] = measured
                        if endpoint == "selected":
                            selected_endpoints[corpus] = measured
                diag = get(stem + "diagnostics.json")
                assert diag == summary["selected_diagnostics"][condition]
                assert diag["identity"] == dict(
                    checkpoint_sha256=train["artifact_sha256"]["best.pt"],
                    run_manifest_sha256=manifest[stem + "train/run.json"],
                    source_sha256_lf=sources["src/acr/experiments/baselines/recipes.py"],
                )
                assert diag["state_unchanged"]
                checked = diagnostic_check(diag, banks, selected_endpoints)
                for corpus in data.CORPORA:
                    crops = get(stem + "train/selected/" + corpus + "/crops.json")
                    single_X = sum(
                        len(events) == 1 and events[0][2] < 0
                        for r in crops
                        for events in [
                            decode_events(r["tokens"], r["duration"], vocabulary_size=289)
                        ]
                    )
                    assert single_X == checked[corpus]["generated_single_X_crops"]
                close(
                    np.mean([d["token_ce"] for d in checked.values()]),
                    metrics["selected_value"],
                    1e-5,
                )
                report["diagnostics"][mode + "/" + condition] = checked
                records[condition] = train
                inputs[condition] = inp
                histories[condition] = history
                print("Verified", mode, condition, "selected", selected, flush=True)
            assert all(v == next(iter(inputs.values())) for v in inputs.values())
            assert len({v["frontend_backbone_sha256"] for v in records.values()}) == 1
            for rep in ("cqt", "chroma"):
                assert (
                    records[rep + "_control"]["initial_state_sha256"]
                    == records[rep + "_augmented"]["initial_state_sha256"]
                )
                for endpoint in ("selected", "terminal"):
                    for corpus in data.CORPORA:
                        for metric in ("root", "majmin", "triads", "tetrads"):
                            delta = 100 * (
                                summary["conditions"][rep + "_augmented"][endpoint][corpus][
                                    "metrics"
                                ][metric]["score"]
                                - summary["conditions"][rep + "_control"][endpoint][corpus][
                                    "metrics"
                                ][metric]["score"]
                            )
                            close(
                                delta,
                                summary["augmented_minus_control_points"][rep][endpoint][corpus][
                                    metric
                                ],
                            )
            for rows in zip(*histories.values(), strict=True):
                assert len({r["sampled_sha256"] for r in rows}) == 1
            assert all(summary["matched_checks"].values())
        report.update(
            status="passed",
            independent_endpoints=len(report["endpoints"]),
            full_summary=get("full-summary.json"),
            limitations=[
                "One seed and frozen single-view limited-range augmentation; no online/pitch-only/crop-only conclusion.",
                "Full feature arrays and terminal/smoke weights are intentionally absent.",
                "All-crop teacher-forced statistics pass bookkeeping/binding checks; numerical replay is separate sample evidence.",
            ],
        )
    write_json(output, report)
    return report


def replay_samples(results, checkpoints, audit_path, work, output):
    if output.exists() or work.exists():
        raise FileExistsError("Preserve previous replay")
    audit = read(audit_path)
    assert (
        audit["status"] == "passed"
        and audit["results_sha256"] == checksum(results)
        and audit["checkpoints_sha256"] == checksum(checkpoints)
    )
    work.mkdir(parents=True)
    torch.set_num_threads(4)
    report = dict(
        scope="Selected frozen E checkpoints; lexicographically first validation recording per corpus, all its crops. No optimizer, normalization fit or reselection.",
        sample_policy="Chosen from IDs before inference, independent of correctness.",
        results_sha256=audit["results_sha256"],
        checkpoints_sha256=audit["checkpoints_sha256"],
        samples={},
        features={},
        augmentation_checks={},
        runtime=dict(torch=torch.__version__, numpy=np.__version__),
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        plan = get("full-summary.json")["plan"]
        tools = read(Path(plan["tools_root"]) / "tools.json")
        author = load_author(Path(plan["upstream"]), vocabulary_size=289)
        extractor = author.CqtLayer(
            sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
        )
        arrays, selected, indices = {}, {}, {}
        for corpus in data.CORPORA:
            prefix = "inputs/" + data.cache_path(plan, corpus, False).as_posix() + "/"
            metadata = get(prefix + "metadata.json")
            index = get(prefix + "index.json")
            refs = get(prefix + "references.json")
            remote_tools = metadata["identity"]["tools"]
            local_tools = {
                k: v for k, v in tools.items() if k not in ("host", "plugin", "transform")
            }
            assert {k: v for k, v in remote_tools.items() if k != "transform_sha256"} == {
                k: v for k, v in local_tools.items() if k != "transform_sha256"
            }
            transform = chroma.local_path(tools["transform"]).read_bytes()
            assert hashlib.sha256(transform).hexdigest() == local_tools["transform_sha256"]
            assert (
                hashlib.sha256(transform.replace(b"\r\n", b"\n")).hexdigest()
                == remote_tools["transform_sha256"]
            )
            for name, sha in metadata["identity"]["raw_sources"].items():
                assert checksum(Path(name)) == sha
            rid = sorted(
                r for r, role in metadata["identity"]["roles"].items() if role == "validation"
            )[0]
            augmented = sorted(
                (r for r in index if r["view"] == "augmented" and r["semitones"] != 0),
                key=lambda r: (r["recording"], r["crop"]),
            )[0]
            required = {rid: "validation", augmented["recording"]: "train"}
            native = {r: (ref, wave) for r, ref, wave, _ in chroma.records(corpus, required)}
            assert native[rid][0] == refs[rid]
            original = [r for r in index if r["recording"] == rid]
            selected[corpus] = original
            indices[corpus] = index
            for row in original:
                clip = data.waveform(*native[rid][1], row["start"], row["duration"], 0)
                wave_match = hashlib.sha256(clip.tobytes()).hexdigest() == row["waveform_sha256"]
                cqt, chromatic = data.extract_pair(clip, row["duration"], extractor, tools)
                key = corpus + "/" + rid + "/" + str(row["crop"])
                report["features"][key] = dict(waveform_hash_matches=wave_match)
                for rep, values in (("cqt", cqt), ("chroma", chromatic)):
                    arrays[rep, corpus, row["crop"]] = values
            clip = data.waveform(
                *native[augmented["recording"]][1],
                augmented["start"],
                augmented["duration"],
                augmented["semitones"],
            )
            report["augmentation_checks"][corpus] = dict(
                recording=augmented["recording"],
                crop=augmented["crop"],
                semitones=augmented["semitones"],
                waveform_hash_matches=hashlib.sha256(clip.tobytes()).hexdigest()
                == augmented["waveform_sha256"],
            )
            print(
                "Reconstructed",
                corpus,
                rid,
                len(original),
                "validation crops and one nonzero-pitch train sample",
                flush=True,
            )
        for condition in plan["conditions"]:
            rep = condition.split("_")[0]
            stem = "full/" + condition + "/train/"
            cfg = get(stem + "run.json")["identity"]["frontend"]["model_config"]
            model = author.ChordTransformer(**cfg)
            saved = torch.load(
                io.BytesIO(weights.read(root + stem + "best.pt")),
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            before = state_digest(model.state_dict())
            assert before == audit["weights"][condition]["state_sha256"]
            for corpus, rows in selected.items():
                expected = {
                    (r["recording"], r["crop"]): r
                    for r in get(stem + "selected/" + corpus + "/crops.json")
                }
                changed = 0
                started = time.perf_counter()
                for row in rows:
                    x = torch.from_numpy(arrays[rep, corpus, row["crop"]]).unsqueeze(0)
                    generated = greedy_tokens(
                        model, x, row["duration"], max_tokens=512, vocabulary_size=289
                    )
                    original = expected[row["recording"], row["crop"]]
                    changed += int(
                        any(generated[k] != original[k] for k in ("tokens", "forced_stop"))
                    )
                report["samples"][condition + "/" + corpus] = dict(
                    recording=rows[0]["recording"],
                    crops=len(rows),
                    changed_sequences=changed,
                    elapsed_seconds=time.perf_counter() - started,
                )
                print("Replayed", condition, corpus, "changed", changed, "/", len(rows), flush=True)
            assert state_digest(model.state_dict()) == before
        report["all_sequences_match"] = all(
            r["changed_sequences"] == 0 for r in report["samples"].values()
        )
        report["limitations"] = [
            "Sample replay is not complete-corpus forward or teacher-forced probability verification.",
            "Runtime/library differences may affect waveform or feature bytes; hash comparisons and sequence deviations are explicit.",
        ]
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("verify", "replay"), default="verify")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b6-e-augmentation-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b6-e-augmentation-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/e-augmentation/result-verification.json"),
    )
    args = parser.parse_args()
    if args.phase == "verify":
        verify(args.results, args.checkpoints, args.output)
    else:
        replay_samples(
            args.results,
            args.checkpoints,
            args.output,
            Path("runs/b6-selected-replay"),
            args.output.parent / "selected-sample-replay.json",
        )
