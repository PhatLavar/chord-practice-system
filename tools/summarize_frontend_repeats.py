"""Combine independently verified b11/b12 decisions; never train or select a model."""

import json
from pathlib import Path
import statistics
import zipfile

from acr.data.multicorpus import read
from acr.training.btc import write_json
from verify_frontends import checksum
from verify_mixture import close

FOLDER = Path("reports/baselines/frontend-comparison")
RESULTS = Path("runs/imports/b4-cqt-chroma-fe-paired-seeds-results.zip")
WEIGHTS = RESULTS.with_name(RESULTS.stem + "-checkpoints.zip")
SEEDS = (20261119, 20261120, 20261121)
METRICS = ("root", "majmin", "triads", "tetrads")


def stats(values):
    return dict(values=values, mean=statistics.mean(values), sample_std=statistics.stdev(values))


def summarize():
    historical = read(FOLDER / "result-verification.json")
    reports = {
        20261119: historical,
        **{seed: read(FOLDER / f"repeat-seed{seed}-verification.json") for seed in SEEDS[1:]},
    }
    assert all(report["status"] == "passed" for report in reports.values())
    result_sha, weight_sha = checksum(RESULTS), checksum(WEIGHTS)
    for report in (reports[seed] for seed in SEEDS[1:]):
        assert report["results_sha256"] == result_sha and report["checkpoints_sha256"] == weight_sha
    for suffix, key in (
        ("results.zip", "results_sha256"),
        ("results-checkpoints.zip", "checkpoints_sha256"),
    ):
        assert (
            checksum(Path("runs/imports/b4-cqt-chroma-fe-seed20261119-" + suffix))
            == historical[key]
        )

    groups, rows, diagnostics, byte_differences = {}, [], [], []
    with (
        zipfile.ZipFile(RESULTS) as z,
        zipfile.ZipFile("runs/imports/b4-cqt-chroma-fe-seed20261119-results.zip") as anchor,
    ):
        root = z.namelist()[0].split("/")[0] + "/"
        aroot = anchor.namelist()[0].split("/")[0] + "/"
        get = lambda name: json.loads(z.read(root + name))
        current_sources = get("seed20261120/full/cqt/btc/train/run.json")["identity"][
            "source_sha256_lf"
        ]
        historical_sources = json.loads(anchor.read(aroot + "full/cqt/btc/train/run.json"))[
            "identity"
        ]["source_sha256_lf"]
        production_changes = sorted(
            p
            for p in current_sources.keys() | historical_sources.keys()
            if current_sources.get(p) != historical_sources.get(p)
        )
        assert production_changes == ["src/acr/experiments/baselines/frontends.py"]
        assert get("inputs/reports/baselines/frontend-comparison/comparison.json") == read(
            FOLDER / "comparison.json"
        )
        exported = get("inputs/repeat-summary.json")
        for family in ("btc", "ted"):
            for condition in ("cqt", "chroma"):
                stem = f"full/{condition}/{family}/train/"
                previous = json.loads(anchor.read(aroot + stem + "inputs.json"))
                identities, initial, sampled = [], [], []
                for seed in SEEDS[1:]:
                    prefix = f"seed{seed}/" + stem
                    inputs = get(prefix + "inputs.json")
                    assert inputs == previous
                    run = get(prefix + "run.json")
                    identity = run["identity"]
                    assert identity["plan"].pop("seed") == seed
                    assert identity["frontend"]["plan"].pop("seed") == seed
                    identities.append(identity)
                    initial.append(run["frontend_backbone_sha256"])
                    sampled.append([row["sampled_sha256"] for row in get(prefix + "history.json")])
                assert identities[0] == identities[1] and initial[0] != initial[1]
                assert sampled[0] != sampled[1]
                old_run = json.loads(anchor.read(aroot + stem + "run.json"))
                for corpus in ("guitarset", "swd"):
                    before = old_run["identity"]["cache_metadata_sha256"][corpus][family]
                    after = identities[0]["cache_metadata_sha256"][corpus][family]
                    if before != after:
                        byte_differences.append(
                            dict(
                                condition=condition,
                                family=family,
                                corpus=corpus,
                                historical_sha256=before,
                                current_sha256=after,
                                parsed_metadata_including_feature_hashes_identical=True,
                            )
                        )

        for stage in ("selected", "terminal"):
            for family in ("btc", "ted"):
                for corpus in ("guitarset", "swd", "equal_corpus_mean"):
                    for metric in METRICS:
                        values = {
                            condition: [
                                statistics.mean(
                                    100
                                    * reports[seed]["endpoints"][
                                        f"full/{condition}/{family}/{stage}/{c}"
                                    ]["metrics"][metric]["score"]
                                    for c in (
                                        ("guitarset", "swd")
                                        if corpus == "equal_corpus_mean"
                                        else (corpus,)
                                    )
                                )
                                for seed in SEEDS
                            ]
                            for condition in ("cqt", "chroma")
                        }
                        delta = [
                            b - a for a, b in zip(values["cqt"], values["chroma"], strict=True)
                        ]
                        for scope, start in (("new_two_seeds", 1), ("combined_three_seeds", 0)):
                            entry = dict(
                                **{c: stats(v[start:]) for c, v in values.items()},
                                chroma_minus_cqt=stats(delta[start:]),
                                positive_seeds=sum(v > 0 for v in delta[start:]),
                                negative_seeds=sum(v < 0 for v in delta[start:]),
                            )
                            groups.setdefault(scope, {}).setdefault(stage, {}).setdefault(
                                family, {}
                            ).setdefault(corpus, {})[metric] = entry
                            if start == 1:
                                saved = exported["families"][family][stage][corpus][metric]
                                for key in ("cqt", "chroma", "chroma_minus_cqt"):
                                    for field in ("mean", "sample_std"):
                                        close(entry[key][field], saved[key][field])
                                    for a, b in zip(
                                        entry[key]["values"], saved[key]["values"], strict=True
                                    ):
                                        close(a, b)
                                assert entry["positive_seeds"] == saved["positive_seeds"]
                        if metric == "tetrads":
                            for i, seed in enumerate(SEEDS):
                                rows.append(
                                    dict(
                                        seed=seed,
                                        stage=stage,
                                        family=family,
                                        corpus=corpus,
                                        cqt=values["cqt"][i],
                                        chroma=values["chroma"][i],
                                        delta_points=delta[i],
                                    )
                                )

        for seed in SEEDS:
            archive, prefix = (anchor, aroot) if seed == SEEDS[0] else (z, root + f"seed{seed}/")
            for family in ("btc", "ted"):
                for corpus in ("guitarset", "swd"):
                    row = dict(seed=seed, family=family, corpus=corpus, conditions={})
                    songs = {}
                    for condition in ("cqt", "chroma"):
                        endpoint = reports[seed]["endpoints"][
                            f"full/{condition}/{family}/selected/{corpus}"
                        ]
                        base = prefix + f"full/{condition}/{family}/train/selected/{corpus}/"
                        songs[condition] = json.loads(archive.read(base + "per_song.json"))
                        unknown = sum(
                            float(b) - float(a)
                            for name in archive.namelist()
                            if name.startswith(base) and name.endswith(".lab")
                            for a, b, label in (
                                line.split(maxsplit=2)
                                for line in archive.read(name).decode().splitlines()
                            )
                            if label == "X"
                        )
                        row["conditions"][condition] = dict(
                            segments=endpoint["merged_segments"],
                            segmentation=endpoint["segmentation_duration_weighted"],
                            forced_stops=endpoint["forced_stops"],
                            unknown_duration_percent=100 * unknown / endpoint["seconds"],
                            quality_tetrads={
                                q: (
                                    100 * v["correct_seconds"] / v["eligible_seconds"]
                                    if v["eligible_seconds"]
                                    else None
                                )
                                for q, v in endpoint["quality_tetrads"].items()
                            },
                        )
                    wins = [
                        songs["chroma"][rid]["metrics"]["tetrads"]["score"]
                        - songs["cqt"][rid]["metrics"]["tetrads"]["score"]
                        for rid in songs["cqt"]
                    ]
                    row["recording_wins_losses_ties"] = [
                        sum(v > 0 for v in wins),
                        sum(v < 0 for v in wins),
                        sum(v == 0 for v in wins),
                    ]
                    diagnostics.append(row)

    report = dict(
        date="2026-12-07",
        status="artifact audit and independent scoring passed; checkpoint forward replay reported separately",
        seeds=list(SEEDS),
        new_seeds=list(SEEDS[1:]),
        source_results_sha256=result_sha,
        source_checkpoints_sha256=weight_sha,
        groups=groups,
        tetrads_rows=rows,
        diagnostics=diagnostics,
        metadata_serialization_differences=byte_differences,
        production_changes_from_historical=production_changes,
        cross_seed_matching_inputs_source_runtime_and_distinct_initial_backbones=True,
        historical_parsed_inputs_normalization_references_and_feature_hashes_match=True,
        limits=[
            "Three descriptive seeds on repeatedly used development splits, not significance or independent-test evidence.",
            "Both corpora are jointly trained; per-corpus scores do not replace single-corpus training controls.",
            "Historical seed is explicitly reused; new execution source differs in frontend seed orchestration.",
        ],
    )
    replay_paths = [FOLDER / f"repeat-seed{seed}-checkpoint-replay.json" for seed in SEEDS[1:]]
    if all(path.exists() for path in replay_paths):
        counts = dict(btc=0, ted=0)
        maximum = dict(cqt=0.0, chroma=0.0)
        for seed, path in zip(SEEDS[1:], replay_paths, strict=True):
            replay = read(path)
            assert replay["seed"] == seed and len(replay["families"]) == 4
            assert (
                replay["results_sha256"] == result_sha
                and replay["checkpoints_sha256"] == weight_sha
            )
            for key, row in replay["families"].items():
                assert row["state_unchanged"]
                condition, family = key.split("/")
                for corpus in row["corpora"].values():
                    assert corpus["changed_decisions"] == 0
                    counts[family] += corpus["decisions"]
                    if family == "btc":
                        assert all(value == 0 for value in corpus["score_delta_points"].values())
                        maximum[condition] = max(
                            maximum[condition], corpus["max_absolute_logit_error"]
                        )
        assert counts == dict(btc=147060, ted=664)
        report["status"] = (
            "artifact/protocol audits, independent scoring and eight selected-checkpoint decision replays passed"
        )
        report["checkpoint_replay"] = dict(
            selected_weights=8,
            frame_decisions=counts["btc"],
            event_crop_token_sequences=counts["ted"],
            changed_decisions=0,
            model_states_unchanged=True,
            maximum_absolute_frame_logit_error=maximum,
            report_sha256={path.as_posix(): checksum(path) for path in replay_paths},
            runtime="CPU; frozen validation normalization and previously reconstructed/verified feature recipe; no optimization, reselection or training-data extraction",
            limits="Decoded decisions agree; raw feature bytes and floating-point logits are not universally identical across runtimes.",
        )
    write_json(FOLDER / "repeat-comparison.json", report)
    for row in rows:
        if row["stage"] == "selected":
            print(row, flush=True)
    return report


if __name__ == "__main__":
    summarize()
