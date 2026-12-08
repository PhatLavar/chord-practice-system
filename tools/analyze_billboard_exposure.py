"""Replay B13 sampling and summarize saved learning curves without model inference."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from acr.experiments.baselines.mixture import SourceSampler
from verify_frontends import checksum


def analyze():
    archive = Path("runs/imports/b5-billboard-fe-seed20261119-results.zip")
    prior = json.loads(
        Path("reports/baselines/billboard-mixture/result-verification.json").read_text()
    )
    assert prior["status"] == "passed" and checksum(archive) == prior["results_sha256"]
    report = dict(archive_sha256=prior["results_sha256"], runs={})
    setup = json.loads(
        Path("reports/baselines/billboard-mixture/setup-verification.json").read_text()
    )
    with zipfile.ZipFile(archive) as z:
        root = "b5-billboard-fe-seed20261119/"
        assert z.testzip() is None
        inputs = json.loads(z.read(root + "full/billboard/ted/train/inputs.json"))
        units = {"btc": {}, "ted": {}}
        for corpus, meta in inputs["metadata"].items():
            prefix = f"data/processed/whole-record-nnls1/full/{corpus}/"
            index_bytes = z.read(root + "inputs/" + prefix + "index.json")
            assert hashlib.sha256(index_bytes).hexdigest() == meta["artifact_sha256"]["index.json"]
            index = json.loads(index_bytes)
            units["ted"][corpus] = np.array(
                [
                    len(r["tokens"]) - 1
                    for r in index
                    if r["partition"] == "train" and r["tokens"] is not None
                ]
            )
            # Frame pools use the audited setup counts; no local feature bytes are substituted.
            units["btc"][corpus] = np.zeros(
                setup["full_input_checks"]["frame_training_windows"][corpus], dtype=np.int64
            )

        for arm, weights in (
            ("control", dict(guitarset=1, swd=1)),
            ("billboard", dict(guitarset=1, swd=1, billboard=2)),
        ):
            for family, pools in units.items():
                prefix = root + f"full/{arm}/{family}/train/"
                history = json.loads(z.read(prefix + "history.json"))
                run = json.loads(z.read(prefix + "run.json"))
                settings = run["identity"]["effective"]
                sampler = SourceSampler(
                    {c: len(v) for c, v in pools.items()}, list(weights), 20261119, weights
                )
                counts = {c: np.zeros(len(v), dtype=np.int64) for c, v in pools.items()}
                sampled = hashlib.sha256()
                coverage = {}
                rows = {r["update"]: r for r in history}
                for step in range(1, settings["updates"] + 1):
                    draws = sampler.draw(settings["global_batch"])
                    sampled.update(json.dumps(draws, separators=(",", ":")).encode())
                    for c, i in draws:
                        counts[c][i] += 1
                    if step not in rows:
                        continue
                    row = rows[step]
                    assert sampled.hexdigest() == row["sampled_sha256"]
                    for c, n in counts.items():
                        assert int(n.sum()) == row["exposure"][c]["examples"]
                        assert int((n > 0).sum()) == row["exposure"][c]["unique_examples"]
                        if family == "ted":
                            assert int(n @ pools[c]) == row["exposure"][c]["supervised_units"]
                        if (n > 0).all() and c not in coverage:
                            coverage[c] = step
                total_units = sum(v["supervised_units"] for v in history[-1]["exposure"].values())
                report["runs"][arm + "/" + family] = dict(
                    settings=settings,
                    selection_metric=(
                        "equal-G/S Tetrads" if family == "btc" else "equal-G/S token CE"
                    ),
                    best_update=history[-1]["best_update"],
                    pools={
                        c: dict(
                            eligible_examples=len(n),
                            **history[-1]["exposure"][c],
                            coverage_fraction=float((n > 0).mean()),
                            mean_draws_per_example=float(n.mean()),
                            min_draws=int(n.min()),
                            max_draws=int(n.max()),
                            first_logged_full_coverage_update=coverage.get(c),
                            supervised_unit_fraction=history[-1]["exposure"][c]["supervised_units"]
                            / total_units,
                        )
                        for c, n in counts.items()
                    },
                    learning_curve=[
                        {
                            k: row[k]
                            for k in (
                                "update",
                                "learning_rate",
                                "training_loss",
                                "selection",
                                "per_corpus_selection",
                            )
                        }
                        for row in history
                    ],
                )
    report.update(
        status="passed",
        sampler_history_replayed=True,
        limitations=[
            "No model inference or new training; supervised units are frames for BTC and non-PAD tokens for TE-DS.",
            "Coverage is of eligible windows/crops, not all audio, all possible crops or all chord classes.",
            "Training losses average the preceding 100-update random batches, not a fixed train evaluation set.",
            "Frame pool sizes come from audited setup; frame-unit totals are saved logs, not replayed labels. Event token totals are independently replayed.",
            "One seed and reused development splits; no causal attribution from curve trends.",
        ],
    )
    basis = Path("runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip")
    audited = json.loads(Path("reports/baselines/e-augmentation/b18-result.json").read_text())
    assert checksum(basis) == audited["summary"]["input_results_sha256"]
    with zipfile.ZipFile(basis) as z:
        row = json.loads(
            z.read("b16-e-target-policy-full-prefix-seed20261119/full/backoff/train/history.json")
        )[-1]
        report["b16_backoff_basis"] = dict(
            archive_sha256=checksum(basis),
            final_exposure=row["exposure"],
            swd_token_fraction=row["exposure"]["swd"]["supervised_units"]
            / sum(v["supervised_units"] for v in row["exposure"].values()),
            note="B16 cumulative counts copied from its audited history, not sampler-replayed in this B13 analysis.",
        )
    report["source_sha256_lf"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    output = Path("reports/baselines/billboard-mixture/exposure-analysis.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        "Verified four B13 sampler histories/coverage and event token totals; frame-unit totals use saved logs"
    )


if __name__ == "__main__":
    analyze()
