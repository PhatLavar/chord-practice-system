"""T1 frozen-teacher baseline: F argmax (A0), count-matched smoothing (S1), F + HMM (H1).

Order (locked): (1) hash-freeze config and code; (2) verify sources and caches, train-only
calibration of lambda and sigma per corpus, dev scoring and the validity check V on Billboard
dev; (3) only if V passed: write the test ledger, then build the Billboard test cache from
local archives (test members only, logged); (4) one scoring run of all arms on the test plus
the lambda curve; (5) receipt files. `--smoke` and `--validity-only` stop before step 3 and
never read a test label.

Run from the repository root:
`python -m acr.experiments.t01.run --output <fresh folder> [--accept-content-equivalent-cache]`.
"""

import argparse
from datetime import datetime, timezone
import io
from pathlib import Path
import subprocess
import time

import mir_eval
import numpy as np
import scipy
import torch

from acr.common.hashing import lf_sha256, sha256_file as sha
from acr.common.io import read_json, write_json, write_rows
from acr.data.billboard import holdout
from acr.decoding import hmm
from acr.decoding.smoothing import smooth_argmax
from acr.evaluation.metrics import frame_agreement, reference_timeline
from acr.experiments.step0 import run as step0
from acr.experiments.t01 import guard, rules
from acr.experiments.t01.scoring import (
    Scorer,
    cluster_bootstrap,
    evaluate,
    gate_view,
    per_song_tetrads,
    support,
)
from acr.verification.archives import passed_records, pinned_archive, selected_checkpoint

PLAN = Path("configs/teachers/t01-frozen-teacher-baseline.json")
OUTPUT = Path("reports/teachers/t01-frozen-teacher-baseline/analysis")
PROTOCOL = "t01-frozen-teacher-baseline-v1"
CORPORA = ("billboard", "guitarset", "swd")
F_PREFIX = "full/billboard/btc/train/"
ARMS = ("A0", "S1", "H1")
PAIRS = [("H1", "A0"), ("H1", "S1")]
SOURCES = (
    "src/acr/experiments/t01/run.py",
    "src/acr/experiments/t01/rules.py",
    "src/acr/experiments/t01/scoring.py",
    "src/acr/experiments/t01/guard.py",
    "src/acr/experiments/step0/run.py",
    "src/acr/data/billboard/holdout.py",
    "src/acr/data/chroma.py",
    "src/acr/decoding/hmm.py",
    "src/acr/decoding/smoothing.py",
    "src/acr/evaluation/agreement.py",
    "src/acr/evaluation/metrics.py",
    "src/acr/evaluation/quality.py",
    "src/acr/models/btc.py",
    "src/acr/teachers/frame.py",
    "src/acr/verification/archives.py",
    "src/acr/verification/gates.py",
    "src/acr/verification/identity.py",
)


def log(*values):
    print(*values, flush=True)


def cache_member(corpus):
    return f"inputs/data/processed/whole-record-nnls1/full/{corpus}/"


def corpus_plan(plan, cache):
    """The Step 0 helper view (`sources.cache`, `data.frame_*`) of one corpus cache."""
    return dict(
        sources=dict(cache=str(cache)),
        data=dict(
            frame_stride=plan["data"]["frame_stride"],
            frame_hop_seconds=plan["data"]["frame_hop_seconds"],
        ),
    )


def check_pins(plan):
    s = plan["sources"]
    for key in ("billboard_split", "swd_split", "guitarset_split", "step0_summary"):
        if lf_sha256(s[key]) != s[key + "_sha256_lf"]:
            raise ValueError("Pinned source changed: " + s[key])
    for key in ("billboard_labels", "billboard_features"):
        if sha(s[key]) != s[key + "_sha256"]:
            raise ValueError("Pinned raw archive changed: " + s[key])


def load_sources(plan):
    """B13 export: F selection pin, normalization, per-corpus cache metadata and dev exports."""
    s = plan["sources"]
    (verified,) = passed_records([(s["b13_verification"], "passed")])
    b13 = pinned_archive(s["b13_results"], s["b13_root"], verified)
    metrics = selected_checkpoint(b13, F_PREFIX, verified["weights"][s["f_weight_pin"]], "F")
    normalization = b13.json(F_PREFIX + "inputs.json")["normalization"]
    corpora = {}
    for corpus in CORPORA:
        metadata = b13.json(cache_member(corpus) + "metadata.json")
        references = b13.json(cache_member(corpus) + "references.json")
        roles = metadata["identity"]["roles"]
        train = sorted(r for r, role in roles.items() if role == "train")
        dev = sorted(r for r, role in roles.items() if role == "validation")
        spec = plan["data"][corpus]
        if (
            len(train) != spec["train_recordings"]
            or len(dev) != spec["validation_recordings"]
            or set(roles.values()) != {"train", "validation"}
        ):
            raise ValueError("Unexpected B13 cohort for " + corpus)
        folder = F_PREFIX + "selected/" + corpus + "/"
        if b13.names(folder, ".npz") != set(dev):
            raise ValueError("Missing or unexpected recorded F dev exports: " + corpus)
        frames = {}
        for rid in dev:
            with np.load(io.BytesIO(b13.raw(folder + rid + ".npz"))) as a:
                frames[rid] = {k: a[k] for k in a.files}
        corpora[corpus] = dict(
            metadata=metadata,
            references=references,
            train=train,
            dev=dev,
            recorded=dict(
                frames=frames,
                tetrads=100 * metrics["selected"][corpus]["metrics"]["tetrads"]["score"],
            ),
        )
    return dict(b13=b13, normalization=normalization, corpora=corpora)


def check_caches(plan, sources, accept_content):
    reports = {}
    for corpus in CORPORA:
        cache = plan["sources"]["caches"][corpus]
        reports[corpus] = step0.check_cache(
            corpus_plan(plan, cache), sources["corpora"][corpus], accept_content
        )
    return reports


def song(plan, cache, rid, normalization, duration, model):
    times, x, y, coverage = step0.features(corpus_plan(plan, cache), rid, normalization, duration)
    return dict(
        log_probs=step0.log_posteriors(model, x),
        times=times,
        y=y,
        coverage=coverage,
        duration=duration,
    )


def decode(item, parameters, grid=()):
    """Timelines of every arm (and lambda-grid D1 paths) for one song; no labels used."""
    log_probs = item["log_probs"]
    argmax = log_probs.argmax(1)
    paths = hmm.viterbi_penalty(log_probs, [*grid, parameters["lambda"]])
    result = dict(
        A0=step0.merged(item, argmax),
        S1=step0.merged(item, smooth_argmax(log_probs, parameters["sigma"])),
        H1=step0.merged(item, paths[-1]),
    )
    for value, path in zip(grid, paths[:-1]):
        result[f"D1@{value:g}"] = step0.merged(item, path)
    return result, argmax


def score_split(name, scorer, timelines, units, plan):
    """Pooled results and the paired cluster bootstrap of every arm in `timelines`."""
    tolerance = plan["metrics"]["gate_boundary_tolerance_seconds"]
    per_song, pooled = {}, {}
    for arm in sorted(timelines):
        per_song[arm], pooled[arm] = evaluate(scorer, timelines[arm])
    log(name, {arm: round(pooled[arm]["tetrads"], 4) for arm in ARMS})
    return (
        dict(
            systems=pooled,
            gate_views={arm: gate_view(pooled[arm], tolerance) for arm in pooled},
            bootstrap=cluster_bootstrap(
                {arm: per_song[arm] for arm in ARMS}, units, PAIRS, plan["bootstrap"], tolerance
            ),
        ),
        per_song,
    )


def lab(intervals, labels):
    return "".join(f"{a!r} {b!r} {label}\n" for (a, b), label in zip(intervals, labels))


def write_outputs(output, summary, recordings, curve, table, timelines, run):
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_rows(output / "recordings.csv", recordings)
    write_rows(output / "main-table.csv", table)
    if curve:
        write_rows(output / "lambda-curve.csv", curve)
    for rid, arms in timelines.items():
        folder = output / "timelines" / rid
        folder.mkdir(parents=True)
        for arm, (intervals, labels) in arms.items():
            (folder / (arm + ".lab")).write_text(lab(intervals, labels), encoding="utf-8")
    run["artifact_sha256"] = {
        p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob("*")) if p.is_file()
    }
    write_json(output / "run.json", run)


def table_rows(split, systems, tolerances, label=None):
    rows = []
    for arm, pooled in systems.items():
        row = dict(split=split, arm=arm, source=label or "this run")
        for name in ("root", "majmin", "triads", "sevenths", "tetrads"):
            row[name] = pooled.get(name)
        for tolerance in tolerances:
            row[f"boundary_f1_{tolerance}"] = 100 * pooled[f"boundary_{tolerance}"]["f1"]
        for name in ("over", "under", "seg", "changes_per_song", "reference_changes_per_song"):
            row[name] = pooled.get(name)
        rows.append(row)
    return rows


def main(plan_path, output, accept_content=False, smoke=None, validity_only=False):
    plan = read_json(plan_path)
    if plan["protocol"] != PROTOCOL:
        raise ValueError("Unexpected protocol")
    output = Path(output)
    full = not smoke and not validity_only
    if full:
        guard.preflight(plan, output)
    elif output.exists():
        raise FileExistsError("Preserve previous analyses; choose a fresh output path")

    # (1) Hash-freeze config and code.
    frozen = dict(
        plan_sha256=sha(plan_path),
        source_sha256_lf={p: lf_sha256(p) for p in SOURCES},
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    )
    torch.set_num_threads(4)
    started = time.perf_counter()
    check_pins(plan)
    step0_summary = read_json(plan["sources"]["step0_summary"])

    # (2) Sources, caches, train calibration, dev scoring, validity.
    sources = load_sources(plan)
    model, f_identity = step0.load_f(plan, sources["normalization"])
    cache_reports = check_caches(plan, sources, accept_content)
    log("Caches accepted by", {c: r["accepted_by"] for c, r in cache_reports.items()})
    test_ids = holdout.representatives(plan["sources"]["billboard_split"], "test")
    if len(test_ids) != plan["data"]["billboard"]["test_recordings"]:
        raise ValueError("Unexpected Billboard test representative count")
    missing = holdout.missing_members(test_ids)
    log("Billboard test members missing (names only):", missing)
    if missing["labels"] or missing["features"]:
        raise FileNotFoundError("STOP: Billboard test members missing locally: " + str(missing))

    sel, tolerances = plan["selection"], plan["metrics"]["boundary_tolerances_seconds"]
    grid = [float(v) for v in sel["lambda_grid"]]
    normalization = sources["normalization"]
    calibration, parameters, splits, per_song_all = {}, {}, {}, {}
    replay, rarity = {}, None
    for corpus in CORPORA:
        data = sources["corpora"][corpus]
        cache = plan["sources"]["caches"][corpus]
        train_ids, dev_ids = data["train"], data["dev"]
        if smoke:
            train_ids, dev_ids = train_ids[: smoke[0]], dev_ids[: smoke[1]]
        references = data["references"]
        train = []
        for number, rid in enumerate(train_ids, 1):
            item = song(plan, cache, rid, normalization, references[rid]["duration"], model)
            train.append((item["log_probs"].astype(np.float32), item["y"]))
            if number % 50 == 0:
                log("Train F inference", corpus, number, "/", len(train_ids))
        calibration[corpus] = dict(
            train_recordings=len(train),
            train_reference_changes=rules.reference_changes(train),
            lambda_count=rules.calibrate(train, "viterbi", grid, sel),
            sigma=rules.calibrate(train, "smooth", sel["sigma_grid_frames"], sel),
        )
        del train
        log(
            "Calibration",
            corpus,
            calibration[corpus]["lambda_count"]["status"],
            calibration[corpus]["lambda_count"]["penalty"],
            calibration[corpus]["sigma"]["status"],
            calibration[corpus]["sigma"]["penalty"],
            round(time.perf_counter() - started, 1),
            "s",
        )
        parameters[corpus] = dict(
            **{"lambda": calibration[corpus]["lambda_count"]["penalty"]},
            sigma=calibration[corpus]["sigma"]["penalty"],
        )
        if None in parameters[corpus].values():
            continue

        timelines, same, covered = {}, 0.0, 0.0
        for rid in dev_ids:
            item = song(plan, cache, rid, normalization, references[rid]["duration"], model)
            recorded = data["recorded"]["frames"][rid]
            if not np.array_equal(item["times"], recorded["times"]) or not np.isclose(
                item["coverage"], float(recorded["coverage_end"]), atol=1e-9, rtol=0
            ):
                raise ValueError("Dev frame grid differs from the recorded F export: " + rid)
            arms, argmax = decode(item, parameters[corpus], grid if corpus == "billboard" else ())
            a, b = frame_agreement(
                argmax, recorded["btc_prediction"], item["times"], item["coverage"]
            )
            same, covered = same + a, covered + b
            for arm, value in arms.items():
                timelines.setdefault(arm, {})[rid] = value
        rarity_corpus, counts = support(
            references, data["train"], dev_ids, plan["metrics"]["rare_fraction"]
        )
        if corpus == "billboard":
            rarity = rarity_corpus
        units = rules.units(corpus, dev_ids, plan["sources"]["swd_split"])
        splits[corpus + "_dev"], per_song_all[corpus + "_dev"] = score_split(
            corpus + "_dev",
            Scorer(references, counts, tolerances),
            timelines,
            units,
            plan,
        )
        replay[corpus] = dict(
            frame_agreement=same / covered,
            a0_tetrads=splits[corpus + "_dev"]["systems"]["A0"]["tetrads"],
            recorded_tetrads=data["recorded"]["tetrads"],
        )

    unmatched = [
        f"{corpus}:{key}"
        for corpus in CORPORA
        for key in ("lambda_count", "sigma")
        if calibration[corpus][key]["status"] != "matched"
    ]
    if unmatched:
        validity = dict(passed=False, reason="calibration unmatched: " + ", ".join(unmatched))
    else:
        validity = rules.validity(
            replay["billboard"]["frame_agreement"],
            replay["billboard"]["a0_tetrads"],
            splits["billboard_dev"]["systems"]["H1"]["tetrads"],
            parameters["billboard"]["lambda"],
            plan["validity"],
        )
    log("Validity", validity)

    summary = dict(
        protocol=PROTOCOL,
        smoke=dict(train=smoke[0], dev=smoke[1]) if smoke else None,
        validity_only=validity_only,
        cache=cache_reports,
        test_members_missing_names_only=missing,
        calibration=calibration,
        parameters=parameters,
        validity=validity,
        replay=replay,
        billboard_train_rarity=rarity,
        step0_dev_reference_rows={k: step0_summary["systems"][k] for k in ("E13", "B21B")},
        splits=splits,
        exposure=dict(
            billboard_dev="exposed development (Step 0)",
            billboard_test="held-out, one shot; the only gated split",
            guitarset_dev="selection-exposed dev (F's checkpoint-selection set); report only",
            swd_dev="selection-exposed dev (F's selection set); report only",
        ),
        test_opened=False,
    )
    run = dict(
        protocol=PROTOCOL,
        frozen=frozen,
        accept_content_equivalent_cache=accept_content,
        f=f_identity,
        consumed_b13=sources["b13"].consumed,
        runtime=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            mir_eval=mir_eval.__version__,
            threads=torch.get_num_threads(),
        ),
    )
    curve = []
    table = []
    for name, split in splits.items():
        table += table_rows(
            name + (" (selection-exposed dev)" if not name.startswith("billboard") else ""),
            {arm: split["systems"][arm] for arm in ARMS},
            tolerances,
        )
    table += table_rows(
        "billboard_dev",
        summary["step0_dev_reference_rows"],
        tolerances,
        "recorded Step 0 dev numbers",
    )

    def finish(status, timelines=None):
        summary["status"] = status
        run["status"] = status
        run["seconds"] = time.perf_counter() - started
        recordings = [
            dict(split=name, system=arm, **row)
            for name, arms in per_song_all.items()
            for arm, rows in arms.items()
            for row in rows
        ]
        write_outputs(output, summary, recordings, curve, table, timelines or {}, run)
        log("Status", status, "->", output.as_posix())
        return summary

    if "billboard_dev" in splits:
        curve = lambda_curve(calibration["billboard"], splits["billboard_dev"], grid, None)
    status = guard.before_test(
        smoke=bool(smoke),
        validity_only=validity_only,
        unmatched=bool(unmatched),
        valid=validity["passed"],
        elapsed_seconds=time.perf_counter() - started,
        cap_hours=plan["budget"]["max_cpu_hours"],
    )
    if status != "open_test":
        return finish(status)

    # (3) Open the test exactly once: ledger first, then the test cache (test members only).
    frozen_parameters = dict(
        parameters=parameters,
        lambda_grid=grid,
        normalization=normalization,
        f_state_sha256=f_identity["state_sha256"],
    )
    parameters_hash = guard.parameters_sha256(frozen_parameters)
    ledger = guard.open_test(
        plan,
        dict(
            protocol=PROTOCOL,
            opened_at=datetime.now(timezone.utc).isoformat(),
            output=output.as_posix(),
            frozen=frozen,
            frozen_parameters=frozen_parameters,
            frozen_parameters_sha256=parameters_hash,
            validity=validity,
            test_recordings=test_ids,
        ),
    )
    summary["test_opened"] = True
    summary["test_ledger"] = ledger.as_posix()
    test_cache = Path(plan["data"]["billboard"]["test_cache"])
    test_meta = holdout.build(test_ids, test_cache, PROTOCOL + " Billboard test", log)
    test_references = read_json(test_cache / "references.json")

    # (4) One scoring run of all arms and the lambda curve on the test.
    timelines = {}
    for number, rid in enumerate(test_ids, 1):
        item = song(plan, test_cache, rid, normalization, test_references[rid]["duration"], model)
        arms, _ = decode(item, parameters["billboard"], grid)
        for arm, value in arms.items():
            timelines.setdefault(arm, {})[rid] = value
        if number % 25 == 0:
            log("Test F inference", number, "/", len(test_ids))
    train_references = sources["corpora"]["billboard"]["references"]
    _, counts = support(
        {**train_references, **test_references},
        sources["corpora"]["billboard"]["train"],
        test_ids,
        plan["metrics"]["rare_fraction"],
    )
    splits["billboard_test"], per_song_all["billboard_test"] = score_split(
        "billboard_test",
        Scorer(test_references, counts, tolerances),
        timelines,
        rules.units("billboard", test_ids),
        plan,
    )
    test = splits["billboard_test"]
    delta = rules.deltas(test["gate_views"], test["bootstrap"]["paired"]["H1-A0"]["boundary_f1"])
    summary["gate"] = dict(deltas=delta, **rules.outcome(True, delta, plan["gate"]))
    per_song = {arm: per_song_tetrads(per_song_all["billboard_test"][arm]) for arm in ("A0", "H1")}
    choice = rules.timeline_songs(
        test_ids,
        {
            rid: None if per_song["H1"][rid] is None else per_song["H1"][rid] - per_song["A0"][rid]
            for rid in test_ids
        },
    )
    summary["timelines"] = choice
    chosen = {}
    for rid in sorted({choice["first"], choice["median"]}):
        chosen[rid] = dict(reference=reference_timeline(test_references[rid]))
        for arm in ARMS:
            chosen[rid][arm] = timelines[arm][rid]
    curve = lambda_curve(calibration["billboard"], splits["billboard_dev"], grid, test)
    table += table_rows("billboard_test", {arm: test["systems"][arm] for arm in ARMS}, tolerances)
    summary["test_cache"] = dict(
        path=test_cache.as_posix(),
        recordings=len(test_meta["roster"]),
        label_members_read=len(read_json(test_cache / "members-read.json")),
        artifact_sha256=test_meta["artifact_sha256"],
    )
    if guard.parameters_sha256(frozen_parameters) != parameters_hash:
        raise AssertionError("Frozen parameters changed after the test was opened")
    summary["frozen_parameters_sha256"] = parameters_hash
    summary["limitations"] = [
        "One frozen F, one shot on Billboard test; CIs are a paired cluster bootstrap, not significance.",
        "lambda and sigma are calibrated on in-sample train posteriors (assumption A2).",
        "GuitarSet/SWD are F's selection sets: selection-exposed dev, report only.",
        "Test lambda-curve points are report-only (D6); no lambda is chosen from them.",
    ]
    return finish("complete", chosen)


def lambda_curve(calibration, dev, grid, test):
    """Billboard lambda curve: train changes (grid stage), dev and (report-only) test scores."""
    trace = {row["penalty"]: row["changes"] for row in calibration["lambda_count"]["trace"]}
    rows = []
    points = [(value, f"D1@{value:g}", False) for value in grid]
    points.append((calibration["lambda_count"]["penalty"], "H1", True))
    for value, arm, marked in points:
        row = dict(
            **{"lambda": value},
            lambda_count=marked,
            train_changes=trace.get(value),
            train_reference_changes=calibration["train_reference_changes"],
        )
        for name, split in (("dev", dev), ("test", test)):
            pooled = split["systems"][arm] if split else None
            row[name + "_tetrads"] = pooled["tetrads"] if pooled else None
            row[name + "_boundary_f1_0.2"] = 100 * pooled["boundary_0.2"]["f1"] if pooled else None
            row[name + "_over"] = pooled["over"] if pooled else None
            row[name + "_under"] = pooled["under"] if pooled else None
            row[name + "_changes_per_song"] = pooled["changes_per_song"] if pooled else None
        row["test_report_only"] = True
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--accept-content-equivalent-cache",
        action="store_true",
        help="PhatLavar standing decision: accept NPZ byte-hash mismatches if content checks pass",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=int, nargs=2, metavar=("TRAIN", "DEV"))
    mode.add_argument(
        "--validity-only",
        action="store_true",
        help="Full train/dev calibration, dev scoring and V; never opens the test",
    )
    args = parser.parse_args()
    main(
        args.plan,
        args.output,
        args.accept_content_equivalent_cache,
        args.smoke,
        args.validity_only,
    )
