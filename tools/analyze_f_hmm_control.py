"""Step 0: frozen B13 F + fixed-penalty Viterbi vs recorded E timelines (CPU, no training).

Order: verify archives and the frozen F, verify the local Billboard cache against B13
metadata, F inference on dev, replay STOP check, train-only lambda calibration, dev
decoding (H1, H2, D1, D2), one evaluator for all arms, locked gate, paired bootstrap.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import mir_eval
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_billboard_teachers import boundary_rates, quality_rows, reference_timeline
from analyze_eos_errors import match_boundaries
from verify_frontends import safe_members
from verify_mixture import state_digest

from acr.evaluation import hmm
from acr.evaluation.agreement import (
    continuous,
    decisions,
    quality_support,
    read_lab,
    scoring_slices,
    sha,
    write_json,
    write_rows,
)
from acr.evaluation.intervals import METRICS, score
from acr.models.btc import BTCFrame, btc_symbols, predict_frames, verify_vendor
from acr.vocabulary import QUALITIES

PLAN = Path("configs/baselines/step0-f-hmm-control.json")
OUTPUT = Path("reports/baselines/step0-f-hmm-control/analysis")
PROTOCOL = "step0-f-hmm-control-v1"
CACHE_MEMBER = "inputs/data/processed/whole-record-nnls1/full/billboard/"
JSON_ARTIFACTS = ("references.json", "index.json", "audio.json")


class CacheMismatch(RuntimeError):
    pass


def lf_sha(content):
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


class Archive:
    """Read manifest-pinned members of one exported result ZIP."""

    def __init__(self, path, root, expected_sha):
        if sha(path) != expected_sha:
            raise ValueError("Archive differs from its verification record: " + str(path))
        self.zip = zipfile.ZipFile(path)
        if safe_members(self.zip) != root:
            raise ValueError("Unexpected archive root: " + str(path))
        self.root = root
        self.manifest = json.loads(self.zip.read(root + "export_manifest.json"))
        self.consumed = {}

    def raw(self, name):
        content = self.zip.read(self.root + name)
        if hashlib.sha256(content).hexdigest() != self.manifest[name]:
            raise ValueError("Consumed export member changed: " + name)
        self.consumed[name] = self.manifest[name]
        return content

    def json(self, name):
        return json.loads(self.raw(name))

    def names(self, prefix, suffix):
        return {
            n.removeprefix(prefix).removesuffix(suffix)
            for n in self.manifest
            if n.startswith(prefix) and n.endswith(suffix)
        }


def load_sources(plan):
    """Recorded B13 F/E13 and B21-B dev timelines plus the B13 cohort; no model forward."""
    s = plan["sources"]
    b13_verified = json.loads(Path(s["b13_verification"]).read_text(encoding="utf-8"))
    b21_verified = json.loads(Path(s["b21_verification"]).read_text(encoding="utf-8"))
    if b13_verified["status"] != "passed" or b21_verified["status"] != "passed verification":
        raise ValueError("Source verification has not passed")
    b13 = Archive(s["b13_results"], s["b13_root"], b13_verified["results_sha256"])
    b21 = Archive(s["b21_results"], s["b21_root"], b21_verified["results_sha256"])
    references = b13.json(CACHE_MEMBER + "references.json")
    metadata = b13.json(CACHE_MEMBER + "metadata.json")
    roles = metadata["identity"]["roles"]
    train = sorted(r for r, role in roles.items() if role == "train")
    dev = sorted(r for r, role in roles.items() if role == "validation")
    if (
        len(train) != plan["data"]["train_recordings"]
        or len(dev) != plan["data"]["validation_recordings"]
    ):
        raise ValueError("Unexpected B13 representative cohort")
    if b21.raw(CACHE_MEMBER + "references.json") != b13.raw(CACHE_MEMBER + "references.json"):
        raise ValueError("B21 and B13 Billboard references differ")

    timelines, recorded = {}, {}
    for name, archive, prefix, pin in (
        ("F", b13, "full/billboard/btc/train/", b13_verified["weights"]["billboard/btc"]),
        ("E13", b13, "full/billboard/ted/train/", b13_verified["weights"]["billboard/ted"]),
        (
            "B21B",
            b21,
            f"full/{s['b21_arm']}/train/",
            b21_verified["weights"][s["b21_arm"]],
        ),
    ):
        metrics = archive.json(prefix + "metrics.json")
        run = archive.json(prefix + "run.json")
        update = pin.get("update", pin.get("selected_update"))
        if (
            run["status"] != "complete"
            or metrics["selected_state_sha256"] != pin["state_sha256"]
            or metrics["selected_update"] != update
        ):
            raise ValueError("Selected checkpoint differs from verification: " + name)
        folder = prefix + "selected/billboard/"
        if archive.names(folder, ".lab") != set(dev):
            raise ValueError("Missing or unexpected selected dev timelines: " + name)
        timelines[name] = {rid: read_lab(archive.raw(folder + rid + ".lab")) for rid in dev}
        if name == "F":
            recorded["metrics"] = metrics["selected"]["billboard"]["metrics"]
            recorded["normalization"] = archive.json(prefix + "inputs.json")["normalization"]
            recorded["frames"] = {}
            for rid in dev:
                with np.load(io.BytesIO(archive.raw(folder + rid + ".npz"))) as a:
                    recorded["frames"][rid] = {k: a[k] for k in a.files}
    return dict(
        b13=b13,
        b21=b21,
        references=references,
        metadata=metadata,
        roles=roles,
        train=train,
        dev=dev,
        timelines=timelines,
        recorded=recorded,
    )


def load_f(plan, normalization):
    s = plan["sources"]
    verified = json.loads(Path(s["b13_verification"]).read_text(encoding="utf-8"))
    pin = verified["weights"][s["f_weight_pin"]]
    bundle = Archive(s["f_bundle"], s["b13_root"], s["f_bundle_sha256"])
    prefix = "full/billboard/btc/train/"
    run = bundle.json(prefix + "run.json")
    if bundle.json(prefix + "inputs.json")["normalization"] != normalization:
        raise ValueError("F bundle normalization differs from the B13 export")
    payload = bundle.zip.read(bundle.root + prefix + "best.pt")
    if hashlib.sha256(payload).hexdigest() != s["f_checkpoint_sha256"]:
        raise ValueError("Frozen F checkpoint bytes changed")
    verify_vendor()
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    model = BTCFrame(run["identity"]["frontend"]["model_config"])
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    if state_digest(model.state_dict()) != pin["state_sha256"] or saved["update"] != pin["update"]:
        raise ValueError("Frozen F state differs from B13 verification")
    return model, dict(
        bundle_sha256=s["f_bundle_sha256"],
        checkpoint_sha256=s["f_checkpoint_sha256"],
        state_sha256=pin["state_sha256"],
        update=pin["update"],
        consumed=bundle.consumed,
    )


def check_cache(plan, sources, accept_content):
    """Byte-level match to B13 cache metadata; content evidence recorded either way."""
    cache = Path(plan["sources"]["cache"])
    local = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    exported = sources["metadata"]
    identity = {
        key: local["identity"][key] == exported["identity"][key]
        for key in ("protocol", "corpus", "smoke", "roles", "sources", "source_sha256_lf")
    }
    tools = {k: v for k, v in local["identity"]["tools"].items() if k != "transform_sha256"}
    identity["tools_except_transform"] = tools == {
        k: v for k, v in exported["identity"]["tools"].items() if k != "transform_sha256"
    }
    json_lf = {
        name: lf_sha((cache / name).read_bytes()) == exported["artifact_sha256"][name]
        for name in JSON_ARTIFACTS
    }
    npz = sorted(n for n in exported["artifact_sha256"] if n.endswith(".npz"))
    byte_mismatch = [n for n in npz if sha(cache / n) != exported["artifact_sha256"][n]]
    local_sealed = all(sha(cache / n) == h for n, h in local["artifact_sha256"].items())
    content = 0
    for rid in sources["dev"]:
        with np.load(cache / (rid + ".npz"), allow_pickle=False) as a:
            stride = plan["data"]["frame_stride"]
            frames = sources["recorded"]["frames"][rid]
            content += int(
                np.array_equal(a["times"][::stride], frames["times"])
                and np.array_equal(a["y"][::stride], frames["reference"])
            )
    report = dict(
        cache=cache.as_posix(),
        status=local["status"],
        identity_match=identity,
        json_artifacts_match_after_lf=json_lf,
        npz_artifacts=len(npz),
        npz_byte_mismatches=len(byte_mismatch),
        local_metadata_seals_local_files=local_sealed,
        dev_times_and_frame_labels_equal_recorded_export=content,
        dev_recordings=len(sources["dev"]),
        local_numpy=local.get("numpy"),
        exported_numpy=exported.get("numpy"),
        accepted_by="byte_sha256",
    )
    structural = (
        local["status"] == "complete"
        and all(identity.values())
        and all(json_lf.values())
        and local_sealed
        and content == len(sources["dev"])
    )
    if not structural:
        raise CacheMismatch(json.dumps(report, indent=2))
    if byte_mismatch:
        if not accept_content:
            raise CacheMismatch(
                "Local Billboard NPZ bytes do not match B13 cache metadata hashes. "
                "STOP per human constraint; rerun only with explicit human approval of "
                "--accept-content-equivalent-cache.\n" + json.dumps(report, indent=2)
            )
        report["accepted_by"] = "content_equivalence_human_flag"
    return report


def features(plan, rid, normalization, duration):
    stride = plan["data"]["frame_stride"]
    path = Path(plan["sources"]["cache"]) / (rid + ".npz")
    with np.load(path, allow_pickle=False) as a:
        times, x, y = a["times"][::stride], a["x"][::stride], a["y"][::stride]
    coverage = min(duration, float(times[-1]) + plan["data"]["frame_hop_seconds"])
    x = ((x - normalization["mean"]) / normalization["std"]).astype(np.float32)
    return times, x, y, coverage


def log_posteriors(model, x):
    logits = predict_frames(model, x)
    if logits.shape != (170, len(x)) or not torch.isfinite(logits).all():
        raise ValueError("F did not return a finite logit for every frame")
    return torch.log_softmax(logits.double(), dim=0).T.numpy()


def symbols(path):
    return btc_symbols(torch.as_tensor(path, dtype=torch.long))


def merged(song, path):
    intervals, labels = hmm.frame_timeline(
        song["times"], song["coverage"], symbols(path), song["duration"]
    )
    return continuous(intervals, labels, song["duration"])


def boundaries(intervals):
    return len(intervals) - 1


class SongScorer:
    """One evaluator for every arm: B13 audit helpers on full raw-reference timelines."""

    def __init__(self, references, roles, plan):
        self.references = references
        self.tolerances = plan["metrics"]["boundary_tolerances_seconds"]
        _, support = quality_support(references, roles, plan["metrics"]["rare_fraction"])
        self.support = {
            row["quality"]: row["recordings"] for row in support if row["partition"] == "validation"
        }
        self.cache = {}

    def __call__(self, rid, intervals, labels):
        reference = self.references[rid]
        duration = reference["duration"]
        pi, pl = continuous(intervals, labels, duration)
        if rid not in self.cache:
            self.cache[rid] = reference_timeline(reference)
        ri, rl = self.cache[rid]
        measured = score(ri, rl, pi, pl)["metrics"]
        row = dict(recording=rid, duration=duration, internal_boundaries=boundaries(pi))
        for name in METRICS:
            row[name + "_correct"] = measured[name]["correct_seconds"]
            row[name + "_eligible"] = measured[name]["eligible_seconds"]
        for tolerance in self.tolerances:
            counts = match_boundaries(ri[1:, 0], pi[1:, 0], tolerance)
            for key in ("reference", "predicted", "matched", "absolute_error_seconds"):
                row[f"boundary_{tolerance}_{key}"] = counts[key]
        for name in ("over", "under"):
            row[name + "_weighted"] = (
                float(getattr(mir_eval.chord, name + "seg")(ri, pi)) * duration
            )
        decision = decisions(pi, pl, pi, pl, duration)
        sliced = scoring_slices(decision, reference)
        return row, {k: sliced[k] for k in ("seconds", "truth", "quality", "F")}


def pool(rows, slices, scorer, tolerances):
    total = Counter()
    for row in rows:
        total.update({k: v for k, v in row.items() if k != "recording"})
    seconds = total["duration"]
    result = dict(
        recordings=len(rows),
        seconds=seconds,
        changes_per_song=total["internal_boundaries"] / len(rows),
        internal_boundaries=total["internal_boundaries"],
    )
    for name in METRICS:
        result[name] = 100 * total[name + "_correct"] / total[name + "_eligible"]
    for tolerance in tolerances:
        counts = Counter(
            {
                k: total[f"boundary_{tolerance}_{k}"]
                for k in ("reference", "predicted", "matched", "absolute_error_seconds")
            }
        )
        counts["missed"] = counts["reference"] - counts["matched"]
        counts["extra"] = counts["predicted"] - counts["matched"]
        result[f"boundary_{tolerance}"] = boundary_rates(counts)
    result["over"] = 100 * total["over_weighted"] / seconds
    result["under"] = 100 * total["under_weighted"] / seconds
    result["seg"] = hmm.seg(result["over"], result["under"])
    if slices:
        combined = {k: np.concatenate([s[k] for s in slices]) for k in slices[0]}
        result["quality_recall"] = {
            row["quality"]: row["complete_recall"]
            for row in quality_rows("", "F", combined, scorer.support)
        }
    return result


def gate_view(pooled, tolerance):
    return dict(
        tetrads=pooled["tetrads"],
        boundary_f1=100 * pooled[f"boundary_{tolerance}"]["f1"],
        over=pooled["over"],
        under=pooled["under"],
    )


def bootstrap(per_song, pairs, plan, tolerance):
    """Paired recording bootstrap of pooled gate quantities; descriptive only."""
    spec = plan["bootstrap"]
    names = sorted(per_song)
    order = [r["recording"] for r in per_song[names[0]]]
    keys = (
        "tetrads_correct",
        "tetrads_eligible",
        f"boundary_{tolerance}_matched",
        f"boundary_{tolerance}_reference",
        f"boundary_{tolerance}_predicted",
        "over_weighted",
        "under_weighted",
        "duration",
    )
    stats = {}
    for name in names:
        if [r["recording"] for r in per_song[name]] != order:
            raise ValueError("Bootstrap requires paired recordings")
        stats[name] = np.array([[r[k] for k in keys] for r in per_song[name]], dtype=float)
    rng = np.random.default_rng(spec["seed"])
    weights = np.zeros((spec["resamples"], len(order)))
    for i, draw in enumerate(rng.integers(0, len(order), size=(spec["resamples"], len(order)))):
        weights[i] = np.bincount(draw, minlength=len(order))

    def view(name):
        s = weights @ stats[name]
        over, under = 100 * s[:, 5] / s[:, 7], 100 * s[:, 6] / s[:, 7]
        return dict(
            tetrads=100 * s[:, 0] / s[:, 1],
            boundary_f1=100 * 2 * s[:, 2] / (s[:, 3] + s[:, 4]),
            over=over,
            under=under,
            seg=np.minimum(over, under),
        )

    views = {name: view(name) for name in names}
    low, high = spec["interval"]
    result = {}
    for a, b in pairs:
        result[f"{a}-{b}"] = {
            key: [
                float(np.percentile(views[a][key] - views[b][key], low)),
                float(np.percentile(views[a][key] - views[b][key], high)),
            ]
            for key in views[a]
        }
    return result


def analyze(plan, train, dev, comparators, scorer, recorded, log=print):
    """Core analysis on in-memory arrays. Dev reference labels enter only via `scorer`.

    train: list of (log_probs, reference_frame_labels). dev: rid -> dict(log_probs, times,
    coverage, duration). comparators: name -> rid -> (intervals, labels). recorded: dict with
    `ids` rid -> recorded F frame ids and `tetrads` recorded F Tetrads (points) on the same rids.
    """
    sel, margins = plan["selection"], plan["gate"]
    tolerance = plan["metrics"]["gate_boundary_tolerance_seconds"]
    tolerances = plan["metrics"]["boundary_tolerances_seconds"]
    rids = sorted(dev)
    per_song, pooled = {}, {}

    def evaluate(name, timelines):
        rows, slices = [], []
        for rid in rids:
            row, sliced = scorer(rid, *timelines[rid])
            rows.append(row)
            slices.append(sliced)
        per_song[name] = rows
        pooled[name] = pool(rows, slices, scorer, tolerances)
        log(name, {k: pooled[name][k] for k in ("tetrads", "over", "under", "changes_per_song")})

    # A0 replay check before any decoding choice.
    argmax = {rid: dev[rid]["log_probs"].argmax(1) for rid in rids}
    same = total = 0.0
    for rid in rids:
        a, b = hmm.frame_agreement(
            argmax[rid], recorded["ids"][rid], dev[rid]["times"], dev[rid]["coverage"]
        )
        same, total = same + a, total + b
    evaluate("A0", {rid: merged(dev[rid], argmax[rid]) for rid in rids})
    replay = dict(
        frame_agreement=same / total,
        a0_tetrads=pooled["A0"]["tetrads"],
        recorded_tetrads=recorded["tetrads"],
        abs_tetrads_points=abs(pooled["A0"]["tetrads"] - recorded["tetrads"]),
    )
    replay["passed"] = (
        replay["frame_agreement"] >= margins["replay_min_frame_agreement"]
        and replay["abs_tetrads_points"] <= margins["replay_max_abs_tetrads_points"]
    )
    if not replay["passed"]:
        return dict(status="STOP_replay_invalid", replay=replay, systems=pooled), per_song

    # Train-only calibration.
    target = sum(hmm.count_changes(y) for _, y in train)
    p = hmm.self_transition_rate([y for _, y in train])

    def train_changes(penalties):
        counts = np.zeros(len(penalties), dtype=np.int64)
        for log_probs, _ in train:
            paths = hmm.viterbi_penalty(log_probs, penalties)
            counts += [hmm.count_changes(path) for path in paths]
        return counts.tolist()

    started = time.perf_counter()
    count_cal = hmm.calibrate(
        train_changes, target, sel["lambda_grid"], sel["bisection_steps"], sel["count_tolerance"]
    )
    log("lambda_count", count_cal["status"], count_cal["penalty"], time.perf_counter() - started)
    stat = hmm.stat_penalty(p, plan["hmm"]["states"])
    calibration = dict(
        train_reference_changes=target,
        train_self_transition_rate=p,
        lambda_count=count_cal,
        lambda_stat=stat,
    )
    if count_cal["status"] != "matched":
        return (
            dict(status="STOP_calibration_failed", replay=replay, calibration=calibration),
            per_song,
        )

    # Dev decoding: D1 grid, H1, H2 in one batch per song.
    grid = [float(v) for v in sel["lambda_grid"]]
    penalties = [*grid, count_cal["penalty"], stat]
    decoded = {rid: hmm.viterbi_penalty(dev[rid]["log_probs"], penalties) for rid in rids}
    for i, value in enumerate(grid):
        evaluate(f"D1@{value:g}", {rid: merged(dev[rid], decoded[rid][i]) for rid in rids})
    evaluate("H1", {rid: merged(dev[rid], decoded[rid][len(grid)]) for rid in rids})
    evaluate("H2", {rid: merged(dev[rid], decoded[rid][len(grid) + 1]) for rid in rids})
    for name, timelines in comparators.items():
        evaluate(name, timelines)

    # D2: match each E's predicted dev change count; no dev labels.
    def dev_changes(values):
        counts = np.zeros(len(values), dtype=np.int64)
        for rid in rids:
            paths = hmm.viterbi_penalty(dev[rid]["log_probs"], values)
            counts += [boundaries(merged(dev[rid], path)[0]) for path in paths]
        return counts.tolist()

    d2 = {}
    for name, timelines in comparators.items():
        target_e = sum(
            boundaries(continuous(*timelines[rid], dev[rid]["duration"])[0]) for rid in rids
        )
        d2[name] = hmm.calibrate(
            dev_changes, target_e, grid, sel["bisection_steps"], sel["count_tolerance"]
        )
        if d2[name]["status"] == "matched":
            value = d2[name]["penalty"]
            paths = {rid: hmm.viterbi_penalty(dev[rid]["log_probs"], [value])[0] for rid in rids}
            evaluate("D2-" + name, {rid: merged(dev[rid], paths[rid]) for rid in rids})

    views = {name: gate_view(pooled[name], tolerance) for name in pooled}
    gates = {}
    for name in comparators:
        gates[name] = dict(
            H1=hmm.gate(views["H1"], views["A0"], views[name], margins),
            H2_report=hmm.gate(views["H2"], views["A0"], views[name], margins),
        )
        if "D2-" + name in views:
            d2_gate = hmm.gate(views["D2-" + name], views["A0"], views[name], margins)
            d2_gate["d2_matches"] = (
                d2_gate["delta_boundary_f1"] >= margins["boundary_f1"]
                and d2_gate["delta_seg"] >= margins["seg"]
                and not d2_gate["coherence_advantage"]
            )
            gates[name]["D2"] = d2_gate
    pairs = [("H1", "A0"), ("H2", "A0")]
    pairs += [(h, e) for e in comparators for h in ("H1", "H2")]
    pairs += [("D2-" + e, e) for e in comparators if "D2-" + e in per_song]
    summary = dict(
        status="complete",
        replay=replay,
        calibration=calibration,
        d2_calibration=d2,
        systems=pooled,
        gate_views=views,
        gates=gates,
        bootstrap=bootstrap(
            {k: v for k, v in per_song.items() if not k.startswith("D1@")}, pairs, plan, tolerance
        ),
    )
    return summary, per_song


def main(plan_path, output, accept_content=False, smoke=None):
    if output.exists():
        raise FileExistsError("Preserve previous analyses; choose a fresh output path")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["protocol"] != PROTOCOL:
        raise ValueError("Unexpected protocol")
    torch.set_num_threads(4)
    started = time.perf_counter()
    sources = load_sources(plan)
    model, f_identity = load_f(plan, sources["recorded"]["normalization"])
    cache_report = check_cache(plan, sources, accept_content)
    print("Cache accepted by", cache_report["accepted_by"], flush=True)
    train_ids, dev_ids = sources["train"], sources["dev"]
    if smoke:
        train_ids, dev_ids = train_ids[: smoke[0]], dev_ids[: smoke[1]]
    references, normalization = sources["references"], sources["recorded"]["normalization"]

    dev = {}
    for rid in dev_ids:
        duration = references[rid]["duration"]
        times, x, _, coverage = features(plan, rid, normalization, duration)
        recorded = sources["recorded"]["frames"][rid]
        if not np.array_equal(times, recorded["times"]) or not np.isclose(
            coverage, float(recorded["coverage_end"]), atol=1e-9, rtol=0
        ):
            raise ValueError("Dev frame grid differs from the recorded F export")
        dev[rid] = dict(
            log_probs=log_posteriors(model, x), times=times, coverage=coverage, duration=duration
        )
    inference_dev = time.perf_counter() - started
    print("Dev F inference", len(dev), round(inference_dev, 1), "s", flush=True)
    train = []
    for number, rid in enumerate(train_ids, 1):
        _, x, y, _ = features(plan, rid, normalization, references[rid]["duration"])
        train.append((log_posteriors(model, x).astype(np.float32), y))
        if number % 50 == 0:
            print("Train F inference", number, "/", len(train_ids), flush=True)
    inference_total = time.perf_counter() - started
    print("All F inference", round(inference_total, 1), "s", flush=True)

    scorer = SongScorer(references, sources["roles"], plan)
    recorded_rows = [
        scorer(rid, *continuous(*sources["timelines"]["F"][rid], references[rid]["duration"]))[0]
        for rid in dev_ids
    ]
    recorded_tetrads = (
        100
        * sum(r["tetrads_correct"] for r in recorded_rows)
        / sum(r["tetrads_eligible"] for r in recorded_rows)
    )
    if not smoke and not np.isclose(
        recorded_tetrads, 100 * sources["recorded"]["metrics"]["tetrads"]["score"], atol=1e-4
    ):
        raise ValueError("Recorded F rescore differs from its original export")
    comparators = {
        name: {rid: sources["timelines"][name][rid] for rid in dev_ids} for name in ("E13", "B21B")
    }
    summary, per_song = analyze(
        plan,
        train,
        dev,
        comparators,
        scorer,
        dict(
            ids={rid: sources["recorded"]["frames"][rid]["btc_prediction"] for rid in dev_ids},
            tetrads=recorded_tetrads,
        ),
        log=lambda *a: print(*a, flush=True),
    )
    summary.update(
        protocol=PROTOCOL,
        smoke=dict(train=len(train_ids), dev=len(dev_ids)) if smoke else None,
        cache=cache_report,
        limitations=[
            "One seed on exposed Billboard development: a screen, not significance or generalization.",
            "Train lambda_count uses in-sample F posteriors (assumption A2).",
            "E timelines are recorded exports, not re-inferred (assumption A5).",
            "Bootstrap intervals are descriptive and non-gating.",
        ],
    )
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_rows(
        output / "recordings.csv",
        [dict(system=name, **row) for name, rows in per_song.items() for row in rows],
    )
    sources_lf = [
        Path(__file__),
        Path("src/acr/evaluation/hmm.py"),
        Path("src/acr/evaluation/agreement.py"),
        Path("src/acr/evaluation/intervals.py"),
        Path("src/acr/models/btc.py"),
        Path("tools/analyze_billboard_teachers.py"),
        Path("tools/analyze_eos_errors.py"),
    ]
    write_json(
        output / "run.json",
        dict(
            status=summary["status"],
            protocol=PROTOCOL,
            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            plan_sha256=sha(plan_path),
            accept_content_equivalent_cache=accept_content,
            f=f_identity,
            consumed_b13=sources["b13"].consumed,
            consumed_b21=sources["b21"].consumed,
            source_sha256_lf={p.as_posix(): lf_sha(p.read_bytes()) for p in sources_lf},
            artifact_sha256={p.name: sha(p) for p in output.iterdir() if p.is_file()},
            seconds=dict(
                dev_inference=inference_dev,
                all_inference=inference_total,
                total=time.perf_counter() - started,
            ),
            runtime=dict(
                torch=torch.__version__,
                numpy=np.__version__,
                mir_eval=mir_eval.__version__,
                threads=torch.get_num_threads(),
            ),
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--accept-content-equivalent-cache",
        action="store_true",
        help="Only with explicit human approval: accept NPZ byte-hash mismatches if content checks pass",
    )
    parser.add_argument("--smoke", type=int, nargs=2, metavar=("TRAIN", "DEV"))
    args = parser.parse_args()
    main(args.plan, args.output, args.accept_content_equivalent_cache, args.smoke)
