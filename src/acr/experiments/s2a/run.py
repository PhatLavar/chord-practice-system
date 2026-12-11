"""S2a: human-only vs frozen-F pseudo-label students (argmax / smoothed / Viterbi), 3 seeds.

One isolated stage per process: `python -m acr.experiments.s2a.run --stage profile|train|hmm`.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import mir_eval
import numpy as np
import torch

from acr.common.hashing import lf_sha256, sha256_file as digest
from acr.common.io import read_json as read, write_json
from acr.data import chroma
from acr.data.pseudo import HumanWindows, PseudoSampler, PseudoWindows
from acr.data.student import load_inputs
from acr.decoding import hmm
from acr.evaluation.btc import evaluate as monitor_frames
from acr.evaluation.student import evaluate
from acr.experiments.s2a.targets import install_bank, load_bank, validate_bank
from acr.models.btc import predict_frames
from acr.training import btc, loop
from acr.training.pseudo import ARMS, PLAN, PSEUDO_ARMS, load_plan, optimizer_step

RESULTS_NAME = "s2a-pseudo-labels-results.zip"


def settings_for(plan, smoke):
    return dict(
        updates=2 if smoke else plan["updates"],
        check_every=1 if smoke else plan["check_every"],
        global_batch=4 if smoke else plan["global_batch"],
        microbatch=2 if smoke else plan["microbatch"],
        pseudo_windows=2 if smoke else plan["pseudo"]["windows_per_update"],
    )


def prepare(path, bank, arm, seed, device, smoke):
    plan = load_plan(path)
    if arm not in ARMS or seed not in plan["seeds"]:
        raise ValueError("Unknown S2a arm or seed")
    meta = validate_bank(bank, path, smoke)
    normalization = meta["normalization"]
    data = load_inputs(dict(billboard_plan=plan["billboard_plan"]), normalization, smoke)
    pools = {c: HumanWindows(songs) for c, songs in data["train"].items()}
    songs, labels = load_bank(bank, meta, arm, normalization)
    pseudo = PseudoWindows(songs, labels) if arm in PSEUDO_ARMS else None
    model = dict(meta["model_config"], **plan["student"])
    cfg = dict(
        seed=seed,
        model=model,
        training=dict(
            learning_rate=plan["learning_rate"], betas=[0.9, 0.98], eps=1e-9, weight_decay=0.0
        ),
    )
    settings = settings_for(plan, smoke)
    identity = dict(
        plan=plan,
        plan_sha256_lf=lf_sha256(path),
        arm=arm,
        seed=seed,
        smoke=smoke,
        config=cfg,
        effective=settings,
        bank_metadata_sha256=digest(Path(bank) / "metadata.json"),
        cache_metadata_sha256=data["cache_metadata_sha256"],
        device=btc.device_info(device),
        source_sha256_lf={
            p.as_posix(): lf_sha256(p) for p in sorted(Path("src/acr").rglob("*.py"))
        },
        torch=torch.__version__,
        numpy=np.__version__,
        mir_eval=mir_eval.__version__,
        python=sys.version,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    window_count = sum(1 for rid, s in songs.items() for _ in range(0, len(s["times"]), 108))
    return plan, cfg, data, pools, pseudo, window_count, settings, identity


def recognize(model, data, output, device, corpora=chroma.CORPORA, decode=None):
    output.mkdir(parents=True, exist_ok=False)
    with loop.observation(model, device):
        return {
            c: evaluate(
                model, data["validation"][c], data["references"][c], output / c, decode=decode
            )
            for c in corpora
        }


def run(path, bank, arm, seed, output, device="cpu", smoke=False, stage="train", profile=None):
    if stage not in ("profile", "train"):
        raise ValueError("Expected isolated profile or fresh training")
    output = Path(output)
    plan, cfg, data, pools, pseudo, window_count, settings, identity = prepare(
        path, bank, arm, seed, device, smoke
    )
    profile = Path(profile) if profile is not None else None
    if stage == "train":
        if profile is None:
            raise ValueError("Train requires a matching isolated profile")
        profiled = loop.complete(profile, identity, "profile")
    if output.exists():
        complete = loop.complete(output, identity, stage)
        if stage == "train" and complete["profile_manifest_sha256"] != digest(profile / "run.json"):
            raise ValueError("Profile linkage differs")
        return complete
    output.mkdir(parents=True)
    record = dict(status="running", kind=stage, identity=identity)
    write_json(output / "run.json", record)
    write_json(
        output / "inputs.json",
        dict(
            normalization=data["normalization"],
            train_windows={c: pool.windows for c, pool in pools.items()},
            pseudo_windows=pseudo.windows if pseudo is not None else None,
            pseudo_window_count=window_count,
        ),
    )
    started = time.monotonic()
    try:
        model, optimizer = btc.initialize(cfg, device)
        record.update(
            initial_state_sha256=btc.state_hash(model),
            parameter_count=sum(p.numel() for p in model.parameters()),
        )
        if stage == "train" and record["initial_state_sha256"] != profiled["initial_state_sha256"]:
            raise ValueError("Profile/train initialization differs")
        sampler = loop.SourceSampler(
            {c: len(p) for c, p in pools.items()},
            list(chroma.CORPORA),
            seed,
            plan["source_proportions"],
        )
        pseudo_sampler = (
            PseudoSampler(
                len(pseudo), seed, plan["pseudo"]["rng_seed_offset"], settings["pseudo_windows"]
            )
            if pseudo is not None
            else None
        )
        alpha = plan["pseudo"]["alpha"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        if stage == "profile":
            longest = {
                c: max(range(len(pool)), key=lambda i: float(pool[i][2].sum()))
                for c, pool in pools.items()
            }
            rows = [pools[c][longest[c]] for c, _ in sampler.draw(settings["global_batch"])]
            human = [torch.stack(parts) for parts in zip(*rows)]
            extra = None
            if pseudo is not None:
                top = max(range(len(pseudo)), key=lambda i: float(pseudo[i][2].sum()))
                extra = [
                    torch.stack(parts) for parts in zip(*[pseudo[top]] * settings["pseudo_windows"])
                ]
            record["profile"] = optimizer_step(
                model, optimizer, human, extra, arm, device, settings["microbatch"], alpha
            )
        else:
            record["profile_manifest_sha256"] = digest(profile / "run.json")
            history, best, best_update = [], None, 0
            stream, pseudo_stream = hashlib.sha256(), hashlib.sha256()
            exposure = {
                c: dict(examples=0, observed_seconds=0.0, unique_windows=0)
                for c in (*chroma.CORPORA, "pseudo")
            }
            seen = {c: set() for c in exposure}
            sums = dict(human=0.0, human_seconds=0.0, pseudo=0.0, pseudo_seconds=0.0)
            for step in range(1, settings["updates"] + 1):
                if time.monotonic() - started > plan["training_runtime_cap_seconds"]:
                    raise TimeoutError("Training stage cap reached; preserve artifacts and inspect")
                lr = loop.learning_rate(plan["learning_rate"], step, settings["updates"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                draws = sampler.draw(settings["global_batch"])
                stream.update(json.dumps(draws, separators=(",", ":")).encode())
                rows = [pools[c][i] for c, i in draws]
                for (corpus, i), row in zip(draws, rows):
                    exposure[corpus]["examples"] += 1
                    exposure[corpus]["observed_seconds"] += float(row[2].sum())
                    seen[corpus].add(i)
                    exposure[corpus]["unique_windows"] = len(seen[corpus])
                human = [torch.stack(parts) for parts in zip(*rows)]
                extra = None
                if pseudo_sampler is not None:
                    picks = pseudo_sampler.draw()
                    pseudo_stream.update(json.dumps(picks, separators=(",", ":")).encode())
                    extra_rows = [pseudo[i] for i in picks]
                    for i, row in zip(picks, extra_rows):
                        exposure["pseudo"]["examples"] += 1
                        exposure["pseudo"]["observed_seconds"] += float(row[2].sum())
                        seen["pseudo"].add(i)
                        exposure["pseudo"]["unique_windows"] = len(seen["pseudo"])
                    extra = [torch.stack(parts) for parts in zip(*extra_rows)]
                measured = optimizer_step(
                    model, optimizer, human, extra, arm, device, settings["microbatch"], alpha
                )
                sums["human"] += measured["human_loss"] * measured["human_seconds"]
                sums["human_seconds"] += measured["human_seconds"]
                if measured["pseudo_loss"] is not None:
                    sums["pseudo"] += measured["pseudo_loss"] * measured["pseudo_seconds"]
                    sums["pseudo_seconds"] += measured["pseudo_seconds"]
                if step % settings["check_every"]:
                    continue
                with loop.observation(model, device):
                    selected = monitor_frames(
                        model, data["validation"]["billboard"], data["references"]["billboard"]
                    )["metrics"]["tetrads"]["score"]
                if selected is None or not np.isfinite(selected):
                    raise ValueError("No finite operational Billboard selection score")
                improved = best is None or selected > best
                if improved:
                    best, best_update = selected, step
                    torch.save(
                        dict(state_dict=model.state_dict(), update=step, selection=selected),
                        output / "best.pt",
                    )
                row = dict(
                    update=step,
                    learning_rate=lr,
                    selection=selected,
                    selected=improved,
                    best_update=best_update,
                    human_loss=sums["human"] / max(sums["human_seconds"], 1e-12),
                    pseudo_loss=(
                        sums["pseudo"] / sums["pseudo_seconds"] if sums["pseudo_seconds"] else None
                    ),
                    human_seconds=sums["human_seconds"],
                    pseudo_seconds=sums["pseudo_seconds"],
                    exposure=deepcopy(exposure),
                    sampled_sha256=stream.hexdigest(),
                    pseudo_sampled_sha256=pseudo_stream.hexdigest() if pseudo else None,
                    state_sha256=btc.state_hash(model),
                )
                history.append(row)
                write_json(output / "history.json", history)
                print(json.dumps(dict(arm=arm, seed=seed, **row)), flush=True)
                sums = dict.fromkeys(sums, 0.0)
            terminal_hash = btc.state_hash(model)
            torch.save(
                dict(state_dict=model.state_dict(), update=settings["updates"]), output / "last.pt"
            )
            terminal = recognize(model, data, output / "terminal", device)
            saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            selected = recognize(model, data, output / "selected", device)
            if selected["billboard"]["metrics"]["tetrads"]["score"] != best:
                raise ValueError("Selected checkpoint did not reproduce its selection metric")
            write_json(
                output / "metrics.json",
                dict(
                    selected=selected,
                    terminal=terminal,
                    selected_update=best_update,
                    selected_value=best,
                    total_updates=settings["updates"],
                    selected_state_sha256=btc.state_hash(model),
                    terminal_state_sha256=terminal_hash,
                    exposure=exposure,
                ),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        record.update(
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        btc.finish(output, record)
        return loop.complete(output, identity, stage)
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(output / "run.json", record)
        raise


def viterbi_decoder(penalty):
    def decode(_, logits):
        log_probs = torch.log_softmax(logits.double(), dim=0).T.numpy()
        return torch.from_numpy(hmm.viterbi_penalty(log_probs, [penalty])[0])

    return decode


def calibrate_student(model, songs, spec):
    """Step 0 lambda_count rule on Billboard train: student paths vs reference changes."""
    target = sum(hmm.count_changes(song["y"]) for song in songs.values())
    log_probs = [
        # float32 storage as in Step 0 train calibration; Viterbi runs in float64.
        torch.log_softmax(predict_frames(model, song["x"]).double(), dim=0)
        .T.numpy()
        .astype(np.float32)
        for _, song in sorted(songs.items())
    ]

    def count(penalties):
        totals = np.zeros(len(penalties), dtype=np.int64)
        for values in log_probs:
            totals += [hmm.count_changes(p) for p in hmm.viterbi_penalty(values, penalties)]
        return totals.tolist()

    return hmm.calibrate(
        count, target, spec["lambda_grid"], spec["bisection_steps"], spec["count_tolerance"]
    )


def decode_stage(path, bank, arm, seed, train, output, device="cpu", smoke=False):
    """a+HMM / d+HMM: inference-time Viterbi on the selected student; no training."""
    output, train = Path(output), Path(train)
    plan, cfg, data, _, _, _, _, identity = prepare(path, bank, arm, seed, device, smoke)
    if arm not in plan["hmm_controls"]:
        raise ValueError("Inference HMM controls are a and d only")
    btc.validate_complete(train, identity, "train")
    expected = dict(identity, stage="hmm", train_manifest_sha256=digest(train / "run.json"))
    if output.exists():
        return loop.complete(output, expected, "hmm")
    output.mkdir(parents=True)
    record = dict(status="running", kind="hmm", identity=expected)
    write_json(output / "run.json", record)
    started = time.monotonic()
    try:
        model, _ = btc.initialize(cfg, device)
        saved = torch.load(train / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval().requires_grad_(False)
        state = btc.state_hash(model)
        if state != read(train / "metrics.json")["selected_state_sha256"]:
            raise ValueError("Selected student checkpoint differs from its metrics")
        calibration = calibrate_student(model, data["train"]["billboard"], plan["student_hmm"])
        result = dict(calibration=calibration, selected_state_sha256=state, arm=arm, seed=seed)
        penalty = calibration["penalty"] if calibration["status"] == "matched" else None
        if penalty is None and smoke and calibration["status"] == "skipped_band":
            # Execution check only: two clipped train songs cannot hit a +-1% band.
            penalty = result["smoke_nearest_penalty"] = calibration["nearest_penalty"]
        if penalty is not None:
            result["penalty"] = penalty
            result["selected"] = recognize(
                model, data, output / "selected", device, ("billboard",), viterbi_decoder(penalty)
            )
        write_json(output / "metrics.json", result)
        if btc.state_hash(model) != state:
            raise ValueError("Decoding changed the student")
        record.update(elapsed_seconds=time.monotonic() - started)
        btc.finish(output, record)
        return loop.complete(output, expected, "hmm")
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(output / "run.json", record)
        raise


def summary_row(metrics):
    billboard = metrics["billboard"]
    return dict(
        tetrads=100 * billboard["metrics"]["tetrads"]["score"],
        boundary_f1=100 * billboard["boundary"]["f1"],
        guitarset=100 * metrics["guitarset"]["metrics"]["tetrads"]["score"],
        swd=100 * metrics["swd"]["metrics"]["tetrads"]["score"],
    )


def gate(rows, plan):
    """Locked S2a decision. rows[seed] = dict(a, b, c, d: summary_row, a_hmm: Tetrads or None)."""
    g, seeds = plan["gate"], sorted(rows)

    def contrast(name, values, margin):
        values = [float(v) for v in values]
        mean = sum(values) / len(values)
        count = sum(v >= margin for v in values)
        return dict(
            name=name,
            per_seed=values,
            mean=mean,
            margin=margin,
            seeds_meeting=count,
            holds=mean >= margin and count >= g["minimum_seeds"],
        )

    def diff(x, y, key="tetrads"):
        return [rows[s][x][key] - rows[s][y][key] for s in seeds]

    hmm_missing = any(rows[s]["a_hmm"] is None for s in seeds)
    contrasts = dict(
        d_minus_a=contrast("d-a", diff("d", "a"), g["d_minus_a"]),
        d_minus_b=contrast("d-b", diff("d", "b"), g["d_minus_b"]),
        d_minus_c=contrast("d-c", diff("d", "c"), g["d_minus_c"]),
        d_minus_a_hmm=(
            None
            if hmm_missing
            else contrast(
                "d-(a+HMM)",
                [rows[s]["d"]["tetrads"] - rows[s]["a_hmm"] for s in seeds],
                g["d_minus_a_hmm"],
            )
        ),
    )
    means = {k: sum(v) / len(v) for k, v in (("b", diff("b", "a")), ("c", diff("c", "a")))}
    guards = dict(
        boundary_f1=sum(diff("d", "a", "boundary_f1")) / len(seeds) >= -g["guard_boundary_f1_drop"],
        guitarset=sum(diff("d", "a", "guitarset")) / len(seeds) >= -g["guard_transfer_drop"],
        swd=sum(diff("d", "a", "swd")) / len(seeds) >= -g["guard_transfer_drop"],
    )
    pass_conditions = [c is not None and c["holds"] for c in contrasts.values()]
    d_versus_bc = contrasts["d_minus_b"]["holds"] and contrasts["d_minus_c"]["holds"]
    if all(pass_conditions) and all(guards.values()):
        verdict = "PASS"
    elif max(means.values()) >= g["partial_pseudo_gain"] and not d_versus_bc:
        verdict = "PARTIAL"
    elif max(*means.values(), contrasts["d_minus_a"]["mean"]) < g["fail_pseudo_gain"]:
        verdict = "FAIL"
    else:
        verdict = "UNCLASSIFIED"
    validity, flag = g["validity"], None
    if validity["s1_human_seed"] in rows:
        first = rows[validity["s1_human_seed"]]["a"]["tetrads"]
        flag = (
            abs(first - validity["s1_human_billboard_tetrads_points"])
            > validity["s1_human_flag_points"]
        )
    return dict(
        verdict=verdict,
        contrasts=contrasts,
        pseudo_minus_a_means=means,
        guards=guards,
        a_hmm_available=not hmm_missing,
        s1_human_replication_flag=flag,
        test_authorized=verdict in ("PASS", "PARTIAL"),
    )


def paired_bootstrap(first, second, spec):
    """Recording-paired bootstrap of pooled Tetrads difference (points); non-gating."""
    order = sorted(first)
    if sorted(second) != order:
        raise ValueError("Bootstrap requires the same recordings")
    stats = np.array(
        [
            [
                song[r]["metrics"]["tetrads"][key]
                for song in (first, second)
                for key in ("correct_seconds", "eligible_seconds")
            ]
            for r in order
        ],
        dtype=float,
    )
    rng = np.random.default_rng(spec["seed"])
    draws = rng.integers(0, len(order), size=(spec["resamples"], len(order)))
    weights = np.stack([np.bincount(d, minlength=len(order)) for d in draws])
    pooled = weights @ stats
    delta = 100 * (pooled[:, 0] / pooled[:, 1] - pooled[:, 2] / pooled[:, 3])
    low, high = spec["interval"]
    return [float(np.percentile(delta, low)), float(np.percentile(delta, high))]


def compare(root, path, bank, device, smoke=False):
    root, plan = Path(root), load_plan(path)
    rows, bootstrap, records = {}, {}, {}
    pairs = (("d", "a"), ("d", "b"), ("d", "c"), ("b", "a"), ("c", "a"), ("d", "a_hmm"))
    for seed in plan["seeds"]:
        rows[seed], per_song, histories, initial, inputs = {}, {}, {}, set(), {}
        for arm in ARMS:
            where = root / str(seed) / arm
            for stage in ("profile", "train"):
                if not (where / stage / "run.json").is_file():
                    raise ValueError("Comparison never launches missing stages")
            record = run(
                path, bank, arm, seed, where / "train", device, smoke, "train", where / "profile"
            )
            initial.add(record["initial_state_sha256"])
            metrics = read(where / "train/metrics.json")
            rows[seed][arm] = summary_row(metrics["selected"])
            rows[seed][arm]["terminal"] = summary_row(metrics["terminal"])
            rows[seed][arm]["selected_update"] = metrics["selected_update"]
            histories[arm] = read(where / "train/history.json")
            inputs[arm] = read(where / "train/inputs.json")
            per_song[arm] = read(where / "train/selected/billboard/per_song.json")
            records[f"{seed}/{arm}"] = record["artifact_sha256"]["metrics.json"]
        rows[seed]["a_hmm"] = rows[seed]["d_hmm"] = None
        for arm in plan["hmm_controls"]:
            where = root / str(seed) / arm
            if not (where / "hmm/run.json").is_file():
                raise ValueError("Comparison never launches missing HMM stages")
            decode_stage(path, bank, arm, seed, where / "train", where / "hmm", device, smoke)
            decoded = read(where / "hmm/metrics.json")
            if "selected" in decoded:
                rows[seed][arm + "_hmm"] = (
                    100 * decoded["selected"]["billboard"]["metrics"]["tetrads"]["score"]
                )
                per_song[arm + "_hmm"] = read(where / "hmm/selected/billboard/per_song.json")
        if len(initial) != 1 or any(
            inputs[arm]["train_windows"] != inputs["a"]["train_windows"] for arm in ARMS
        ):
            raise ValueError("Student initial weights or human windows differ within a seed")
        if any(inputs[arm]["pseudo_windows"] != inputs["b"]["pseudo_windows"] for arm in "cd"):
            raise ValueError("Pseudo window lists differ across b-d")
        for history in zip(*histories.values(), strict=True):
            if any(h["sampled_sha256"] != history[0]["sampled_sha256"] for h in history):
                raise ValueError("Human source draws differ within a seed")
            if len({h["pseudo_sampled_sha256"] for h in history[1:]}) != 1:
                raise ValueError("Pseudo windows differ across b-d")
        bootstrap[seed] = {
            f"{x}-{y}": paired_bootstrap(per_song[x], per_song[y], plan["bootstrap"])
            for x, y in pairs
            if x in per_song and y in per_song
        }
    decision = gate(rows, plan)
    result = dict(
        plan_sha256_lf=lf_sha256(path),
        smoke=smoke,
        rows={str(s): r for s, r in rows.items()},
        gate=decision,
        verdict="SMOKE_ONLY" if smoke else decision["verdict"],
        bootstrap={str(s): b for s, b in bootstrap.items()},
        metrics_sha256=records,
        scope="Exposed Billboard development, three seeds. Billboard test is not scored here.",
    )
    write_json(root / "comparison.json", result)
    return result


def export(experiment, path, destination):
    experiment, destination = Path(experiment), Path(destination)
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    if (
        destination.name != RESULTS_NAME
        or destination.exists()
        or weights.exists()
        or destination.resolve().is_relative_to(experiment.resolve())
    ):
        raise ValueError("Use fresh output ZIPs outside the experiment")
    plan = load_plan(path)
    for mode, smoke, device in (("smoke", True, "cpu"), ("full", False, "cuda")):
        compare(experiment / mode, path, experiment / "bank" / mode, device, smoke)
    files = set(Path("src/acr").rglob("*.py"))
    files.update(Path("configs").rglob("*.json"))
    files.update(Path("splits").rglob("*.csv"))
    files.update(Path("tests").glob("test_pseudo*.py"))
    files.update(
        Path(p)
        for p in (
            "pyproject.toml",
            "requirements-audio.txt",
            "requirements-eval.txt",
            "src/acr/vendor/btc/LICENSE",
            "src/acr/vendor/btc/UPSTREAM.json",
            "notebooks/student/s02a_pseudo_labels.ipynb",
        )
    )
    source = read(plan["billboard_plan"])
    for smoke in (True, False):
        for c in chroma.CORPORA:
            cache = chroma.cache_path(source, c, smoke)
            files.update(
                cache / (n + ".json") for n in ("metadata", "references", "index", "audio")
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with (
        zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive,
        zipfile.ZipFile(weights, "x", zipfile.ZIP_DEFLATED) as checkpoint_zip,
    ):
        for p in sorted(experiment.rglob("*")):
            if not p.is_file():
                continue
            relative = p.relative_to(experiment).as_posix()
            name = experiment.name + "/" + relative
            if p.suffix == ".pt":
                if relative.startswith("full/") and relative.endswith("/train/best.pt"):
                    checkpoint_zip.write(p, name)
                continue
            if relative.startswith("bank/") and not relative.endswith("metadata.json"):
                continue
            archive.write(p, name)
            manifest[relative] = digest(p)
        for p in sorted(files):
            if not p.is_file():
                raise FileNotFoundError("Required export snapshot missing: " + str(p))
            relative = "inputs/" + p.as_posix()
            archive.write(p, experiment.name + "/" + relative)
            manifest[relative] = digest(p)
        archive.writestr(
            experiment.name + "/export_manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--stage", choices=("profile", "train", "hmm"), required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "hmm":
        if args.train is None:
            parser.error("--train is required for hmm")
        decode_stage(
            args.plan,
            args.bank,
            args.arm,
            args.seed,
            args.train,
            args.output,
            args.device,
            args.smoke,
        )
    else:
        run(
            args.plan,
            args.bank,
            args.arm,
            args.seed,
            args.output,
            args.device,
            args.smoke,
            args.stage,
            args.profile,
        )
