"""F-AUX training runs: one arm and one seed per process.

    python -m acr.experiments.f_aux.run --cache <cache> --arm C0 --seed 20261119 \
        --root runs/f-aux-v1/full --device cuda

The config names the protocol, its seeds and its arms: C0, C1, M and P in F-AUX-v1; P, S and C0 in
F-AUX-v2; C0, L4 and L8 in F-LEN-v1; L8 and L16 in F-LEN-v2; C0, C1 and A in F-AAM-v1; C0, C1 and R
in F-RWC-v1. The --cache of the last two is the AAM or RWC input. The arms of the F-LEN studies
differ only in length and need no --cache. Arms share initial weights and song windows within a
seed. A finished run is kept; a stopped run restarts from zero and only with --restart-cause, since
F-LEN-v1 together with its whole seed. Selection scores are saved, never printed. F-LEN-v2 also
records where an early-stopping rule would have stopped; training itself always runs to the end.
The verdict needs every run; `score.SCORERS` names each study's scorer.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import mir_eval
import numpy as np
import torch

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import load, section_sha256, validate
from acr.data.windows import Windows
from acr.evaluation.btc import evaluate
from acr.experiments.f_aam import inputs as source_inputs
from acr.experiments.f_aux import toy
from acr.experiments.f_aux.check import load_songs
from acr.experiments.f_aux.protocol import ARMS, PLAN, SOURCES, SPECS, extra_source, load_plan
from acr.models.btc import verify_vendor
from acr.training import btc, loop
from acr.training.two_stream import optimizer_step

REPLAY = ("C1", "S")  # extra windows are songs; M and P take auxiliary clips, A and R a dataset
MIXED = ("C1", "M", "A", "R")  # extra windows in every update, with their own share of the loss
PRETRAINED = ("P", "S")


def model_config(plan, seed):
    cfg = read_json(plan["model_config"]["path"])
    cfg["seed"] = seed
    cfg["model"]["feature_size"] = plan["model_config"]["feature_size"]
    return cfg


def settings_for(plan, smoke, arm=None):
    """Smoke: a few updates of every arm; the same code path otherwise."""
    training = plan["training"]
    if plan.get("pairing") == "prefix":
        length = plan["arms"][arm]
        patience = {}
        if "early_stopping" in plan:
            patience = dict(stop_patience=1 if smoke else plan["early_stopping"]["patience_checks"])
        if smoke:  # the shortest arm: 4 small updates; 4 checks in every arm
            ratio = length["updates"] // min(a["updates"] for a in plan["arms"].values())
            settings = dict(updates=4 * ratio, check_every=ratio, global_batch=4, microbatch=4)
            return dict(settings, **patience)
        return dict(
            updates=length["updates"],
            check_every=length["check_every"],
            global_batch=training["global_batch"],
            microbatch=training["microbatch"],
            **patience,
        )
    extra, pretraining = plan["extra"], {}
    if "pretraining" in plan:
        pretraining = dict(pretraining_updates=1 if smoke else plan["pretraining"]["updates"])
    return dict(
        updates=4 if smoke else training["updates"],
        check_every=2 if smoke else training["check_every"],
        **pretraining,
        global_batch=training["global_batch"],
        microbatch=training["microbatch"],
        extra_windows=extra["windows_per_update"],
    )


def extra_sampler(plan, arm, seed, songs, clips):
    """C1 and S replay songs; M and P use one auxiliary stream; A and R the study's own dataset."""
    extra = plan.get("extra")
    if arm in REPLAY:
        return loop.SourceSampler(
            {c: len(p) for c, p in songs.items()},
            list(chroma.CORPORA),
            seed + extra["replay_rng_seed_offset"],
            plan["training"]["source_proportions"],
        )
    if arm in ("M", "P"):
        return loop.SourceSampler(
            {s: len(clips[s]) for s in SOURCES},
            list(SOURCES),
            seed + extra["auxiliary_rng_seed_offset"],
            extra["auxiliary_proportions"],
        )
    source = extra_source(plan)
    if source and arm == source["arm"]:
        name = source["name"]
        return loop.SourceSampler(
            {name: len(clips[name])}, [name], seed + source["rng_seed_offset"]
        )
    return None


def rights_text(plan, arm):
    """Licence note kept beside the checkpoints of an arm trained on restricted data, or None."""
    rights = plan.get("rights")
    if not rights or arm not in rights["arms"]:
        return None
    return rights["text"] + "\n"


def song_sampler(plan, seed, songs):
    return loop.SourceSampler(
        {c: len(p) for c, p in songs.items()},
        list(chroma.CORPORA),
        seed,
        plan["training"]["source_proportions"],
    )


def planned_streams(plan, arm, seed, songs, clips, settings):
    """Hashes of every window draw, known before the first update."""

    def stream(sampler, draws, size):
        result = hashlib.sha256()
        for _ in range(draws):
            result.update(json.dumps(sampler.draw(size)).encode())
        return result.hexdigest()

    extra = extra_sampler(plan, arm, seed, songs, clips)
    draws = settings["updates"]
    if arm in PRETRAINED:
        draws = settings["pretraining_updates"] * settings["global_batch"]
        draws //= settings["extra_windows"]
    return dict(
        songs=stream(
            song_sampler(plan, seed, songs), settings["updates"], settings["global_batch"]
        ),
        extra=stream(extra, draws, settings["extra_windows"]) if extra else None,
    )


def planned_prefixes(plan, arm, seed, songs, smoke):
    """{other arm: (update, draw hash)} at the last update that both arms train."""
    updates = {a: settings_for(plan, smoke, a)["updates"] for a in plan["order"]}
    size = settings_for(plan, smoke, arm)["global_batch"]
    shared = {a: min(updates[arm], n) for a, n in updates.items() if a != arm}
    sampler, digest, hashes = song_sampler(plan, seed, songs), hashlib.sha256(), {}
    for update in range(1, max(shared.values()) + 1):
        digest.update(json.dumps(sampler.draw(size)).encode())
        if update in shared.values():
            hashes[update] = digest.hexdigest()
    return {a: (update, hashes[update]) for a, update in shared.items()}


def saved_draws(folder):
    """{update: hash of all song draws so far}, as a run saved it at each of its checks."""
    rows = read_json(Path(folder) / "history.json")
    return {row["update"]: row["songs_sha256"] for row in rows if row["phase"] == "training"}


class Stream:
    """Draws windows, hashes the draws and counts what was seen."""

    def __init__(self, sampler, pools):
        self.sampler, self.pools = sampler, pools
        self.hash = hashlib.sha256()
        self.seen = {c: set() for c in sampler.allowed}
        self.windows = dict.fromkeys(sampler.allowed, 0)
        self.labelled = dict.fromkeys(sampler.allowed, 0)

    def batch(self, size, draws=1):
        items = []
        for _ in range(draws):
            picks = self.sampler.draw(size)
            self.hash.update(json.dumps(picks).encode())
            items += picks
        parts = [self.pools[c][i] for c, i in items]
        for (c, i), (_, y) in zip(items, parts):
            self.seen[c].add(i)
            self.windows[c] += 1
            self.labelled[c] += int((y >= 0).sum())
        return tuple(torch.stack(values) for values in zip(*parts))

    def exposure(self):
        return {
            c: dict(
                windows=self.windows[c],
                unique_windows=len(self.seen[c]),
                available_windows=len(self.pools[c]),
                labelled_frames=self.labelled[c],
            )
            for c in self.windows
        }


def prepare(plan_path, cache, smoke):
    """Songs and the windows of the clips or dataset; the smoke uses synthetic data only."""
    plan = load_plan(plan_path)
    source = extra_source(plan)
    verify_vendor()
    if smoke:
        clips = toy.dataset(source["name"]) if source else toy.clips()
        return plan, toy.songs(), clips, dict(toy=True)
    if source:
        windows, metadata = source_inputs.load(cache, plan)
        data, _ = load_songs(plan)
        hashes = {
            source["name"] + "_metadata_sha256": metadata,
            "song_metadata_sha256": data["cache_metadata_sha256"],
        }
        return plan, data, windows, hashes
    if "auxiliary" not in plan:
        data, _ = load_songs(plan)
        return plan, data, None, dict(song_metadata_sha256=data["cache_metadata_sha256"])
    meta = validate(cache, plan["inputs"]["cache_metadata_sha256"])
    if meta["auxiliary_sha256"] != section_sha256(plan["auxiliary"]) or meta["limited_to"]:
        raise ValueError("Auxiliary cache was built from another recipe")
    data, _ = load_songs(plan)
    clips = {s: load(cache, s, plan["normalization"]) for s in SOURCES}
    return (
        plan,
        data,
        clips,
        dict(
            auxiliary_metadata_sha256=sha256_file(Path(cache) / "metadata.json"),
            song_metadata_sha256=data["cache_metadata_sha256"],
        ),
    )


def identity(plan_path, plan, arm, seed, device, smoke, hashes):
    return dict(
        protocol=plan["protocol"],
        plan_sha256_lf=lf_sha256(plan_path),
        arm=arm,
        seed=seed,
        smoke=smoke,
        config=model_config(plan, seed),
        effective=settings_for(plan, smoke, arm),
        inputs=hashes,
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


def spent_seconds(root):
    """Recorded seconds of every run under `root`, finished or stopped."""
    return sum(
        read_json(p).get("elapsed_seconds", 0.0) for p in sorted(Path(root).glob("*/*/run.json"))
    )


def set_aside(output, cause):
    """Keep a stopped run and its recorded cause; the arm then starts from zero."""
    if not cause or not cause.strip():
        raise ValueError(
            f"{output} is an unfinished run. Record why it stopped with --restart-cause "
            "to restart it from zero"
        )
    number = 1
    while (target := output.with_name(f"{output.name}.stopped-{number}")).exists():
        number += 1
    output.rename(target)
    write_json(target / "stop-cause.json", dict(cause=cause.strip()))
    return target


def finished(folder):
    path = Path(folder) / "run.json"
    return path.is_file() and read_json(path)["status"] == "complete"


def restart_seed(folder, arms, arm, cause):
    """An unfinished seed starts again whole, from its first arm, so its arms share one session."""
    done = [finished(folder / a) for a in arms]
    if not folder.exists() or all(done):
        return
    if arm == arms[0]:
        set_aside(folder, cause)
    elif not all(done[: arms.index(arm)]) or (folder / arm).exists():
        raise ValueError(f"{folder} is unfinished. Start the whole seed again from arm {arms[0]}")


def check_pairing(root, seed, arm, initial, streams, arms=ARMS, prefixes=None):
    """Same weights and song draws in every finished arm of the seed; M and P share clips.

    With `prefixes`, the arms differ in length and only the draws they share are compared.
    """
    for other in arms:
        path = Path(root) / str(seed) / other / "run.json"
        if other == arm or not path.is_file():
            continue
        record = read_json(path)
        if record["status"] != "complete":
            continue
        if record["initial_state_sha256"] != initial:
            raise ValueError(f"Initial weights differ from arm {other} of seed {seed}")
        drawn, planned = record["streams"]["songs"], streams["songs"]
        if prefixes:
            update, planned = prefixes[other]
            drawn = saved_draws(path.parent)[update]
        if drawn != planned:
            raise ValueError(f"Song draws differ from arm {other} of seed {seed}")
        if {arm, other} == {"M", "P"} and record["streams"]["extra"] != streams["extra"]:
            raise ValueError("M and P do not share the auxiliary draws")


def selection_score(model, data, sources):
    values = [
        evaluate(model, data["validation"][c], data["references"][c])["metrics"]["tetrads"]["score"]
        for c in sources
    ]
    if any(v is None or not np.isfinite(v) for v in values):
        raise ValueError("No finite selection score")
    return sum(values) / len(values)


def early_stop(history, patience):
    """Where the rule stops and what it returns: dict(fired, stop_update, returned_update).

    It stops at the `patience`-th check in a row without a new strict maximum of the selection
    score, counted after the first learning-rate cut, and returns the best checkpoint so far, from
    any phase. Without a stop the run has its full length.
    """
    best, returned, failed = None, None, 0
    for row in history:
        if best is None or row["selection"] > best:
            best, returned, failed = row["selection"], row["update"], 0
        elif row["learning_rate"] < history[0]["learning_rate"]:
            failed += 1
            if failed == patience:
                return dict(fired=True, stop_update=row["update"], returned_update=returned)
    return dict(fired=False, stop_update=history[-1]["update"], returned_update=returned)


def stop_record(stop, selected_state, model, data, output, device):
    """The stop and its checkpoint's weights; timelines only if they are not the selected ones."""
    state = selected_state
    if stop["fired"]:
        saved = torch.load(output / "stopped.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        state = btc.state_hash(model)
        if state != selected_state:
            recognize(model, data, output / "stopped", device)
    return dict(stop, returned_state_sha256=state)


def recognize(model, data, output, device):
    """Timelines (LAB) and per-song seconds of all development songs."""
    with loop.observation(model, device):
        for corpus in chroma.CORPORA:
            folder = output / corpus
            folder.mkdir(parents=True)
            evaluate(
                model,
                data["validation"][corpus],
                data["references"][corpus],
                folder,
                save_logits=False,
            )


def run(plan_path, cache, arm, seed, root, device="cpu", smoke=False, restart_cause=None):
    plan, data, clips, hashes = prepare(plan_path, cache, smoke)
    if arm not in plan["order"] or seed not in plan["seeds"]:
        raise ValueError(f"Unknown arm or seed for {plan['protocol']}")
    root = Path(root)
    output = root / str(seed) / arm
    expected = identity(plan_path, plan, arm, seed, device, smoke, hashes)
    if plan.get("restart") == "seed":
        restart_seed(output.parent, plan["order"], arm, restart_cause)
    if output.exists():
        if (output / "run.json").is_file() and read_json(output / "run.json")[
            "status"
        ] == "complete":
            record = loop.complete(output, expected, "train")
            print(f"kept finished run {arm} seed {seed}", flush=True)
            return record
        set_aside(output, restart_cause)
    settings, training, caps = expected["effective"], plan["training"], plan["caps"]
    before = spent_seconds(root)
    if before >= caps["total_seconds"]:
        raise TimeoutError("Total GPU cap reached; finished runs are kept")
    songs = {c: Windows(data["train"][c], 108, 0) for c in chroma.CORPORA}
    streams = planned_streams(plan, arm, seed, songs, clips, settings)
    prefix = plan.get("pairing") == "prefix"
    prefixes = planned_prefixes(plan, arm, seed, songs, smoke) if prefix else None
    output.mkdir(parents=True)
    record = dict(status="running", kind="train", identity=expected, streams=streams)
    write_json(output / "run.json", record)
    write_json(output / "references.json", data["references"])
    if rights := rights_text(plan, arm):
        (output / plan["rights"]["file"]).write_text(rights, encoding="utf-8", newline="\n")
    started, history = time.monotonic(), []
    pretraining = settings["pretraining_updates"] if arm in PRETRAINED else 0
    total = pretraining + settings["updates"]

    def guard(done):
        elapsed = time.monotonic() - started
        record["elapsed_seconds"] = elapsed
        if elapsed > caps["run_seconds"]:
            minutes = caps["run_seconds"] / 60
            raise TimeoutError(f"{minutes:g}-minute run cap reached; preserve and report")
        if before + elapsed > caps["total_seconds"]:
            hours = caps["total_seconds"] / 3600
            raise TimeoutError(f"{hours:g} GPU-hour total cap reached; preserve and report")
        return elapsed, elapsed / done * (total - done)

    def report(phase, step, loss, done):
        elapsed, remaining = guard(done)
        write_json(output / "run.json", record)
        print(
            f"{arm} seed {seed} {phase} {step}: training loss {loss:.4f}, "
            f"{elapsed / 60:.1f} min used, about {remaining / 60:.1f} min left in this run",
            flush=True,
        )

    try:
        cfg = model_config(plan, seed)
        model, optimizer = btc.initialize(cfg, device)
        record["initial_state_sha256"] = btc.state_hash(model)
        record["parameter_count"] = sum(p.numel() for p in model.parameters())
        initial = record["initial_state_sha256"]
        check_pairing(root, seed, arm, initial, streams, plan["order"], prefixes)
        song_stream = Stream(song_sampler(plan, seed, songs), songs)
        sampler = extra_sampler(plan, arm, seed, songs, clips)
        extra_stream = Stream(sampler, songs if arm in REPLAY else clips) if sampler else None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        if pretraining:
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = plan["pretraining"]["learning_rate"]
            size, losses = settings["extra_windows"], []
            for step in range(1, pretraining + 1):
                x, y = extra_stream.batch(size, settings["global_batch"] // size)
                losses.append(
                    btc.optimizer_step(model, optimizer, x, y, settings["microbatch"])["loss"]
                )
                guard(step)
                if step % settings["check_every"] == 0:
                    history.append(
                        dict(phase="pretraining", update=step, loss=float(np.mean(losses)))
                    )
                    report("pretraining", step, history[-1]["loss"], step)
                    losses = []
            record["pretrained_state_sha256"] = btc.state_hash(model)
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            # C0's recipe from its seeding on: fresh Adam and RNG, only the weights are kept.
            model, optimizer = btc.initialize(cfg, device)
            model.load_state_dict(state, strict=True)

        best, best_update, losses, extra_losses = None, 0, [], []
        patience, stop = settings.get("stop_patience"), None
        model.train()
        for step in range(1, settings["updates"] + 1):
            rate = loop.learning_rate(training["learning_rate"], step, settings["updates"])
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y = song_stream.batch(settings["global_batch"])
            if arm in MIXED:
                extra = extra_stream.batch(settings["extra_windows"])
                weights = plan["extra"]["song_weight"], plan["extra"]["extra_weight"]
                parts = optimizer_step(
                    model,
                    optimizer,
                    [(weights[0], x, y), (weights[1], *extra)],
                    settings["microbatch"],
                )
                losses.append(parts[0]["loss"])
                extra_losses.append(parts[1]["loss"])
            else:
                losses.append(
                    btc.optimizer_step(model, optimizer, x, y, settings["microbatch"])["loss"]
                )
            guard(pretraining + step)
            if step % settings["check_every"]:
                continue
            with loop.observation(model, device):
                value = selection_score(model, data, training["selection_sources"])
            improved = best is None or value > best
            if improved:
                best, best_update = value, step
                torch.save(
                    dict(state_dict=model.state_dict(), update=step, selection=value),
                    output / "best.pt",
                )
            history.append(
                dict(
                    phase="training",
                    update=step,
                    learning_rate=rate,
                    loss=float(np.mean(losses)),
                    extra_loss=float(np.mean(extra_losses)) if extra_losses else None,
                    selection=value,
                    selected=improved,
                    songs_sha256=song_stream.hash.hexdigest(),
                    state_sha256=btc.state_hash(model),
                )
            )
            write_json(output / "history.json", history)
            if patience and not (stop and stop["fired"]):
                stop = early_stop(history, patience)
                if stop["fired"]:  # recorded only: training goes on
                    shutil.copyfile(output / "best.pt", output / "stopped.pt")
            report("training", step, history[-1]["loss"], pretraining + step)
            losses, extra_losses = [], []
        drawn = dict(
            songs=song_stream.hash.hexdigest(),
            extra=extra_stream.hash.hexdigest() if extra_stream else None,
        )
        if drawn != streams:
            raise ValueError("Window draws differ from the planned streams")
        torch.save(
            dict(state_dict=model.state_dict(), update=settings["updates"]), output / "last.pt"
        )
        terminal = btc.state_hash(model)
        recognize(model, data, output / "last", device)
        saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        with loop.observation(model, device):
            if selection_score(model, data, training["selection_sources"]) != best:
                raise ValueError("Selected checkpoint did not reproduce its selection score")
        recognize(model, data, output / "selected", device)
        summary = dict(
            selected_update=best_update,
            selection=best,
            selected_state_sha256=btc.state_hash(model),
            last_state_sha256=terminal,
            exposure=dict(
                songs=song_stream.exposure(),
                extra=extra_stream.exposure() if extra_stream else None,
            ),
        )
        if stop:
            selected = summary["selected_state_sha256"]
            summary["early_stopping"] = stop_record(stop, selected, model, data, output, device)
        write_json(output / "summary.json", summary)
        guard(total)
        record["peak_cuda_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
        btc.finish(output, record)
        return loop.complete(output, expected, "train")
    except BaseException as error:
        record.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            elapsed_seconds=time.monotonic() - started,
        )
        write_json(output / "run.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--arm", choices=sorted({a for *_, arms in SPECS.values() for a in arms}), required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--restart-cause")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.cache is None and not args.smoke and ("auxiliary" in plan or extra_source(plan)):
        parser.error("--cache is required outside the smoke")
    run(
        args.plan,
        args.cache,
        args.arm,
        args.seed,
        args.root,
        args.device,
        args.smoke,
        args.restart_cause,
    )


if __name__ == "__main__":
    main()
