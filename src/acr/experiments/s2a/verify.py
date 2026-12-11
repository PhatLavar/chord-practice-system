"""S2a result verifier: integrity, identity pins, completeness, CPU rescoring and the locked gate.

Reads the results and checkpoint ZIPs written by `run.export` at tag `exp/s2a-pseudo-labels-v1`.
Never trains, reselects a checkpoint, extracts an archive or opens Billboard test data:

    python -m acr.experiments.s2a.verify --results R.zip --checkpoints C.zip --output receipt.json
    python -m acr.experiments.s2a.verify --smoke --results ... (local smoke export, see
        `smoke_export`; a smoke receipt is an execution check, never evidence of results)
"""

import argparse
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path
import zipfile

import mir_eval
import numpy as np
import torch

from acr.common.archives import ManifestArchive, check_names, safe_members
from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.pseudo import PseudoSampler
from acr.data.student import load_inputs
from acr.decoding import hmm
from acr.evaluation.metrics import (
    METRICS,
    continuous,
    mir_eval_matches,
    reference_timeline,
    score,
    timeline,
)
from acr.experiments.s2a.run import settings_for
from acr.models.btc import BTCFrame, btc_symbols, predict_frames
from acr.training import loop
from acr.training.pseudo import ARMS, PLAN, PSEUDO_ARMS, load_plan
from acr.verification.archives import manifest_mismatches, selected_checkpoint, stage_inventory
from acr.verification.identity import equal_except, revision_commit, revision_sources_lf

TAG = "exp/s2a-pseudo-labels-v1"
SETUP = Path("reports/student/s2a-pseudo-labels/setup-verification.json")
ROOT = "s2a-pseudo-labels-v1/"
# CPU rescoring of CUDA-trained students: a few frame decisions may flip. Percentage points,
# applied to every pooled metric; gate equality is checked separately and exactly.
RESCORE_TOLERANCE_POINTS = 0.05
# Arm roles named by the locked rule text (config gate.rules); every number comes from config.
CONTROL, TREATMENT = "a", "d"
TEST_STATEMENT = (
    "Billboard test (111) was not opened or scored by this verifier. It is scored exactly once, "
    "only after a verified dev PASS or PARTIAL, in a later locked step."
)


class Checks:
    """Named check results; any failed check fails the receipt."""

    def __init__(self):
        self.results = {}

    def record(self, name, passed, **details):
        self.results[name] = dict(passed=bool(passed), **details)
        return passed

    def failures(self):
        return sorted(name for name, row in self.results.items() if not row["passed"])


def expected_pins(plan_path, smoke, setup=SETUP, revision=TAG):
    """Locked pins: config hash and bank metadata from the setup receipt, code from the tag."""
    receipt = read_json(setup)
    bank = receipt["pseudo_bank"]
    return dict(
        plan_sha256_lf=receipt["plan_sha256_lf"],
        bank_metadata_sha256=bank["smoke_metadata_sha256" if smoke else "full_metadata_sha256"],
        # A local smoke export must also be produced by the tag code (see `smoke_export`).
        revision=revision_commit(revision),
        source_sha256_lf=revision_sources_lf(revision),
    )


def billboard_test_ids(split="splits/billboard-v1.csv"):
    """Recording IDs of the Billboard test partition (split names only, no labels)."""
    with Path(split).open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"] for row in csv.DictReader(stream) if row["partition"] == "test"}


# Archive integrity -------------------------------------------------------------------------


def describe(path):
    path = Path(path)
    return dict(path=path.as_posix(), sha256=sha256_file(path), bytes=path.stat().st_size)


def open_results(path, checks):
    sha = sha256_file(path)
    archive = ManifestArchive(path, ROOT, sha)
    mismatch = manifest_mismatches(archive)
    checks.record(
        "results_manifest",
        not any(mismatch.values()),
        members=len(archive.manifest),
        **mismatch,
    )
    return archive


def open_checkpoints(path, expected, checks):
    """Checkpoint ZIP: safe names, CRC, one root and exactly the expected best.pt members."""
    archive = zipfile.ZipFile(path)
    root = safe_members(archive)
    check_names(archive.namelist(), ROOT)
    present = {n.removeprefix(root) for n in archive.namelist() if not n.endswith("/")}
    checks.record(
        "checkpoint_members",
        root == ROOT and present == expected,
        missing=sorted(expected - present),
        unexpected=sorted(present - expected),
    )
    return archive


# Identity, completeness and schedule --------------------------------------------------------


def stage_names(plan, mode):
    names = []
    for seed in plan["seeds"]:
        for arm in ARMS:
            stages = ["profile", "train"] + (["hmm"] if arm in plan["hmm_controls"] else [])
            names += [(seed, arm, stage, f"{mode}/{seed}/{arm}/{stage}/") for stage in stages]
    return names


def replay_schedule(history, inputs, plan, settings, seed, arm):
    """Mismatches of the recorded draws, learning rates and selection against the locked plan."""
    problems = []
    sampler = loop.SourceSampler(
        {c: len(w) for c, w in inputs["train_windows"].items()},
        list(chroma.CORPORA),
        seed,
        plan["source_proportions"],
    )
    pseudo = (
        PseudoSampler(
            len(inputs["pseudo_windows"]),
            seed,
            plan["pseudo"]["rng_seed_offset"],
            settings["pseudo_windows"],
        )
        if arm in PSEUDO_ARMS
        else None
    )
    stream, pseudo_stream = hashlib.sha256(), hashlib.sha256()
    rows = iter(history)
    best, best_update = None, 0
    for step in range(1, settings["updates"] + 1):
        draws = sampler.draw(settings["global_batch"])
        stream.update(json.dumps(draws, separators=(",", ":")).encode())
        if pseudo is not None:
            pseudo_stream.update(json.dumps(pseudo.draw(), separators=(",", ":")).encode())
        if step % settings["check_every"]:
            continue
        row = next(rows, None)
        if row is None:
            return problems + [f"history ends before update {step}"], best, best_update
        improved = best is None or row["selection"] > best
        if improved:
            best, best_update = row["selection"], step
        expected = dict(
            update=step,
            learning_rate=loop.learning_rate(plan["learning_rate"], step, settings["updates"]),
            sampled_sha256=stream.hexdigest(),
            pseudo_sampled_sha256=pseudo_stream.hexdigest() if pseudo is not None else None,
            selected=improved,
            best_update=best_update,
        )
        problems += [f"update {step}: {k}" for k, v in expected.items() if row[k] != v]
    if next(rows, None) is not None:
        problems.append("history has extra rows")
    return problems, best, best_update


def audit_runs(archive, checkpoints, plan, mode, pins, checks):
    """Completeness, identity pins, schedule replay and selected checkpoints of one mode."""
    smoke = mode == "smoke"
    settings = settings_for(plan, smoke)
    bank_name = f"bank/{mode}/metadata.json"
    bank = archive.json(bank_name)
    cache_root = read_json(plan["billboard_plan"])["cache_root"]
    caches = {c: f"inputs/{cache_root}/{mode}/{c}/metadata.json" for c in chroma.CORPORA}
    checks.record(
        "bank_pin",
        archive.manifest[bank_name] == pins["bank_metadata_sha256"],
        archived=archive.manifest[bank_name],
        pinned=pins["bank_metadata_sha256"],
    )
    config_name = "inputs/" + Path(PLAN).as_posix()
    checks.record(
        "config_pin",
        sha256_bytes(archive.raw(config_name).replace(b"\r\n", b"\n")) == pins["plan_sha256_lf"],
        pinned=pins["plan_sha256_lf"],
    )

    runs, problems, inventories, accounted = {}, [], {}, set()
    for seed, arm, stage, prefix in stage_names(plan, mode):
        if prefix + "run.json" not in archive.manifest:
            problems.append(f"missing stage {prefix}")
            continue
        record = archive.json(prefix + "run.json")
        inventory = stage_inventory(archive, prefix, record)
        accounted |= {n for n in archive.manifest if n.startswith(prefix)}
        if record["status"] != "complete" or record["kind"] != stage or any(inventory.values()):
            problems.append(f"incomplete or altered stage {prefix}")
            inventories[prefix] = dict(status=record["status"], kind=record["kind"], **inventory)
            continue
        runs[seed, arm, stage] = record
    checks.record(
        "completeness",
        not problems,
        expected_stages=len(stage_names(plan, mode)),
        complete_stages=len(runs),
        problems=problems,
        inventories=inventories,
    )

    identity, schedule, selection, other = [], [], {}, []
    reference = None
    for seed in plan["seeds"]:
        initial, windows, pseudo_windows = set(), [], []
        for arm in ARMS:
            prefix = f"{mode}/{seed}/{arm}/"
            train = runs.get((seed, arm, "train"))
            profile = runs.get((seed, arm, "profile"))
            if train is None or profile is None:
                continue
            ident = train["identity"]
            expected_model = dict(bank["model_config"], **plan["student"])
            wanted = dict(
                plan=ident["plan"] == plan,
                plan_sha256_lf=ident["plan_sha256_lf"] == pins["plan_sha256_lf"],
                arm=ident["arm"] == arm,
                seed=ident["seed"] == seed and ident["config"]["seed"] == seed,
                smoke=ident["smoke"] is smoke,
                model=ident["config"]["model"] == expected_model,
                learning_rate=ident["config"]["training"]["learning_rate"] == plan["learning_rate"],
                effective=ident["effective"] == settings,
                bank=ident["bank_metadata_sha256"] == archive.manifest[bank_name],
                caches=ident["cache_metadata_sha256"]
                == {c: archive.manifest[n] for c, n in caches.items()},
                profile_identity=profile["identity"] == ident,
                profile_link=train["profile_manifest_sha256"]
                == archive.manifest[prefix + "profile/run.json"],
                initial_state=train["initial_state_sha256"] == profile["initial_state_sha256"],
            )
            if pins["revision"] is not None:
                wanted["revision"] = ident["revision"] == pins["revision"]
            if pins["source_sha256_lf"] is not None:
                wanted["source"] = ident["source_sha256_lf"] == pins["source_sha256_lf"]
            if reference is None:
                reference = ident
            wanted["shared_runtime"] = equal_except(
                {k: v for k, v in ident.items() if k != "config"},
                {k: v for k, v in reference.items() if k != "config"},
                ("arm", "seed"),
            )
            identity += [f"{prefix}: {k}" for k, ok in wanted.items() if not ok]
            initial.add(train["initial_state_sha256"])

            inputs = archive.json(prefix + "train/inputs.json")
            windows.append(inputs["train_windows"])
            if inputs["normalization"] != bank["normalization"]:
                other.append(f"{prefix}: normalization differs from the bank")
            if arm in PSEUDO_ARMS:
                pseudo_windows.append(inputs["pseudo_windows"])
            elif inputs["pseudo_windows"] is not None:
                other.append(f"{prefix}: control arm has pseudo windows")
            history = archive.json(prefix + "train/history.json")
            replayed, best, best_update = replay_schedule(
                history, inputs, plan, settings, seed, arm
            )
            schedule += [f"{prefix}: {p}" for p in replayed]
            metrics = archive.json(prefix + "train/metrics.json")
            row = next((r for r in history if r["update"] == best_update), None)
            if (
                metrics["selected_update"] != best_update
                or metrics["selected_value"] != best
                or metrics["total_updates"] != settings["updates"]
                or row is None
                or metrics["selected_state_sha256"] != row["state_sha256"]
            ):
                other.append(f"{prefix}: selection is not the earliest strict maximum")
            selection[f"{seed}/{arm}"] = dict(
                selected_update=metrics["selected_update"],
                selected_state_sha256=metrics["selected_state_sha256"],
            )
            hmm_run = runs.get((seed, arm, "hmm"))
            if hmm_run is not None:
                expected_hmm = dict(
                    ident,
                    stage="hmm",
                    train_manifest_sha256=archive.manifest[prefix + "train/run.json"],
                )
                if hmm_run["identity"] != expected_hmm:
                    identity.append(f"{prefix}hmm: identity or train link differs")
                decoded = archive.json(prefix + "hmm/metrics.json")
                if decoded["selected_state_sha256"] != metrics["selected_state_sha256"]:
                    other.append(f"{prefix}hmm: decoded a different checkpoint")
        if len(initial) > 1 or any(w != windows[0] for w in windows):
            other.append(f"{seed}: initial weights or human windows differ across arms")
        if any(w != pseudo_windows[0] for w in pseudo_windows):
            other.append(f"{seed}: pseudo window lists differ across b-d")
    checks.record("identity_pins", not identity, problems=identity, revision=pins["revision"])
    checks.record("schedule_replay", not schedule, problems=schedule)
    checks.record("selection_and_pairing", not other, problems=other, selected=selection)

    models, weights = {}, []
    for seed in plan["seeds"]:
        for arm in ARMS:
            prefix = f"{mode}/{seed}/{arm}/train/"
            train = runs.get((seed, arm, "train"))
            name = ROOT + prefix + "best.pt"
            if train is None or name not in checkpoints.namelist():
                continue
            content = checkpoints.read(name)
            if sha256_bytes(content) != train["artifact_sha256"].get("best.pt"):
                weights.append(f"{prefix}best.pt bytes differ from run.json")
                continue
            saved = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
            try:
                selected_checkpoint(
                    archive,
                    prefix,
                    dict(state_sha256=state_sha256(saved["state_dict"]), update=saved["update"]),
                    prefix,
                )
            except ValueError as error:
                weights.append(str(error))
                continue
            models[seed, arm] = (train["identity"]["config"]["model"], saved["state_dict"])
    checks.record(
        "selected_checkpoints",
        not weights and len(models) == len(plan["seeds"]) * len(ARMS),
        loaded=len(models),
        problems=weights,
    )

    # Everything else must be a verified stage member, this mode's comparison, a bank metadata
    # file, a source/cache snapshot or the other mode's subtree (manifest-checked only).
    other_mode = "smoke/" if mode == "full" else "full/"
    allowed = accounted | {
        f"{mode}/comparison.json",
        "bank/full/metadata.json",
        "bank/smoke/metadata.json",
    }
    unexpected = sorted(
        n
        for n in archive.manifest
        if n not in allowed and not n.startswith(("inputs/", other_mode))
    )
    checks.record("unexpected_members", not unexpected, members=unexpected)

    validity = plan["gate"]["validity"]
    replay = bank.get("replay", {})
    checks.record(
        "teacher_replay_validity",
        smoke
        or (
            replay.get("passed") is True
            and replay["reference"] == validity["replay_reference_a0_tetrads_points"]
            and replay["abs_points"] <= validity["replay_max_abs_tetrads_points"]
        ),
        replay=replay,
        note="Smoke banks skip the dev replay (passed is null by design)." if smoke else None,
    )
    return runs, models, bank


def check_local_caches(archive, plan, mode, local_cache, checks):
    """Archived cache snapshots against local caches: labels/index LF-identical, recipe equal."""
    cache_root = read_json(plan["billboard_plan"])["cache_root"]
    local_cache = Path(local_cache or cache_root)
    rows = {}
    for corpus in chroma.CORPORA:
        prefix = f"inputs/{cache_root}/{mode}/{corpus}/"
        folder = local_cache / mode / corpus
        same = {
            name: archive.raw(prefix + name).replace(b"\r\n", b"\n")
            == (folder / name).read_bytes().replace(b"\r\n", b"\n")
            for name in ("references.json", "index.json")
        }
        archived = json.loads(archive.raw(prefix + "metadata.json"))
        local = read_json(folder / "metadata.json")
        rows[corpus] = dict(
            **same,
            identity_equal_except_tools=equal_except(
                archived["identity"], local["identity"], ("tools",)
            ),
            feature_bytes_identical=archived["artifact_sha256"] == local["artifact_sha256"],
        )
    checks.record(
        "local_inputs",
        all(
            r["references.json"] and r["index.json"] and r["identity_equal_except_tools"]
            for r in rows.values()
        ),
        corpora=rows,
        note="Feature NPZ bytes may differ between Kaggle and local builds of the same recipe; "
        "numerical agreement is checked by rescoring.",
    )


# Independent CPU rescoring -----------------------------------------------------------------


def viterbi(penalty):
    def decode(logits):
        log_probs = torch.log_softmax(logits.double(), dim=0).T.numpy()
        return torch.from_numpy(hmm.viterbi_penalty(log_probs, [penalty])[0])

    return decode


@torch.no_grad()
def rescore(model, songs, references, tolerance_seconds, decode=None):
    """Pooled raw-reference chord metrics and boundary F1 of one endpoint, plus per-song Tetrads."""
    totals = {m: dict(correct=0.0, eligible=0.0) for m in METRICS}
    counts = dict(reference=0, predicted=0, matched=0)
    per_song = {}
    for rid, song in sorted(songs.items()):
        ref = references[rid]
        duration = ref["duration"]
        logits = predict_frames(model, song["x"])
        ids = logits.argmax(0) if decode is None else decode(logits)
        labels = btc_symbols(ids)
        times = song["times"]
        coverage = song.get("coverage_end", duration)
        # Same float32 frame grid as the run's evaluator (acr.evaluation.btc.evaluate).
        estimated = np.stack([times, np.r_[times[1:], coverage]], axis=1)
        if coverage < duration:
            estimated = np.vstack((estimated, [coverage, duration]))
            labels = [*labels, "X"]
        events = ref["events"]
        ri, rl = timeline(events, duration, [e["value"] for e in events], "X")
        result = score(ri, rl, estimated, labels)["metrics"]
        for name in METRICS:
            totals[name]["correct"] += result[name]["correct_seconds"]
            totals[name]["eligible"] += result[name]["eligible_seconds"]
        per_song[rid] = result["tetrads"]["score"]
        bi, _ = reference_timeline(ref)
        pi, _ = continuous(estimated.astype(np.float64), labels, duration)
        counts["reference"] += len(bi) - 1
        counts["predicted"] += len(pi) - 1
        counts["matched"] += mir_eval_matches(bi[1:, 0], pi[1:, 0], tolerance_seconds)
    pooled = {
        m: 100 * t["correct"] / t["eligible"] if t["eligible"] else None for m, t in totals.items()
    }
    total = counts["reference"] + counts["predicted"]
    pooled["boundary_f1"] = 100 * 2 * counts["matched"] / total if total else None
    return pooled, per_song


def archived_endpoint(result):
    values = {m: result["metrics"][m]["score"] for m in METRICS}
    values["boundary_f1"] = result["boundary"]["f1"]
    return {k: None if v is None else 100 * v for k, v in values.items()}


def difference(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    return abs(a - b)


def compare_endpoint(name, rescored, per_song, archive, prefix, archived_metrics, diffs):
    archived = archived_endpoint(archived_metrics)
    saved = archive.json(prefix + "per_song.json")
    row = dict(
        rescored=rescored,
        archived=archived,
        abs_difference={k: difference(rescored[k], archived[k]) for k in rescored},
        recordings_match=sorted(saved) == sorted(per_song),
    )
    if row["recordings_match"]:
        row["per_song_tetrads_max_abs_points"] = max(
            (100 * difference(per_song[r], saved[r]["metrics"]["tetrads"]["score"]) for r in saved),
            default=0.0,
        )
    diffs[name] = row
    return row


def train_target_and_count(model, songs, penalty):
    """Pooled Billboard-train reference changes (cached y[::2]) and CPU Viterbi changes."""
    target = sum(hmm.count_changes(song["y"]) for song in songs.values())
    changes = 0
    for _, song in sorted(songs.items()):
        values = torch.log_softmax(predict_frames(model, song["x"]).double(), dim=0)
        log_probs = values.T.numpy().astype(np.float32)
        changes += hmm.count_changes(hmm.viterbi_penalty(log_probs, [penalty])[0])
    return target, changes


def check_calibration(calibration, spec):
    """The recorded lambda is the one the locked rule picks from its own recorded trace."""
    lookup = {row["penalty"]: row["changes"] for row in calibration["trace"]}
    replayed = hmm.calibrate(
        lambda penalties: [lookup[float(p)] for p in penalties],
        calibration["target"],
        spec["lambda_grid"],
        spec["bisection_steps"],
        spec["count_tolerance"],
    )
    return all(replayed[k] == calibration[k] for k in ("status", "penalty", "changes", "trace"))


def rescore_all(archive, plan, mode, models, data, checks):
    tolerance_seconds = plan["metrics"]["gate_boundary_tolerance_seconds"]
    diffs, rows, calibrations = {}, {}, {}
    for seed in plan["seeds"]:
        rows[seed] = {}
        for arm in ARMS:
            config, state = models[seed, arm]
            model = BTCFrame(config)
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            prefix = f"{mode}/{seed}/{arm}/"
            metrics = archive.json(prefix + "train/metrics.json")
            pooled = {}
            for corpus in chroma.CORPORA:
                values, per_song = rescore(
                    model,
                    data["validation"][corpus],
                    data["references"][corpus],
                    tolerance_seconds,
                )
                pooled[corpus] = values
                compare_endpoint(
                    f"{seed}/{arm}/selected/{corpus}",
                    values,
                    per_song,
                    archive,
                    prefix + f"train/selected/{corpus}/",
                    metrics["selected"][corpus],
                    diffs,
                )
            rows[seed][arm] = dict(
                tetrads=pooled["billboard"]["tetrads"],
                boundary_f1=pooled["billboard"]["boundary_f1"],
                guitarset=pooled["guitarset"]["tetrads"],
                swd=pooled["swd"]["tetrads"],
            )
            if arm not in plan["hmm_controls"]:
                continue
            decoded = archive.json(prefix + "hmm/metrics.json")
            calibration = decoded["calibration"]
            penalty = decoded.get("penalty")
            if calibration["status"] == "matched":
                expected_penalty = calibration["penalty"]
            else:
                # Smoke only: clipped songs cannot hit the band; the run decodes the nearest.
                expected_penalty = calibration.get("nearest_penalty") if mode == "smoke" else None
            row = dict(
                status=calibration["status"],
                penalty=penalty,
                rule_replayed=check_calibration(calibration, plan["student_hmm"])
                and penalty == expected_penalty
                and ("selected" in decoded) == (penalty is not None),
            )
            rows[seed][arm + "_hmm"] = None
            if penalty is not None:
                target, changes = train_target_and_count(model, data["train"]["billboard"], penalty)
                row.update(
                    target_recomputed=target,
                    target_matches=target == calibration["target"],
                    recorded_changes=calibration["changes"],
                    cpu_changes=changes,
                    cpu_relative_change_difference=abs(changes - calibration["changes"])
                    / max(calibration["changes"], 1),
                )
                values, per_song = rescore(
                    model,
                    data["validation"]["billboard"],
                    data["references"]["billboard"],
                    tolerance_seconds,
                    viterbi(penalty),
                )
                compare_endpoint(
                    f"{seed}/{arm}+HMM/billboard",
                    values,
                    per_song,
                    archive,
                    prefix + "hmm/selected/billboard/",
                    decoded["selected"]["billboard"],
                    diffs,
                )
                rows[seed][arm + "_hmm"] = values["tetrads"]
            calibrations[f"{seed}/{arm}"] = row
    maxima = {
        key: max(row["abs_difference"][key] for row in diffs.values())
        for key in (*METRICS, "boundary_f1")
    }
    per_song_max = max(row.get("per_song_tetrads_max_abs_points", 0.0) for row in diffs.values())
    count_tolerance = plan["student_hmm"]["count_tolerance"]
    checks.record(
        "rescoring",
        all(v <= RESCORE_TOLERANCE_POINTS for v in maxima.values())
        and all(row["recordings_match"] for row in diffs.values()),
        tolerance_points=RESCORE_TOLERANCE_POINTS,
        max_abs_difference_points=maxima,
        per_song_tetrads_max_abs_points=per_song_max,
        endpoints=len(diffs),
    )
    checks.record(
        "student_hmm_lambda",
        all(
            row["rule_replayed"]
            and (
                row["penalty"] is None
                or (
                    row["target_matches"]
                    and row["cpu_relative_change_difference"] <= count_tolerance
                )
            )
            for row in calibrations.values()
        ),
        students=calibrations,
        rule="recorded lambda re-derived from the recorded trace by hmm.calibrate; train target "
        "recomputed from cached labels; CPU changes at lambda within count_tolerance of the record",
    )
    return rows, diffs


# Locked gate -------------------------------------------------------------------------------


def locked_gate(rows, plan):
    """Recompute the S2a decision from per-seed rows; every margin is read from the config."""
    g, seeds = plan["gate"], sorted(rows)

    def value(seed, arm, key):
        return rows[seed]["a_hmm"] if arm == "a_hmm" else rows[seed][arm][key]

    def deltas(first, second, key="tetrads"):
        return [value(s, first, key) - value(s, second, key) for s in seeds]

    contrasts = {}
    for name in sorted(k for k in g if "_minus_" in k):
        first, second = name.split("_minus_", 1)
        if any(value(s, second, "tetrads") is None for s in seeds):
            contrasts[name] = None
            continue
        per_seed = deltas(first, second)
        mean = sum(per_seed) / len(per_seed)
        meeting = sum(v >= g[name] for v in per_seed)
        contrasts[name] = dict(
            per_seed=per_seed,
            mean=mean,
            margin=g[name],
            seeds_meeting=meeting,
            holds=mean >= g[name] and meeting >= g["minimum_seeds"],
        )
    others = [arm for arm in PSEUDO_ARMS if arm != TREATMENT]
    pseudo_means = {arm: sum(deltas(arm, CONTROL)) / len(seeds) for arm in others}
    mean = {
        key: sum(deltas(TREATMENT, CONTROL, key)) / len(seeds)
        for key in ("boundary_f1", "guitarset", "swd")
    }
    guards = dict(
        boundary_f1=mean["boundary_f1"] >= -g["guard_boundary_f1_drop"],
        guitarset=mean["guitarset"] >= -g["guard_transfer_drop"],
        swd=mean["swd"] >= -g["guard_transfer_drop"],
    )
    holds = [c is not None and c["holds"] for c in contrasts.values()]
    versus_others = all(contrasts[f"{TREATMENT}_minus_{arm}"]["holds"] for arm in others)
    treatment_gain = contrasts[f"{TREATMENT}_minus_{CONTROL}"]["mean"]
    if all(holds) and all(guards.values()):
        verdict = "PASS"
    elif max(pseudo_means.values()) >= g["partial_pseudo_gain"] and not versus_others:
        verdict = "PARTIAL"
    elif max(*pseudo_means.values(), treatment_gain) < g["fail_pseudo_gain"]:
        verdict = "FAIL"
    else:
        verdict = "UNCLASSIFIED"
    validity, flag = g["validity"], None
    if validity["s1_human_seed"] in rows:
        first = rows[validity["s1_human_seed"]][CONTROL]["tetrads"]
        flag = (
            abs(first - validity["s1_human_billboard_tetrads_points"])
            > validity["s1_human_flag_points"]
        )
    return dict(
        verdict=verdict,
        contrasts=contrasts,
        pseudo_minus_a_means=pseudo_means,
        guards=guards,
        a_hmm_available=contrasts[f"{TREATMENT}_minus_{CONTROL}_hmm"] is not None,
        s1_human_replication_flag=flag,
        test_authorized=verdict in ("PASS", "PARTIAL"),
    )


def gate_differences(mine, archived, tolerance):
    """Exact equality of decisions/counts, numeric agreement of means within `tolerance`."""
    problems = [
        key
        for key in (
            "verdict",
            "guards",
            "a_hmm_available",
            "s1_human_replication_flag",
            "test_authorized",
        )
        if mine[key] != archived[key]
    ]
    for name, row in mine["contrasts"].items():
        other = archived["contrasts"].get(name)
        if (row is None) != (other is None):
            problems.append(f"contrasts.{name}")
            continue
        if row is None:
            continue
        for key in ("margin", "seeds_meeting", "holds"):
            if row[key] != other[key]:
                problems.append(f"contrasts.{name}.{key}")
        values = [row["mean"], *row["per_seed"]], [other["mean"], *other["per_seed"]]
        if len(values[0]) != len(values[1]) or any(abs(a - b) > tolerance for a, b in zip(*values)):
            problems.append(f"contrasts.{name}.values")
    if set(mine["contrasts"]) != set(archived["contrasts"]):
        problems.append("contrast names")
    for arm, value in mine["pseudo_minus_a_means"].items():
        if abs(value - archived["pseudo_minus_a_means"][arm]) > tolerance:
            problems.append(f"pseudo_minus_a_means.{arm}")
    return problems


def check_gate(archive, plan, mode, pins, rescored_rows, checks):
    comparison = archive.json(f"{mode}/comparison.json")
    archived_rows = {int(s): r for s, r in comparison["rows"].items()}
    inconsistent = []
    for seed in plan["seeds"]:
        for arm in plan["hmm_controls"]:
            decoded = archive.json(f"{mode}/{seed}/{arm}/hmm/metrics.json")
            value = (
                archived_endpoint(decoded["selected"]["billboard"])["tetrads"]
                if "selected" in decoded
                else None
            )
            if archived_rows[seed][arm + "_hmm"] != value:
                inconsistent.append(f"{seed}/{arm}_hmm")
        for arm in ARMS:
            metrics = archive.json(f"{mode}/{seed}/{arm}/train/metrics.json")["selected"]
            billboard = archived_endpoint(metrics["billboard"])
            expected = dict(
                tetrads=billboard["tetrads"],
                boundary_f1=billboard["boundary_f1"],
                guitarset=archived_endpoint(metrics["guitarset"])["tetrads"],
                swd=archived_endpoint(metrics["swd"])["tetrads"],
            )
            if any(archived_rows[seed][arm][k] != v for k, v in expected.items()):
                inconsistent.append(f"{seed}/{arm}")
    from_archive = locked_gate(archived_rows, plan)
    from_rescoring = locked_gate(rescored_rows, plan)
    archived_problems = gate_differences(from_archive, comparison["gate"], 1e-9)
    rescored_problems = gate_differences(
        from_rescoring, comparison["gate"], RESCORE_TOLERANCE_POINTS
    )
    smoke = mode == "smoke"
    header = (
        comparison["smoke"] is smoke
        and comparison["plan_sha256_lf"] == pins["plan_sha256_lf"]
        and comparison["verdict"] == ("SMOKE_ONLY" if smoke else comparison["gate"]["verdict"])
    )
    checks.record(
        "gate",
        header and not inconsistent and not archived_problems and not rescored_problems,
        archived_verdict=comparison["verdict"],
        recomputed_verdict=from_rescoring["verdict"],
        rows_match_metrics=not inconsistent,
        inconsistent_rows=inconsistent,
        archive_rows_recomputation_differences=archived_problems,
        rescored_recomputation_differences=rescored_problems,
        header_consistent=header,
    )
    return dict(recomputed_from_rescored=from_rescoring, archived=comparison["gate"])


# Orchestration -----------------------------------------------------------------------------


def check_test_protection(archive, data, checks):
    test = billboard_test_ids()
    labelled = {
        Path(n).stem
        for n in archive.manifest
        if "/billboard/" in n and n.endswith((".lab", ".npz")) and not n.startswith("inputs/")
    }
    local = set(data["train"]["billboard"]) | set(data["validation"]["billboard"])
    checks.record(
        "test_protection",
        not (labelled & test) and not (local & test),
        archived_test_recordings=sorted(labelled & test),
        local_test_recordings=sorted(local & test),
        test_scored=False,
    )


def verify(
    results,
    checkpoints,
    output,
    smoke=False,
    plan_path=PLAN,
    pins=None,
    load=load_inputs,
    local_cache=None,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Preserve earlier receipts; choose a fresh output path")
    plan = load_plan(plan_path)
    mode = "smoke" if smoke else "full"
    pins = pins or expected_pins(plan_path, smoke)
    checks = Checks()
    receipt = dict(
        verifier="acr.experiments.s2a.verify",
        verifier_sha256_lf=lf_sha256(Path(__file__)),
        date=datetime.date.today().isoformat(),
        mode=mode,
        label=(
            "SMOKE: execution check of the verifier on a local smoke export; not evidence of results"
            if smoke
            else "Full S2a Kaggle run"
        ),
        results=describe(results),
        checkpoints=describe(checkpoints),
        pins=dict(pins, source_sha256_lf_files=len(pins["source_sha256_lf"] or {})),
        runtime=dict(
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
            mir_eval=mir_eval.__version__,
        ),
    )
    receipt["pins"].pop("source_sha256_lf")
    expected = {f"{mode}/{seed}/{arm}/train/best.pt" for seed in plan["seeds"] for arm in ARMS}
    gate = rescoring = None
    try:
        archive = open_results(results, checks)
        with open_checkpoints(checkpoints, expected, checks) as weights:
            runs, models, bank = audit_runs(archive, weights, plan, mode, pins, checks)
        check_local_caches(archive, plan, mode, local_cache, checks)
        data = load(dict(billboard_plan=plan["billboard_plan"]), bank["normalization"], smoke)
        check_test_protection(archive, data, checks)
        if checks.results["selected_checkpoints"]["passed"]:
            rows, rescoring = rescore_all(archive, plan, mode, models, data, checks)
            gate = check_gate(archive, plan, mode, pins, rows, checks)
        else:
            checks.record("rescoring", False, skipped="selected checkpoints incomplete")
    except Exception as error:
        checks.record("aborted", False, error=f"{type(error).__name__}: {error}")
    failures = checks.failures()
    receipt.update(
        status="passed" if not failures else "failed",
        failures=failures,
        checks=checks.results,
        rescoring_endpoints=rescoring,
        gate=gate,
        test=dict(scored=False, statement=TEST_STATEMENT),
        not_verified=[
            "Training itself is not re-run; selection is replayed from recorded history only.",
            "Bitwise CUDA reproduction: rescoring runs on CPU within the stated tolerance.",
            "Feature NPZ byte identity between Kaggle and local caches (same recipe; see "
            "local_inputs).",
            "Full student lambda bisection is not re-run; the recorded trace is replayed and "
            "the selected lambda is recounted on CPU.",
            "Non-gating paired bootstrap intervals are not recomputed.",
            "Terminal-checkpoint metrics are not rescored (terminal weights are not exported).",
            "Billboard test: not opened or scored.",
        ]
        + (
            [
                "Smoke metrics carry no performance meaning.",
            ]
            if smoke
            else ["Smoke subtree of the full export is manifest-checked only."]
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, receipt)
    return receipt


# Local smoke export (verifier smoke checks only) ----------------------------------------------


def smoke_export(experiment, destination, cache_root=None, plan_path=PLAN):
    """Package a local `smoke/` tree in the `run.export` layout, with smoke best.pt weights.

    Run the smoke stages with the tag code (e.g. a `git worktree` of the tag) so the revision
    and source pins hold. For checking the verifier on CPU only; real exports come from
    `run.export` at the tag.
    """
    experiment, destination = Path(experiment), Path(destination)
    weights = destination.with_name(destination.stem + "-checkpoints.zip")
    if destination.exists() or weights.exists():
        raise FileExistsError("Use fresh smoke export paths")
    plan = load_plan(plan_path)
    archived_root = read_json(plan["billboard_plan"])["cache_root"]
    cache_root = Path(cache_root or archived_root)
    files = {"inputs/" + Path(PLAN).as_posix(): Path(plan_path)}
    for corpus in chroma.CORPORA:
        for name in ("metadata", "references", "index", "audio"):
            source = cache_root / "smoke" / corpus / (name + ".json")
            if source.is_file():
                files[f"inputs/{archived_root}/smoke/{corpus}/{name}.json"] = source
    files["bank/smoke/metadata.json"] = experiment / "bank/smoke/metadata.json"
    for p in sorted((experiment / "smoke").rglob("*")):
        if p.is_file() and p.suffix != ".pt":
            files[p.relative_to(experiment).as_posix()] = p
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with (
        zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive,
        zipfile.ZipFile(weights, "x", zipfile.ZIP_DEFLATED) as checkpoint_zip,
    ):
        for name, p in sorted(files.items()):
            archive.write(p, ROOT + name)
            manifest[name] = sha256_file(p)
        for p in sorted((experiment / "smoke").rglob("best.pt")):
            checkpoint_zip.write(p, ROOT + p.relative_to(experiment).as_posix())
        archive.writestr(ROOT + "export_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return destination, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = verify(args.results, args.checkpoints, args.output, args.smoke, args.plan)
    print(json.dumps(dict(status=result["status"], failures=result["failures"]), indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)
