"""S2a one-shot Billboard test scoring (run identity `s2a-billboard-test-once-v1`).

Locked order: (1) preflight refuses when the ledger or the analysis folder exists; (2) every
pin (ZIPs, checkpoints, lambda, normalization, config) and the byte hashes of the T1 test cache
files (hashing only); (3) validity check V on Billboard dev with the same scoring code; (4) the
budget, then the exclusive ledger; (5) one scoring of 6 systems x 3 seeds on the 111 test songs
and a re-check of the frozen parameters. A process audit hook (`AccessGuard`) refuses any open
of the forbidden raw archives and any non-hashing open of a test cache file before the ledger.

    python -m acr.experiments.s2a.heldout                       # the single real run
    python -m acr.experiments.s2a.heldout --stop-before-ledger  # steps 1-4 without the ledger
    python -m acr.experiments.s2a.heldout --smoke N --output DIR
        # dev songs stand in for test songs on the test scoring path; never writes the ledger
"""

import argparse
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import mir_eval
import numpy as np
import torch

from acr.common.archives import ManifestArchive
from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json, write_json, write_rows
from acr.data import chroma
from acr.data.billboard import holdout
from acr.evaluation.metrics import METRICS, read_lab, score, seg, timeline
from acr.evaluation.student import evaluate
from acr.experiments.s2a import verify
from acr.experiments.s2a.run import paired_bootstrap, viterbi_decoder
from acr.experiments.t01 import guard
from acr.models.btc import BTCFrame
from acr.training.pseudo import ARMS, load_plan
from acr.verification.archives import manifest_mismatches
from acr.verification.identity import byte_mismatches

PLAN = Path("configs/student/s2a-test-scoring.json")
PROTOCOL = "s2a-billboard-test-once-v1"
# Song construction constants of acr.data.student.load_inputs (frame stride, coverage tail).
STRIDE = 2
COVERAGE_TAIL_SECONDS = 2048 / 22050
# The evaluator writes song["y"] into scratch NPZ files; test labels are never loaded.
LABELS_NOT_LOADED = -100
BOUNDARY_KEYS = ("0.1", "0.2", "0.5")


def log(*values):
    print(*values, flush=True)


class Stop(RuntimeError):
    """A pin or source check failed; the test is not opened."""


# Access guard ---------------------------------------------------------------------------------


def _called_from(frame, code):
    while frame is not None:
        if frame.f_code is code:
            return True
        frame = frame.f_back
    return False


class AccessGuard:
    """Audit-hook guard: forbidden archives never open; test cache files are only hashed until
    `ledger_written` is set. Audit hooks cannot be removed, so one hook serves every guard."""

    installed = False
    active = None

    def __init__(self, forbidden, test_cache):
        self.forbidden = {self.key(p) for p in forbidden}
        self.test_cache = self.key(test_cache) + os.sep
        self.ledger_written = False
        self.counts = dict(hash_before_ledger=0, read_before_ledger=0, after_ledger=0)
        self.refused = []
        self.busy = False

    @staticmethod
    def key(path):
        return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(path))))

    def __enter__(self):
        if not AccessGuard.installed:
            sys.addaudithook(AccessGuard.hook)
            AccessGuard.installed = True
        AccessGuard.active = self
        return self

    def __exit__(self, *args):
        AccessGuard.active = None

    @staticmethod
    def hook(event, args):
        current = AccessGuard.active
        if event != "open" or current is None or current.busy or not args:
            return
        if not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        current.busy = True
        try:
            current.check(args[0], sys._getframe(1))
        finally:
            current.busy = False

    def check(self, path, frame):
        key = self.key(path)
        if key in self.forbidden:
            self.refused.append(os.fsdecode(path))
            raise PermissionError("Forbidden archive opened: " + os.fsdecode(path))
        if not key.startswith(self.test_cache):
            return
        if self.ledger_written:
            self.counts["after_ledger"] += 1
        elif _called_from(frame, sha256_file.__code__):
            self.counts["hash_before_ledger"] += 1
        else:
            self.counts["read_before_ledger"] += 1
            self.refused.append(os.fsdecode(path))
            raise PermissionError("Test cache read before the ledger: " + os.fsdecode(path))

    def report(self):
        return dict(**self.counts, refused=list(self.refused), ledger_written=self.ledger_written)


# Spec, preflight and frozen code --------------------------------------------------------------


def load_spec(path=PLAN):
    spec = read_json(path)
    if spec["protocol"] != PROTOCOL or spec["locked"]["by"] != "PhatLavar":
        raise ValueError("Expected the locked " + PROTOCOL + " config")
    if spec["systems"] != [*ARMS, *(arm + "_hmm" for arm in spec["hmm_arms"])]:
        raise ValueError("Unexpected system list")
    return spec


def preflight(spec, receipt=None):
    """Refuse when the test was opened before, its analysis exists or a receipt would be lost."""
    ledger = Path(spec["test_guard"]["ledger"])
    if ledger.exists():
        raise guard.TestAlreadyOpened(
            "The Billboard test was already opened for this run identity: " + ledger.as_posix()
        )
    if Path(spec["outputs"]["analysis"]).exists():
        raise FileExistsError("Preserve previous analyses: " + spec["outputs"]["analysis"])
    if receipt is not None and Path(receipt).exists():
        raise FileExistsError("Preserve earlier receipts: " + Path(receipt).as_posix())


def frozen_code(spec_path, spec):
    return dict(
        plan=Path(spec_path).as_posix(),
        plan_sha256_lf=lf_sha256(spec_path),
        s2a_plan_sha256_lf=lf_sha256(spec["s2a_plan"]),
        source_sha256_lf={
            p.as_posix(): lf_sha256(p) for p in sorted(Path("src/acr").rglob("*.py"))
        },
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    )


# Step 2: pins ---------------------------------------------------------------------------------


def require(checks, name, passed, **details):
    if not checks.record(name, passed, **details):
        raise Stop(f"STOP: pin check {name} failed: {details}")


def gs_train_ids():
    """The G/S train ids `load_inputs` requires of the frozen normalization."""
    return sorted(
        c + "/" + rid
        for c in ("guitarset", "swd")
        for rid, role in chroma.roster(c, False).items()
        if role == "train"
    )


def load_frozen(spec, checks):
    """Every non-test pin; returns the frozen students, lambdas, normalization and receipt rows."""
    s = spec["sources"]
    plan_path = spec["s2a_plan"]
    require(
        checks,
        "s2a_config",
        lf_sha256(plan_path) == spec["s2a_plan_sha256_lf"],
        path=plan_path,
        pinned=spec["s2a_plan_sha256_lf"],
    )
    plan = load_plan(plan_path)
    for key in ("result_verification", "independent_verification", "billboard_split", "t1_summary"):
        require(checks, key, lf_sha256(s[key]) == s[key + "_sha256_lf"], path=s[key])
    receipt = read_json(s["result_verification"])
    independent = read_json(s["independent_verification"])
    receipt_gate = receipt["gate"]["recomputed_from_rescored"]
    require(
        checks,
        "receipts",
        receipt["status"] == "passed"
        and receipt["results"]["sha256"] == s["results_sha256"]
        and receipt["checkpoints"]["sha256"] == s["checkpoints_sha256"]
        and receipt_gate["verdict"] == spec["validity"]["expected_dev_verdict"]
        and receipt_gate["test_authorized"] is True
        and independent["status"] == "verified"
        and independent["verdict"] == spec["validity"]["expected_dev_verdict"],
        receipt_status=receipt["status"],
        independent_status=independent["status"],
    )
    teacher = plan["teacher"]["normalization"]
    require(
        checks,
        "spec_matches_s2a_config",
        spec["seeds"] == plan["seeds"]
        and spec["hmm_arms"] == plan["hmm_controls"]
        and all(spec["bootstrap"][k] == plan["bootstrap"][k] for k in ("resamples", "seed"))
        and spec["bootstrap"]["interval"] == plan["bootstrap"]["interval"]
        and all(spec["normalization"][k] == teacher[k] for k in teacher),
    )

    results_sha = sha256_file(s["results"])
    require(checks, "results_zip", results_sha == s["results_sha256"], sha256=results_sha)
    archive = ManifestArchive(s["results"], verify.ROOT, s["results_sha256"])
    mismatch = manifest_mismatches(archive)
    require(checks, "results_manifest", not any(mismatch.values()), **mismatch)
    config_member = "inputs/" + Path(plan_path).as_posix()
    archived_config = archive.raw(config_member).replace(b"\r\n", b"\n")
    require(
        checks,
        "archived_config",
        sha256_bytes(archived_config) == spec["s2a_plan_sha256_lf"],
    )
    bank = archive.json("bank/full/metadata.json")
    normalization = bank["normalization"]
    require(
        checks,
        "normalization",
        all(normalization[k] == spec["normalization"][k] for k in ("mean", "std", "fit_partition"))
        and normalization["train_ids"] == gs_train_ids(),
        mean=normalization["mean"],
        std=normalization["std"],
        train_ids=len(normalization["train_ids"]),
    )
    cache_root = read_json(plan["billboard_plan"])["cache_root"]
    dev_references = archive.raw(f"inputs/{cache_root}/full/billboard/references.json")

    checkpoints_sha = sha256_file(s["checkpoints"])
    require(
        checks,
        "checkpoints_zip",
        checkpoints_sha == s["checkpoints_sha256"],
        sha256=checkpoints_sha,
    )
    expected = {f"full/{seed}/{arm}/train/best.pt" for seed in spec["seeds"] for arm in ARMS}
    selected = receipt["checks"]["selection_and_pairing"]["selected"]
    lambdas_receipt = receipt["checks"]["student_hmm_lambda"]["students"]
    models, states, lambdas, problems = {}, {}, {}, []
    with verify.open_checkpoints(s["checkpoints"], expected, checks) as weights:
        require(checks, "checkpoint_members_ok", checks.results["checkpoint_members"]["passed"])
        for seed in spec["seeds"]:
            for arm in ARMS:
                name = f"{seed}/{arm}"
                prefix = f"full/{seed}/{arm}/train/"
                run = archive.json(prefix + "run.json")
                metrics = archive.json(prefix + "metrics.json")
                content = weights.read(verify.ROOT + prefix + "best.pt")
                saved = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
                state = state_sha256(saved["state_dict"])
                config = run["identity"]["config"]["model"]
                wanted = dict(
                    complete=run["status"] == "complete",
                    bytes=sha256_bytes(content) == run["artifact_sha256"]["best.pt"],
                    state=state == selected[name]["selected_state_sha256"],
                    metrics=metrics["selected_state_sha256"] == state,
                    update=saved["update"] == selected[name]["selected_update"],
                    model=config == dict(bank["model_config"], **plan["student"]),
                )
                problems += [f"{name}: {k}" for k, ok in wanted.items() if not ok]
                model = BTCFrame(config)
                model.load_state_dict(saved["state_dict"], strict=True)
                model.eval().requires_grad_(False)
                models[seed, arm] = model
                states[name] = state
                if arm not in spec["hmm_arms"]:
                    continue
                decoded = archive.json(f"full/{seed}/{arm}/hmm/metrics.json")
                recorded = lambdas_receipt[name]
                value = spec["student_lambda"][arm][str(seed)]
                if not (
                    recorded["status"] == "matched"
                    and recorded["penalty"] == value
                    and decoded["penalty"] == value
                    and decoded["calibration"]["status"] == "matched"
                    and decoded["selected_state_sha256"] == state
                ):
                    problems.append(f"{name}: lambda")
                lambdas[name] = value
    require(checks, "checkpoints_and_lambda", not problems, problems=problems, loaded=len(models))
    return dict(
        plan=plan,
        models=models,
        states=states,
        lambdas=lambdas,
        normalization=normalization,
        receipt_rows=receipt["rescoring_endpoints"],
        receipt_gate=receipt_gate,
        dev_references_sha256_lf=sha256_bytes(dev_references.replace(b"\r\n", b"\n")),
        consumed=archive.consumed,
    )


def check_test_cache(spec, checks):
    """T1 test cache bytes against the committed T1 pins: hashing and listing only, no parsing."""
    s = spec["sources"]
    pinned = read_json(s["t1_summary"])["test_cache"]
    folder = Path(s["test_cache"])
    artifacts = pinned["artifact_sha256"]
    present = set(os.listdir(folder))
    mismatches = byte_mismatches(folder, sorted(artifacts), artifacts)
    metadata = sha256_file(folder / "metadata.json")
    ids = holdout.representatives(s["billboard_split"], "test")
    pinned_ids = sorted(n.removesuffix(".npz") for n in artifacts if n.endswith(".npz"))
    require(
        checks,
        "test_cache_bytes",
        Path(pinned["path"]) == folder
        and present == set(artifacts) | {"metadata.json"}
        and not mismatches
        and metadata == s["test_cache_metadata_sha256"]
        and ids == pinned_ids
        and len(ids) == spec["data"]["test_recordings"],
        files_hashed=len(artifacts) + 1,
        mismatches=mismatches,
        unexpected=sorted(present - set(artifacts) - {"metadata.json"}),
        metadata_sha256=metadata,
        recordings=len(ids),
        ids_equal_split_representatives=ids == pinned_ids,
    )
    return ids


# Songs and scoring ----------------------------------------------------------------------------


def build_songs(cache, ids, references, normalization):
    """Student songs as `load_inputs` builds dev songs; only `times` and `x` are read."""
    cache, songs = Path(cache), {}
    for rid in ids:
        with np.load(cache / (rid + ".npz"), allow_pickle=False) as saved:
            times, x = saved["times"][::STRIDE], saved["x"][::STRIDE]
        coverage = min(references[rid]["duration"], float(times[-1]) + COVERAGE_TAIL_SECONDS)
        weights = np.diff(np.r_[times, coverage])
        if times[0] != 0 or np.any(weights <= 0):
            raise ValueError("Invalid native frame time/coverage domain: " + rid)
        songs[rid] = dict(
            x=((x - normalization["mean"]) / normalization["std"]).astype(np.float32),
            times=times,
            y=np.full(len(times), LABELS_NOT_LOADED, dtype=np.int64),
            coverage_end=coverage,
            weights=weights.astype(np.float32),
        )
    return songs


def score_system(model, songs, references, decode=None):
    """Pooled row (points), per-song evaluator metrics and per-song rows of one system."""
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "system"
        result = evaluate(model, songs, references, out, decode=decode)
        per_song = read_json(out / "per_song.json")
        estimates = {rid: read_lab((out / (rid + ".lab")).read_bytes()) for rid in references}
    sevenths = dict(correct=0.0, eligible=0.0)
    recordings = []
    for rid, ref in sorted(references.items()):
        events = ref["events"]
        ri, rl = timeline(events, ref["duration"], [e["value"] for e in events], "X")
        value = score(ri, rl, *estimates[rid], names=("sevenths",))["metrics"]["sevenths"]
        sevenths["correct"] += value["correct_seconds"]
        sevenths["eligible"] += value["eligible_seconds"]
        recordings.append(
            dict(
                recording=rid,
                tetrads=per_song[rid]["metrics"]["tetrads"]["score"],
                sevenths=value["score"],
                duration=ref["duration"],
            )
        )
    m = result["metrics"]
    row = {name: None if m[name]["score"] is None else 100 * m[name]["score"] for name in METRICS}
    row["sevenths"] = (
        100 * sevenths["correct"] / sevenths["eligible"] if sevenths["eligible"] else None
    )
    row["boundary_f1"] = (
        None if result["boundary"]["f1"] is None else 100 * result["boundary"]["f1"]
    )
    for key in BOUNDARY_KEYS:
        f1 = result["boundary_tolerances"][key]["f1"]
        row["boundary_f1_" + key] = None if f1 is None else 100 * f1
    segmentation = result["segmentation_duration_weighted"]
    row["over"], row["under"] = 100 * segmentation["over"], 100 * segmentation["under"]
    row["seg"] = seg(row["over"], row["under"])
    row["changes_per_song"] = result["predicted_changes_per_song"]
    return row, per_song, recordings


def score_split(frozen, songs, references, spec, label):
    """All 6 systems x seeds on one split with the frozen students and recorded lambdas."""
    systems, per_song, recordings = {}, {}, []
    for seed in spec["seeds"]:
        systems[seed], per_song[seed] = {}, {}
        for arm in ARMS:
            model = frozen["models"][seed, arm]
            jobs = [(arm, None)]
            if arm in spec["hmm_arms"]:
                jobs.append((arm + "_hmm", viterbi_decoder(frozen["lambdas"][f"{seed}/{arm}"])))
            for system, decode in jobs:
                row, songs_metrics, rows = score_system(model, songs, references, decode)
                systems[seed][system] = row
                per_song[seed][system] = songs_metrics
                recordings += [dict(split=label, seed=seed, system=system, **r) for r in rows]
                log(label, seed, system, "Tetrads", round(row["tetrads"], 4))
    return systems, per_song, recordings


def contrasts(systems, seeds, names):
    result = {}
    for name in names:
        first, second = name.split("_minus_", 1)
        per_seed = [systems[s][first]["tetrads"] - systems[s][second]["tetrads"] for s in seeds]
        result[name] = dict(per_seed=per_seed, mean=sum(per_seed) / len(per_seed))
    return result


def meets(row, rule):
    count = sum(v >= rule["margin"] for v in row["per_seed"])
    return row["mean"] >= rule["margin"] and count >= rule["minimum_seeds"], count


def test_outcome(contrast_rows, rule):
    """Locked reading of the test: primary outcome plus descriptive secondary labels."""
    primary = contrast_rows[rule["primary"]]
    passed, count = meets(primary, rule)
    if primary["mean"] <= 0:
        outcome = "REVERSED"
    elif passed:
        outcome = "CONFIRMED"
    else:
        outcome = "NOT CONFIRMED"
    secondary = {}
    for group in ("replication", "disagreement"):
        for name in rule[group]:
            ok, seeds = meets(contrast_rows[name], rule)
            secondary[name] = dict(
                meets_margin=ok,
                seeds_meeting=seeds,
                label=rule[group + "_labels"]["meets" if ok else "fails"],
            )
    return dict(
        outcome=outcome,
        primary=dict(name=rule["primary"], seeds_meeting=count, **primary),
        margin=rule["margin"],
        minimum_seeds=rule["minimum_seeds"],
        secondary=secondary,
    )


def bootstrap(per_song, spec):
    pairs = spec["bootstrap"]["pairs"]
    return {
        str(seed): {
            f"{x}-{y}": paired_bootstrap(per_song[seed][x], per_song[seed][y], spec["bootstrap"])
            for x, y in pairs
        }
        for seed in spec["seeds"]
    }


# Step 3: validity V ---------------------------------------------------------------------------


def receipt_key(seed, system):
    if system.endswith("_hmm"):
        return f"{seed}/{system[0]}+HMM/billboard"
    return f"{seed}/{system}/selected/billboard"


def validity(dev_systems, frozen, spec):
    """Dev rows within tolerance of the receipt's rescored rows; recomputed gate identical."""
    v = spec["validity"]
    rows, maxima = {}, {m: 0.0 for m in v["compared_metrics"]}
    for seed in spec["seeds"]:
        for system in spec["systems"]:
            mine = dev_systems[seed][system]
            recorded = frozen["receipt_rows"][receipt_key(seed, system)]["rescored"]
            difference = {m: verify.difference(mine[m], recorded[m]) for m in maxima}
            for m, value in difference.items():
                maxima[m] = max(maxima[m], value)
            rows[f"{seed}/{system}"] = dict(
                scored={m: mine[m] for m in maxima},
                receipt={m: recorded[m] for m in maxima},
                abs_difference=difference,
            )
    gate_rows = {}
    for seed in spec["seeds"]:
        gate_rows[seed] = {
            arm: dict(
                tetrads=dev_systems[seed][arm]["tetrads"],
                boundary_f1=dev_systems[seed][arm]["boundary_f1"],
                guitarset=frozen["receipt_rows"][f"{seed}/{arm}/selected/guitarset"]["rescored"][
                    "tetrads"
                ],
                swd=frozen["receipt_rows"][f"{seed}/{arm}/selected/swd"]["rescored"]["tetrads"],
            )
            for arm in ARMS
        }
        gate_rows[seed]["a_hmm"] = dev_systems[seed]["a_hmm"]["tetrads"]
    gate = verify.locked_gate(gate_rows, frozen["plan"])
    problems = verify.gate_differences(gate, frozen["receipt_gate"], v["gate_tolerance_points"])
    within = all(value <= v["max_abs_points"] for value in maxima.values())
    passed = (
        len(rows) == v["endpoints"]
        and within
        and gate["verdict"] == v["expected_dev_verdict"]
        and not problems
    )
    return dict(
        passed=passed,
        endpoints=len(rows),
        max_abs_points=v["max_abs_points"],
        max_abs_difference_points=maxima,
        within_tolerance=within,
        gate=gate,
        gate_differences=problems,
        seeds_meeting={
            name: None if row is None else row["seeds_meeting"]
            for name, row in gate["contrasts"].items()
        },
        receipt_seeds_meeting={
            name: None if row is None else row["seeds_meeting"]
            for name, row in frozen["receipt_gate"]["contrasts"].items()
        },
        endpoint_rows=rows,
    )


def load_dev(spec, frozen, limit=None):
    """Billboard dev songs (exposed development) from the validated local whole-record cache."""
    source = read_json(frozen["plan"]["billboard_plan"])
    cache = chroma.cache_path(source, "billboard", False)
    if Path(cache) != Path(spec["sources"]["dev_cache"]):
        raise Stop("STOP: dev cache path differs from the config")
    tools = read_json(Path(source["tools_root"]) / "tools.json")
    meta = chroma.validate(cache, chroma.identity(source, "billboard", False, tools))
    ids = sorted(r for r, role in meta["identity"]["roles"].items() if role == "validation")
    if len(ids) != spec["data"]["dev_recordings"]:
        raise Stop("STOP: unexpected Billboard dev count")
    if lf_sha256(cache / "references.json") != frozen["dev_references_sha256_lf"]:
        raise Stop("STOP: dev references differ from the archived Kaggle snapshot")
    test = set(holdout.representatives(spec["sources"]["billboard_split"], "test"))
    if test & set(meta["identity"]["roles"]):
        raise Stop("STOP: a test recording is present in the dev cache")
    ids = ids[:limit] if limit else ids
    references = {rid: r for rid, r in read_json(cache / "references.json").items() if rid in ids}
    songs = build_songs(cache, ids, references, frozen["normalization"])
    return dict(
        cache=Path(cache).as_posix(),
        ids=ids,
        songs=songs,
        references=references,
        cache_metadata_sha256=sha256_file(Path(cache) / "metadata.json"),
    )


# Frozen parameters ----------------------------------------------------------------------------


def frozen_parameters(frozen, spec, test_ids):
    return dict(
        protocol=PROTOCOL,
        selected_state_sha256=frozen["states"],
        student_lambda=frozen["lambdas"],
        normalization={k: frozen["normalization"][k] for k in ("mean", "std", "fit_partition")},
        systems=spec["systems"],
        test_recordings=test_ids,
        test_rule={k: spec["test_rule"][k] for k in ("primary", "margin", "minimum_seeds")},
    )


def recheck(frozen, parameters, parameters_hash):
    """Problems if the frozen parameters or any live student changed since the ledger."""
    problems = []
    if guard.parameters_sha256(parameters) != parameters_hash:
        problems.append("frozen parameter hash changed")
    if parameters["student_lambda"] != frozen["lambdas"]:
        problems.append("student lambda changed")
    for (seed, arm), model in frozen["models"].items():
        if state_sha256(model.state_dict()) != frozen["states"][f"{seed}/{arm}"]:
            problems.append(f"{seed}/{arm}: student weights changed")
    return problems


# Outputs --------------------------------------------------------------------------------------


def table_rows(split, systems, seeds):
    rows = []
    names = list(next(iter(systems.values())))
    for system in names:
        for seed in seeds:
            rows.append(dict(split=split, seed=seed, system=system, **systems[seed][system]))
        keys = systems[seeds[0]][system]
        mean = {
            k: (
                None
                if any(systems[s][system][k] is None for s in seeds)
                else sum(systems[s][system][k] for s in seeds) / len(seeds)
            )
            for k in keys
        }
        rows.append(dict(split=split, seed="mean", system=system, **mean))
    return rows


def write_outputs(output, summary, table, recordings, run):
    output = Path(output)
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    if table:
        write_rows(output / "main-table.csv", table)
    if recordings:
        write_rows(output / "recordings.csv", recordings)
    run["artifact_sha256"] = {
        p.relative_to(output).as_posix(): sha256_file(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    write_json(output / "run.json", run)
    log("Wrote", output.as_posix())


def runtime():
    return dict(
        device="cpu",
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        mir_eval=mir_eval.__version__,
        threads=torch.get_num_threads(),
    )


# Orchestration --------------------------------------------------------------------------------


NOT_VERIFIED = [
    "Bitwise CUDA reproduction: students are scored on CPU; dev agreement is checked by V.",
    "The pre-refactor pseudo-label bank identity is not re-validated (not an input to this step).",
    "Byte identity of acr.evaluation.student on main with the tag evaluator (numerical "
    "agreement only, checked by V).",
    "GuitarSet/SWD dev Tetrads are taken from the receipt's rescored rows, not rescored here.",
]


def main(
    spec_path=PLAN,
    mode="full",
    output=None,
    receipt=None,
    smoke_songs=None,
    frozen_loader=load_frozen,
    dev_loader=load_dev,
    clock=time.perf_counter,
):
    """mode: "full" (the single real run), "dry" (stop before the ledger) or "smoke"."""
    if mode not in ("full", "dry", "smoke"):
        raise ValueError("Unknown mode")
    spec = load_spec(spec_path)
    analysis = Path(spec["outputs"]["analysis"])
    if mode == "smoke":
        output = Path(output)
        if output.exists() or output.resolve() == analysis.resolve():
            raise FileExistsError("Use a fresh smoke output folder outside the analysis path")
    else:
        receipt = Path(receipt or spec["outputs"]["setup_receipt"]) if mode == "dry" else None
        preflight(spec, receipt)
        output = analysis
    started = clock()
    frozen_code_record = frozen_code(spec_path, spec)
    if mode == "full" and frozen_code_record["dirty"]:
        raise Stop("STOP: the single real run requires a clean committed tree (dirty=false)")
    checks = verify.Checks()
    ledger_path = Path(spec["test_guard"]["ledger"])
    with AccessGuard(spec["forbidden_paths"], spec["sources"]["test_cache"]) as access:
        # (2) Pins and test cache byte hashes.
        try:
            frozen = frozen_loader(spec, checks)
            test_ids = check_test_cache(spec, checks)
        except Stop as error:
            if mode != "dry":
                raise
            elapsed = clock() - started
            return write_receipt(
                receipt, spec, frozen_code_record, checks, access, None, elapsed, "STOP", str(error)
            )
        parameters = frozen_parameters(frozen, spec, test_ids)
        parameters_hash = guard.parameters_sha256(parameters)

        # (3) Validity V on Billboard dev with the test scoring code.
        dev = dev_loader(spec, frozen, smoke_songs if mode == "smoke" else None)
        dev_systems, _, dev_recordings = score_split(
            frozen, dev["songs"], dev["references"], spec, "billboard_dev"
        )
        v = validity(dev_systems, frozen, spec)
        log("Validity", v["passed"], v["max_abs_difference_points"], v["gate"]["verdict"])

        # (4) Budget, then the ledger.
        elapsed = clock() - started
        status = guard.before_test(
            smoke=mode == "smoke",
            validity_only=mode == "dry",
            unmatched=False,
            valid=v["passed"],
            elapsed_seconds=elapsed,
            cap_hours=spec["budget"]["max_cpu_hours"],
        )
        budget_ok = elapsed <= 3600 * spec["budget"]["max_cpu_hours"]
        if mode == "dry":
            if status == "validity_only_passed":
                status = "stopped_before_ledger" if budget_ok else "STOP_budget_exceeded"
            return write_receipt(
                receipt,
                spec,
                frozen_code_record,
                checks,
                access,
                v,
                elapsed,
                status,
                None,
                dict(
                    parameters_sha256=parameters_hash,
                    test_recordings=len(test_ids),
                    dev=dict(
                        cache=dev["cache"],
                        recordings=len(dev["ids"]),
                        cache_metadata_sha256=dev["cache_metadata_sha256"],
                    ),
                    budget=dict(
                        elapsed_seconds=elapsed,
                        cap_hours=spec["budget"]["max_cpu_hours"],
                        within=budget_ok,
                    ),
                    would_open_test=v["passed"] and budget_ok,
                    consumed_results_members=frozen["consumed"],
                ),
            )

        summary = dict(
            protocol=PROTOCOL,
            mode=mode,
            validity=v,
            dev_systems={str(s): r for s, r in dev_systems.items()},
            frozen_parameters_sha256=parameters_hash,
            exposure=dict(
                billboard_dev="exposed development; validity check only",
                billboard_test="held-out, one shot; the only split read by the test rule",
            ),
            test_opened=False,
        )
        table = table_rows("billboard_dev_validity", dev_systems, spec["seeds"])
        run = dict(
            protocol=PROTOCOL,
            mode=mode,
            frozen=frozen_code_record,
            frozen_parameters=parameters,
            consumed_results_members=frozen["consumed"],
            runtime=runtime(),
            checks=checks.results,
        )

        def finish(final, recordings):
            summary["status"] = run["status"] = final
            summary["access"] = run["access"] = access.report()
            run["seconds"] = clock() - started
            write_outputs(output, summary, table, recordings, run)
            return summary

        if mode == "smoke":
            # Dev songs stand in for test songs on the test scoring path; no ledger.
            stand_in = build_songs(
                dev["cache"], dev["ids"], dev["references"], frozen["normalization"]
            )
            test_systems, test_per_song, test_recordings = score_split(
                frozen, stand_in, dev["references"], spec, "smoke_stand_in"
            )
            rows = contrasts(test_systems, spec["seeds"], contrast_names(spec))
            summary["smoke_stand_in"] = dict(
                note="SMOKE: dev recordings stand in for test; carries no test meaning",
                recordings=dev["ids"],
                systems={str(s): r for s, r in test_systems.items()},
                contrasts=rows,
                reading=test_outcome(rows, spec["test_rule"]),
                bootstrap=bootstrap(test_per_song, spec),
                frozen_recheck=recheck(frozen, parameters, parameters_hash),
            )
            table += table_rows("smoke_stand_in", test_systems, spec["seeds"])
            if ledger_path.exists():
                raise AssertionError("A smoke run must never create the ledger")
            return finish(status, dev_recordings + test_recordings)

        if status != "open_test":
            return finish(status, dev_recordings)

        # (5) Open the test exactly once: the ledger first, then the first test read.
        ledger = guard.open_test(
            spec,
            dict(
                protocol=PROTOCOL,
                opened_at=datetime.now(timezone.utc).isoformat(),
                output=output.as_posix(),
                frozen=frozen_code_record,
                frozen_parameters=parameters,
                frozen_parameters_sha256=parameters_hash,
                validity={k: v[k] for k in v if k != "endpoint_rows"},
                test_recordings=test_ids,
            ),
        )
        access.ledger_written = True
        summary["test_opened"] = True
        summary["test_ledger"] = ledger.as_posix()
        cache = Path(spec["sources"]["test_cache"])
        references = read_json(cache / "references.json")
        if sorted(references) != test_ids:
            raise ValueError("Test references differ from the 111 split representatives")
        songs = build_songs(cache, test_ids, references, frozen["normalization"])
        test_systems, test_per_song, test_recordings = score_split(
            frozen, songs, references, spec, "billboard_test"
        )
        problems = recheck(frozen, parameters, parameters_hash)
        rows = contrasts(test_systems, spec["seeds"], contrast_names(spec))
        summary["test"] = dict(
            recordings=test_ids,
            systems={str(s): r for s, r in test_systems.items()},
            contrasts=rows,
            reading=test_outcome(rows, spec["test_rule"]) if not problems else None,
            bootstrap=bootstrap(test_per_song, spec),
            frozen_recheck=dict(passed=not problems, problems=problems),
        )
        summary["not_verified"] = NOT_VERIFIED
        table += table_rows("billboard_test", test_systems, spec["seeds"])
        return finish(
            "complete" if not problems else "INVALID_frozen_changed",
            dev_recordings + test_recordings,
        )


def contrast_names(spec):
    rule = spec["test_rule"]
    names = [rule["primary"], *rule["replication"], *rule["disagreement"]]
    return list(dict.fromkeys(names))


def write_receipt(path, spec, code, checks, access, v, elapsed, status, error, extra=None):
    """Stop-before-ledger receipt: pins, V and budget; the test is never opened."""
    record = dict(
        protocol=PROTOCOL,
        receipt="setup-verification (stop before ledger)",
        date=datetime.now(timezone.utc).date().isoformat(),
        status=status,
        error=error,
        frozen=dict(code, source_sha256_lf_files=len(code["source_sha256_lf"])),
        checks=checks.results,
        validity=v,
        elapsed_seconds=elapsed,
        ledger_exists=Path(spec["test_guard"]["ledger"]).exists(),
        access=access.report(),
        test_opened=False,
        runtime=runtime(),
        **(extra or {}),
        not_verified=NOT_VERIFIED
        + ["The test scoring step itself (by design: D5, run only after PhatLavar says go)."],
    )
    path = Path(path)
    if path.exists():
        raise FileExistsError("Preserve earlier receipts: " + path.as_posix())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    log("Status", status, "->", Path(path).as_posix())
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stop-before-ledger", action="store_true")
    mode.add_argument("--smoke", type=int, metavar="DEV_SONGS")
    parser.add_argument("--output", type=Path, help="smoke output folder")
    parser.add_argument("--receipt", type=Path, help="stop-before-ledger receipt path")
    args = parser.parse_args()
    if args.smoke is not None and args.output is None:
        parser.error("--smoke needs --output")
    result = main(
        args.plan,
        "smoke" if args.smoke is not None else "dry" if args.stop_before_ledger else "full",
        output=args.output,
        receipt=args.receipt,
        smoke_songs=args.smoke,
    )
    print(result["status"])
    raise SystemExit(0 if result["status"] in ("complete", "stopped_before_ledger", "smoke") else 1)
