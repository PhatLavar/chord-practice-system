"""S2a: one local CPU bank of frozen-F pseudo-labels (b argmax, c smoothed, d Viterbi).

Hidden songs are read through the feature-only path (`acr.data.pseudo.hidden_features`);
no hidden, development or test label enters any target. Development labels are used only
to score the F replay validity check.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import zipfile

import numpy as np
import scipy
import torch

from acr.data.guitarset.cqt import digest
from acr.data.multicorpus import read
from acr.data.pseudo import FEATURES, hidden_features, hidden_roster, hidden_song, smooth_argmax
from acr.data.student import load_inputs
from acr.evaluation import hmm
from acr.evaluation.btc import evaluate as frame_evaluate
from acr.experiments.student_targets import frozen_model, restore
from acr.models.btc import predict_frames
from acr.training.btc import state_hash, write_json
from acr.training.pseudo import PSEUDO_ARMS, load_plan
from acr.training.student import load_plan as load_s1_plan

INPUT_NAME = "s2a-pseudo-bank-v1"
IDENTITY_FILES = (
    "src/acr/data/pseudo.py",
    "src/acr/data/nnls.py",
    "src/acr/data/billboard/admission.py",
    "src/acr/evaluation/hmm.py",
    "src/acr/experiments/pseudo_targets.py",
    "src/acr/models/btc.py",
)
SMOKE_SONGS, SMOKE_FRAMES = 3, 216


def lf_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def bank_identity(plan_path, smoke):
    """Runtime-independent identity: recomputable on Kaggle from the same Git revision."""
    plan = load_plan(plan_path)
    roster = hidden_roster(plan["pseudo"]["split"])
    if len(roster) != plan["pseudo"]["representatives"]:
        raise ValueError("Unexpected train_hidden representative count")
    return dict(
        protocol="s2a-pseudo-bank-v1",
        plan_sha256_lf=lf_digest(plan_path),
        smoke=smoke,
        roster=roster[:SMOKE_SONGS] if smoke else roster,
        frames_limit=SMOKE_FRAMES if smoke else None,
        teacher={k: plan["teacher"][k] for k in ("checkpoint_sha256", "state_sha256")},
        features_sha256=plan["pseudo"]["features_sha256"],
        viterbi_lambda=plan["viterbi"]["lambda"],
        smoothing={
            k: plan["smoothing"][k]
            for k in ("sigma_grid_frames", "bisection_steps", "count_tolerance")
        },
        split_sha256_lf=lf_digest(plan["pseudo"]["split"]),
        source_sha256_lf={f: lf_digest(f) for f in IDENTITY_FILES},
    )


def agreement(first, second, weights):
    same = sum(float(w[a == b].sum()) for a, b, w in zip(first, second, weights))
    return same / sum(float(w.sum()) for w in weights)


def pooled_statistics(labels, weights):
    """Change rate, X/N time fractions and pairwise duration agreement; no references."""
    pairs = sum(len(w) - 1 for w in weights)
    seconds = sum(float(w.sum()) for w in weights)
    result = {}
    for arm, paths in labels.items():
        changes = sum(hmm.count_changes(p) for p in paths)
        result[arm] = dict(
            changes=changes,
            changes_per_song=changes / len(paths),
            change_rate=changes / pairs,
            unknown_fraction=sum(float(w[p == 168].sum()) for p, w in zip(paths, weights))
            / seconds,
            no_chord_fraction=sum(float(w[p == 169].sum()) for p, w in zip(paths, weights))
            / seconds,
        )
    arms = sorted(labels)
    result["agreement"] = {
        f"{a}-{b}": agreement(labels[a], labels[b], weights)
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    }
    return result


def match_sigma(logits, target, spec):
    """Label-free sigma: Step 0 calibrate() on pooled predicted changes of smoothed argmax."""

    def count(values):
        return [sum(hmm.count_changes(smooth_argmax(z, s)) for z in logits) for s in values]

    return hmm.calibrate(
        count, target, spec["sigma_grid_frames"], spec["bisection_steps"], spec["count_tolerance"]
    )


def replay(model, plan, normalization, smoke):
    """Validity: F argmax on Billboard dev reproduces Step 0 A0 Tetrads (labels score only)."""
    data = load_inputs(dict(billboard_plan=plan["billboard_plan"]), normalization, smoke)
    result = frame_evaluate(
        model, data["validation"]["billboard"], data["references"]["billboard"], save_logits=False
    )
    tetrads = 100 * result["metrics"]["tetrads"]["score"]
    spec = plan["gate"]["validity"]
    difference = abs(tetrads - spec["replay_reference_a0_tetrads_points"])
    return dict(
        recordings=len(data["validation"]["billboard"]),
        tetrads=tetrads,
        reference=spec["replay_reference_a0_tetrads_points"],
        abs_points=difference,
        passed=None if smoke else difference <= spec["replay_max_abs_tetrads_points"],
        cache_metadata_sha256=data["cache_metadata_sha256"]["billboard"],
    )


def generate(plan_path, output, teachers, smoke=False, features=FEATURES):
    plan, output = load_plan(plan_path), Path(output)
    if output.exists():
        raise FileExistsError("Preserve existing pseudo-label banks; choose a fresh output")
    torch.set_num_threads(4)
    started = time.monotonic()
    identity = bank_identity(plan_path, smoke)
    if digest(Path(features)) != plan["pseudo"]["features_sha256"]:
        raise ValueError("Chordino feature archive differs from the P0 pin")
    s1_plan_path = Path(plan["s1_plan"])
    s1_plan = load_s1_plan(s1_plan_path)
    bundle = Path(plan["teacher"]["bundle"])
    if digest(bundle) != plan["teacher"]["bundle_sha256"]:
        raise ValueError("Frozen F bundle differs from its pin")
    info = restore(s1_plan_path, teachers, bundle, bundle)
    model = frozen_model(teachers, "F", s1_plan, "cpu")
    pin = plan["teacher"]
    normalization = info["F"]["normalization"]
    if (
        info["F"]["checkpoint_sha256"] != pin["checkpoint_sha256"]
        or info["F"]["state_sha256"] != pin["state_sha256"]
        or any(normalization[k] != v for k, v in pin["normalization"].items())
    ):
        raise ValueError("Restored F differs from the S2a teacher pin")
    before = info["F"]["state_sha256"]
    output.mkdir(parents=True)
    meta = dict(status="generating", identity=identity, artifact_sha256={})

    def seal():
        write_json(output / "metadata.json.part", meta)
        (output / "metadata.json.part").replace(output / "metadata.json")

    seal()
    try:
        meta["replay"] = replay(model, plan, normalization, smoke)
        print("F dev replay", json.dumps(meta["replay"]), flush=True)
        if meta["replay"]["passed"] is False:
            raise ValueError("F CPU replay differs from Step 0 A0; STOP")
        songs, logits = {}, {}
        for rid, times, x in hidden_features(identity["roster"], features):
            song = hidden_song(times, x, plan["pseudo"]["frame_stride"], identity["frames_limit"])
            normalized = (song["x"] - normalization["mean"]) / normalization["std"]
            z = predict_frames(model, normalized.astype(np.float32))
            if z.shape != (170, len(song["times"])) or not torch.isfinite(z).all():
                raise ValueError("F did not return finite logits for every hidden frame")
            songs[rid], logits[rid] = song, z.double().T.numpy()
            print("Hidden F inference", len(songs), "/", len(identity["roster"]), rid, flush=True)
        rids = sorted(songs)
        lam = plan["viterbi"]["lambda"]
        labels = dict(
            b=[logits[r].argmax(1).astype(np.int64) for r in rids],
            d=[
                hmm.viterbi_penalty(
                    torch.log_softmax(torch.from_numpy(logits[r]), dim=1).numpy(), [lam]
                )[0]
                for r in rids
            ],
        )
        target = sum(hmm.count_changes(p) for p in labels["d"])
        calibration = match_sigma([logits[r] for r in rids], target, plan["smoothing"])
        meta["smoothing_calibration"] = calibration
        print("Sigma", calibration["status"], calibration.get("penalty"), flush=True)
        if calibration["status"] == "matched":
            sigma = calibration["penalty"]
        elif smoke and calibration["status"] == "skipped_band":
            # Execution check only: a few clipped songs cannot hit a +-1% integer band.
            sigma = calibration["nearest_penalty"]
        else:
            raise ValueError("Sigma did not match d's change count within tolerance; STOP")
        labels["c"] = [smooth_argmax(logits[r], sigma) for r in rids]
        weights = [songs[r]["weights"] for r in rids]
        meta["pooled"] = pooled_statistics(labels, weights)
        meta["records"] = {}
        (output / "billboard").mkdir()
        for i, rid in enumerate(rids):
            name = f"billboard/{rid}.npz"
            arrays = dict(
                times=songs[rid]["times"],
                x=songs[rid]["x"],
                weights=songs[rid]["weights"],
                coverage_end=np.float64(songs[rid]["coverage_end"]),
                **{arm: labels[arm][i] for arm in PSEUDO_ARMS},
            )
            with (output / (name + ".part")).open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            (output / (name + ".part")).replace(output / name)
            meta["artifact_sha256"][name] = digest(output / name)
            meta["records"][rid] = dict(
                partition="train_hidden",
                frames=len(weights[i]),
                seconds=float(weights[i].sum()),
                changes={arm: hmm.count_changes(labels[arm][i]) for arm in PSEUDO_ARMS},
            )
        if state_hash(model) != before:
            raise ValueError("Pseudo-label inference changed the frozen F")
        meta.update(
            status="complete",
            sigma_frames=sigma,
            viterbi_lambda=lam,
            normalization=normalization,
            model_config=info["F"]["model_config"],
            runtime=dict(
                seconds=time.monotonic() - started,
                torch=torch.__version__,
                numpy=np.__version__,
                scipy=scipy.__version__,
                python=sys.version,
                threads=torch.get_num_threads(),
                device="cpu",
            ),
            label_sources="F logits on hidden features only; full.tar.xz never opened for hidden songs",
        )
        seal()
        return meta
    except Exception as error:
        meta.update(status="failed", error=str(error))
        seal()
        raise


def validate_bank(folder, plan_path, smoke):
    folder = Path(folder)
    meta = read(folder / "metadata.json")
    if meta["status"] != "complete" or meta["identity"] != bank_identity(plan_path, smoke):
        raise ValueError("Pseudo-label bank identity/status differs")
    expected = {f"billboard/{rid}.npz" for rid in meta["identity"]["roster"]}
    if set(meta["artifact_sha256"]) != expected or set(meta["records"]) != set(
        meta["identity"]["roster"]
    ):
        raise ValueError("Pseudo-label bank roster differs")
    for name, checksum in meta["artifact_sha256"].items():
        if digest(folder / name) != checksum:
            raise ValueError("Pseudo-label artifact changed: " + name)
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual != expected | {"metadata.json"}:
        raise ValueError("Unexpected pseudo-label bank files")
    return meta


def load_bank(folder, meta, arm, normalization):
    """Normalized hidden songs and one arm's BTC pseudo IDs (None for arm a)."""
    songs, labels = {}, {}
    for rid in meta["identity"]["roster"]:
        with np.load(Path(folder) / f"billboard/{rid}.npz", allow_pickle=False) as a:
            songs[rid] = dict(
                times=a["times"],
                x=((a["x"] - normalization["mean"]) / normalization["std"]).astype(np.float32),
                weights=a["weights"],
            )
            if arm in PSEUDO_ARMS:
                labels[rid] = a[arm]
    return songs, labels


def package(plan_path, full, smoke, output):
    """Kaggle Input ZIP of both validated banks under one fresh root."""
    output = Path(output)
    if output.name != INPUT_NAME + ".zip" or output.exists():
        raise ValueError(f"Use a fresh output path named {INPUT_NAME}.zip")
    banks = dict(full=Path(full), smoke=Path(smoke))
    for mode, folder in banks.items():
        validate_bank(folder, plan_path, mode == "smoke")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
        for mode, folder in banks.items():
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    archive.write(p, f"{INPUT_NAME}/{mode}/{p.relative_to(folder).as_posix()}")
    temporary.replace(output)
    return output


def install_bank(root, destination, plan_path, expected_metadata_sha256):
    """Find the Kaggle Input (ZIP or expanded), copy it safely and validate both banks."""
    root, destination = Path(root), Path(destination)
    if destination.exists():
        for mode, pin in expected_metadata_sha256.items():
            validate_bank(destination / mode, plan_path, mode == "smoke")
            if digest(destination / mode / "metadata.json") != pin:
                raise ValueError("Installed bank metadata differs from the notebook pin")
        return destination
    zips = sorted(p for p in root.rglob(INPUT_NAME + ".zip") if p.is_file())
    folders = sorted(
        p.parent.parent
        for p in root.rglob("full/metadata.json")
        if p.parent.parent.name == INPUT_NAME
    )
    if len(zips) + len(folders) != 1:
        raise FileNotFoundError(f"Attach exactly one {INPUT_NAME}.zip; found {zips + folders}")
    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        shutil.rmtree(temporary)
    if zips:
        with zipfile.ZipFile(zips[0]) as archive:
            for name in archive.namelist():
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or path.parts[0] != INPUT_NAME:
                    raise ValueError("Unsafe pseudo-bank member: " + name)
                target = temporary.joinpath(*path.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
    else:
        shutil.copytree(folders[0], temporary)
    for mode, pin in expected_metadata_sha256.items():
        validate_bank(temporary / mode, plan_path, mode == "smoke")
        if digest(temporary / mode / "metadata.json") != pin:
            raise ValueError("Pseudo-bank metadata differs from the notebook pin: " + mode)
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/student/s2a-pseudo-labels.json"))
    parser.add_argument("--stage", choices=("generate", "package"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teachers", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full-bank", type=Path)
    parser.add_argument("--smoke-bank", type=Path)
    args = parser.parse_args()
    if args.stage == "generate":
        if args.teachers is None:
            parser.error("--teachers is required")
        generate(args.plan, args.output, args.teachers, args.smoke)
    else:
        print(package(args.plan, args.full_bank, args.smoke_bank, args.output))
