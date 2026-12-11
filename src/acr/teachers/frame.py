"""Frozen frame teacher F (B13 +Billboard BTC): restore its pinned bundle, predict, decode.

Only the F members of the pinned B13 export are read: the original export manifest, F's
run/metrics/inputs records and its selected checkpoint. No event-teacher (E) code is used.
"""

import io
import json
from pathlib import Path

import numpy as np
import torch

from acr.common.archives import MemberSource
from acr.common.hashing import sha256_bytes, sha256_file, state_sha256
from acr.common.io import read_json, write_json
from acr.decoding.hmm import viterbi_penalty
from acr.decoding.smoothing import smooth_argmax
from acr.models.btc import BTCFrame, predict_frames, verify_vendor

PREFIX = "full/billboard/btc/train/"
CLASSES = 170
DECODERS = ("argmax", "smooth", "viterbi")


def restore(plan_path, output, results, checkpoints=None):
    """Verify F against the plan's pins and write `F.pt` and `info.json` into `output`.

    plan: a config with `teachers` (root, manifest_sha256) and `teacher_evidence`.
    results/checkpoints: pinned ZIP or expanded directory (both may be the same compact ZIP).
    An existing `output` is only re-verified.
    """
    plan, output = read_json(plan_path), Path(output)
    plan_sha256 = sha256_file(plan_path)
    if output.exists():
        info = read_json(output / "info.json")
        if info["plan_sha256"] != plan_sha256:
            raise ValueError("Restored teachers belong to another protocol")
        if sha256_file(output / "F.pt") != info["F"]["checkpoint_sha256"]:
            raise ValueError("Restored teacher bytes changed")
        return info
    spec = plan["teachers"]
    pin = read_json(plan["teacher_evidence"])["teachers"]["F"]
    info = dict(plan_sha256=plan_sha256, sources={}, consumed={})
    with MemberSource(results, spec["root"]) as result, MemberSource(
        checkpoints or results, spec["root"]
    ) as weights:
        raw_manifest = result.read("export_manifest.json")
        if sha256_bytes(raw_manifest) != spec["manifest_sha256"]:
            raise ValueError("Frozen result manifest differs")
        manifest = json.loads(raw_manifest)

        def get(name):
            raw = result.read(PREFIX + name)
            if sha256_bytes(raw) != manifest[PREFIX + name]:
                raise ValueError("Consumed original result member changed: " + PREFIX + name)
            info["consumed"][PREFIX + name] = manifest[PREFIX + name]
            return json.loads(raw)

        run, metrics, inputs = [get(name + ".json") for name in ("run", "metrics", "inputs")]
        payload = weights.read(PREFIX + "best.pt")
        if (
            run["status"] != "complete"
            or run["identity"]["arm"] != "billboard"
            or metrics["selected_state_sha256"] != pin["state_sha256"]
            or metrics["selected_update"] != pin["update"]
            or sha256_bytes(payload) != pin["checkpoint_sha256"]
        ):
            raise ValueError("Selected teacher differs from frozen B13 evidence")
        info["F"] = dict(
            pin,
            parameter_count=run["parameter_count"],
            model_config=run["identity"]["frontend"]["model_config"],
            normalization=inputs["normalization"],
            seed=run["identity"]["plan"]["seed"],
        )
        for kind, source in (("results", result), ("checkpoints", weights)):
            info["sources"][kind] = dict(
                path=str(source.path),
                format="zip" if source.archive else "expanded",
                archive_sha256=source.archive_sha256,
                verification="Pinned original manifest, consumed F members and selected F checkpoint bytes",
            )
    output.mkdir(parents=True)
    (output / "F.pt").write_bytes(payload)
    write_json(output / "info.json", info)
    return info


def from_checkpoint(payload, model_config, state_sha256_pin, update):
    """Frozen eval-mode BTCFrame from checkpoint bytes, checked against its state pin."""
    verify_vendor()
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    model = BTCFrame(model_config)
    model.load_state_dict(saved["state_dict"], strict=True)
    if state_sha256(model.state_dict()) != state_sha256_pin or saved["update"] != update:
        raise ValueError("Restored model state differs")
    return model.eval().requires_grad_(False)


def load(folder, device="cpu"):
    """Frozen F from a folder written by `restore` (or the S1 two-teacher restore)."""
    info = read_json(Path(folder) / "info.json")["F"]
    path = Path(folder) / "F.pt"
    if sha256_file(path) != info["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint bytes changed")
    model = from_checkpoint(
        path.read_bytes(), info["model_config"], info["state_sha256"], info["update"]
    )
    return model.to(device)


def predict_logits(model, x):
    """170 x T BTC logits for normalized T x 24 features; every frame must be finite."""
    logits = predict_frames(model, x)
    if logits.shape != (CLASSES, len(x)) or not torch.isfinite(logits).all():
        raise ValueError("F did not return a finite logit for every frame")
    return logits


def decode(logits, method, value=None):
    """BTC ids (int64, length T) from T x K float64 logits.

    argmax: frame argmax. smooth: Gaussian-smoothed posterior argmax, sigma `value` frames.
    viterbi: change-penalty Viterbi on log-softmax posteriors, penalty `value`.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if method == "argmax":
        return logits.argmax(1).astype(np.int64)
    if method == "smooth":
        return smooth_argmax(logits, value)
    if method == "viterbi":
        log_probs = torch.log_softmax(torch.from_numpy(logits), dim=1).numpy()
        return viterbi_penalty(log_probs, [value])[0]
    raise ValueError("Unknown decoder: " + str(method))
