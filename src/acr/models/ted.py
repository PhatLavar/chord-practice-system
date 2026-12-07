"""Load reviewed local TE-DS author source; no upstream implementation is vendored."""

import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

import torch

from acr.data.event_tokens import LABELS, ROOTS, TOKEN_QUALITIES, allowed_next
from acr.data.event_tokens import vocabulary as token_vocabulary


def verify_source(checkout):
    checkout = Path(checkout)
    manifest = json.loads(Path("reports/baselines/ted-source.json").read_text(encoding="utf-8"))
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["commit"]:
        raise ValueError("TE-DS checkout is not the pinned author revision")

    for name, expected in manifest["file_sha256_lf"].items():
        raw = (checkout / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("TE-DS source changed: " + name)

    return manifest


def load_author(checkout, *, vocabulary_size=288):
    """Keep model computations intact; isolate model imports from legacy data/Lightning."""
    checkout = Path(checkout)
    manifest = verify_source(checkout)
    dataset = ast.parse((checkout / "full_train/dataset.py").read_text(encoding="utf-8"))
    names = {"TIME_CLASS", "NOTE_CLASS", "QUALITY_CLASS", "LABEL_CLASS", "LABEL_DICT", "NOTE_DICT"}
    constants = ast.Module(
        body=[
            node
            for node in dataset.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
        ],
        type_ignores=[],
    )
    vocabulary = {}
    exec(compile(constants, str(checkout / "full_train/dataset.py"), "exec"), vocabulary)
    if (
        vocabulary["LABEL_CLASS"] != LABELS
        or vocabulary["NOTE_CLASS"] != ROOTS
        or vocabulary["QUALITY_CLASS"] != TOKEN_QUALITIES
    ):
        raise ValueError("Project token ordering differs from the pinned template")

    labels, _, _, _ = token_vocabulary(vocabulary_size)
    if vocabulary_size == 289:
        # The explicit adaptation changes bindings, never the pinned external files.
        vocabulary_constants = dict(
            LABEL_CLASS=labels,
            LABEL_DICT={label: index for index, label in enumerate(labels)},
            QUALITY_CLASS=TOKEN_QUALITIES + ["<quality>X"],
        )
        vocabulary.update(vocabulary_constants)

    layers = ModuleType("acr_external_ted_layers")
    layer_path = checkout / "base/transformer_layers.py"
    exec(compile(layer_path.read_text(encoding="utf-8"), str(layer_path), "exec"), layers.__dict__)

    model_path = checkout / "full_train/model.py"
    tree = ast.parse(model_path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module in {"base.transformer_layers", "full_train.dataset"}
        )
    ]
    model = ModuleType("acr_external_ted_model")
    model.__dict__.update({name: value for name, value in vocabulary.items() if name in names})
    for name in ("PositionalEmbedding", "TransformerLayer", "Decoder_layer"):
        model.__dict__[name] = getattr(layers, name)
    exec(compile(tree, str(model_path), "exec"), model.__dict__)

    signal_path = checkout / "base/signal_processor.py"
    signal_tree = ast.parse(signal_path.read_text(encoding="utf-8"))
    signal_tree.body = [
        node
        for node in signal_tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "base.utils")
        and not (isinstance(node, ast.ClassDef) and node.name == "SignalProcessor")
    ]
    signal = ModuleType("acr_external_ted_signal")
    exec(compile(signal_tree, str(signal_path), "exec"), signal.__dict__)

    return SimpleNamespace(
        ChordTransformer=model.ChordTransformer, CqtLayer=signal.CqtLayer, manifest=manifest
    )


@torch.no_grad()
def greedy_tokens(
    model, features, duration, max_tokens=512, *, vocabulary_size=288, eos_penalty=0.0
):
    """Decode without reference tokens, using project grammar instead of native masks."""
    if not math.isfinite(eos_penalty) or eos_penalty < 0:
        raise ValueError("EOS penalty must be finite and nonnegative")
    width = model.enc_emb.in_features if hasattr(model, "enc_emb") else 144
    if (
        features.ndim != 3
        or features.shape[0] != 1
        or width not in (24, 144)
        or features.shape[2] != width
        or not 1 <= features.shape[1] <= 257
        or not features.is_floating_point()
        or not torch.isfinite(features).all()
    ):
        raise ValueError(f"Expected one finite BxTx{width} clip with 1..257 frames")
    if not 5 <= max_tokens <= model.position_emb_dec.pos_table.shape[1]:
        raise ValueError("Invalid decoder token budget")

    _, sos, eos, _ = token_vocabulary(vocabulary_size)
    if hasattr(model, "n_labels") and model.n_labels != vocabulary_size:
        raise ValueError("Model and decoder vocabulary sizes differ")

    previous_mode = model.training
    model.eval()
    prefix = [sos]
    forced = False
    try:
        memory = model._encoding(model.enc_embedding(spec_seq=features))
        while prefix[-1] != eos:
            allowed = allowed_next(prefix, duration, vocabulary_size=vocabulary_size)
            if len(prefix) >= max_tokens - 3 and eos in allowed:
                prefix.append(eos)
                forced = True
                break

            tokens = torch.tensor([prefix], dtype=torch.long, device=features.device)
            _, logits = model._decoding(memory, model.dec_embedding(dec_seq=tokens))
            if not torch.isfinite(logits[:, -1]).all():
                raise ValueError("Nonfinite decoder logits")
            scores = logits[0, -1, allowed].clone()
            if eos_penalty and eos in allowed and len(allowed) > 1:
                scores[allowed.index(eos)] -= eos_penalty
            chosen = int(scores.argmax())
            prefix.append(allowed[chosen])
    finally:
        model.train(previous_mode)

    return dict(tokens=prefix, forced_stop=forced)
