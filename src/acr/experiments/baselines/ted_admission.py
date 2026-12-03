"""Audit every development crop, then check unknown-289 on real training audio."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from acr.data.event_tokens import decode_events, encode_events, vocabulary
from acr.data.guitarset.event_crops import (
    CROP_SAMPLES,
    SAMPLE_RATE,
    archive_members,
    audit,
    canonical_intervals,
    crop_events,
)
from acr.models.ted import greedy_tokens, load_author


def interface_probe(raw, upstream, summary, rows):
    """Training-only native CQT, full-model backward and untrained greedy syntax check."""
    author = load_author(upstream, vocabulary_size=289)
    cfg = json.loads(Path("configs/baselines/ted-b0.json").read_text(encoding="utf-8"))
    train = [row for row in rows if row["partition"] == "train" and row["accepted_289"]]
    full = next(row for row in train if not row["accepted_288"] and row["duration"] == 25.6)
    tail = min(train, key=lambda row: row["duration"])
    selected = [full, tail]
    features, targets, clips = [], [], []
    extractor = author.CqtLayer(
        sr=SAMPLE_RATE, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
    )
    torch.set_num_threads(4)
    with (
        zipfile.ZipFile(raw / "annotation.zip") as annotations,
        zipfile.ZipFile(raw / "audio_mono-mic.zip") as audio,
    ):
        labels = archive_members(annotations, ".jams")
        waves = archive_members(audio, ".wav", "_mic")
        for row in selected:
            recording = row["recording"]
            document = json.loads(annotations.read(labels[recording]))
            events = next(
                layer["data"]
                for layer in document["annotations"]
                if layer["namespace"] == "chord"
                and "Chord sheet-informed" in layer["annotation_metadata"]["annotation_rules"]
            )
            duration = summary["recordings"][recording]["duration"]
            intervals, _ = canonical_intervals(events, duration)
            target = encode_events(
                crop_events(intervals, row["start"], row["start"] + row["duration"]),
                row["duration"],
                vocabulary_size=289,
            )
            samples, rate = sf.read(io.BytesIO(audio.read(waves[recording])), dtype="float32")
            if rate != SAMPLE_RATE or samples.ndim != 1 or not np.isfinite(samples).all():
                raise ValueError("Invalid probe audio")
            start = round(row["start"] * rate)
            length = round(row["duration"] * rate)
            clip = samples[start : start + length]
            if len(clip) != length:
                raise ValueError("Probe crop exceeds audio")
            padded = np.pad(clip, (0, CROP_SAMPLES - length))
            with torch.no_grad():
                feature = extractor(torch.from_numpy(padded).unsqueeze(0)).transpose(1, 2)
            if feature.shape != (1, 257, 144) or not torch.isfinite(feature).all():
                raise ValueError("Native CQT produced invalid full/tail features")
            features.append(feature)
            targets.append(target)
            clips.append(
                dict(
                    recording=recording,
                    start=row["start"],
                    duration=row["duration"],
                    right_padding_samples=CROP_SAMPLES - length,
                    target_tokens=target,
                    feature_shape=list(feature.shape),
                    padded_pcm_sha256=hashlib.sha256(padded.tobytes()).hexdigest(),
                    feature_sha256=hashlib.sha256(feature.numpy().tobytes()).hexdigest(),
                )
            )

    torch.manual_seed(20261119)
    settings = dict(cfg["model"], n_labels=289)
    model = author.ChordTransformer(**settings)
    _, _, _, pad = vocabulary(289)
    if model.dec_emb.padding_idx != pad:
        raise ValueError("Extended native model has the wrong padding embedding")
    tokens = torch.full((2, max(map(len, targets))), pad, dtype=torch.long)
    for index, target in enumerate(targets):
        tokens[index, : len(target)] = torch.tensor(target)
    x = torch.cat(features)
    logits = model(spec_seq=x, dec_seq=tokens[:, :-1])["logits"]
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), ignore_index=pad)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite extended-interface loss")
    loss.backward()
    if any(
        parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    ):
        raise ValueError("Nonfinite extended-interface gradient")
    unknown_gradient = float(model.dec_emb.weight.grad[285].abs().sum())
    if unknown_gradient <= 0 or model.dec_emb.weight.grad[pad].abs().sum() != 0:
        raise ValueError("Unknown or padding embedding gradient contract failed")
    generated = greedy_tokens(
        model, features[1], tail["duration"], max_tokens=8, vocabulary_size=289
    )
    # The codec validates a complete timeline even when the untrained decoder hits its budget.
    decoded = decode_events(generated["tokens"], tail["duration"], vocabulary_size=289)
    return dict(
        upstream_commit=author.manifest["commit"],
        vocabulary_size=289,
        special_ids=dict(SOS=286, EOS=287, PAD=288, X_quality=285, shared_N_X_root=269),
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        native_padding_index=model.dec_emb.padding_idx,
        features_shape=list(x.shape),
        logits_shape=list(logits.shape),
        finite_forward_backward=True,
        cross_entropy=float(loss.detach()),
        unknown_embedding_gradient_l1=unknown_gradient,
        padding_embedding_gradient_l1=float(model.dec_emb.weight.grad[pad].abs().sum()),
        clips=clips,
        untrained_greedy=dict(**generated, decoded=decoded),
        torch=torch.__version__,
        numpy=np.__version__,
        scope="Real train-only full and shortest accepted tail crops, native log CQT and full 21M-parameter unknown-289 model. Finite backward and grammar checks only; no optimizer step, fitting, validation accuracy or GPU measurement.",
    )


def run(raw, upstream, output):
    if output.exists():
        raise FileExistsError("Use a fresh event-admission output directory")
    output.mkdir(parents=True)
    started = time.perf_counter()
    summary, rows = audit(raw)
    for name, value in (("summary", summary), ("crops", rows)):
        (output / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary["counts"], indent=2), flush=True)
    probe = interface_probe(raw, upstream, summary, rows)
    (output / "interface.json").write_text(
        json.dumps(probe, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    evidence = dict(
        status="complete",
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        git_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        elapsed_seconds=time.perf_counter() - started,
        source_sha256_lf={
            path.resolve()
            .relative_to(Path.cwd())
            .as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n"))
            .hexdigest()
            for path in (
                Path(__file__),
                Path("src/acr/data/guitarset/event_crops.py"),
                Path("src/acr/data/event_tokens.py"),
                Path("src/acr/models/ted.py"),
            )
        },
        artifact_sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in output.glob("*.json")
        },
    )
    (output / "verification.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(dict(output=str(output), interface_passed=True)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/guitarset"))
    parser.add_argument("--upstream", type=Path, default=Path("runs/external/ACR_seq2seq"))
    parser.add_argument("--output", type=Path, default=Path("runs/b0-ted-admission"))
    args = parser.parse_args()
    run(args.raw, args.upstream, args.output)
