"""Check pinned TE-DS source, real-audio CQT, full model and train-only sequence fit."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import time
from types import MethodType, SimpleNamespace
import zipfile

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from acr.data.event_tokens import SOS, EOS, encode_events, decode_events, vocabulary
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.labels import map_symbol
from acr.models.ted import load_author, greedy_tokens


def fitting_pair(pair, vocabulary_size):
    """Require both X transition directions in 289 mode; preserve the original 288 gate."""
    if vocabulary_size == 289:
        return -100 in pair and any(label > 0 for label in pair)
    return min(pair) > 0 and (pair[0] - 1) % 14 != (pair[1] - 1) % 14


def select_clips(raw, settings, *, vocabulary_size=288):
    vocabulary(vocabulary_size)
    if vocabulary_size == 289 and settings["clips"] != 2:
        raise ValueError("Unknown fitting requires exactly two transition directions")
    inventory = json.loads(Path("reports/p2/guitarset-inventory/summary.json").read_text())
    for name, expected in inventory["source_sha256"].items():
        if digest(raw / name) != expected:
            raise ValueError("GuitarSet archive differs from the admitted source")

    with Path("splits/guitarset-player-v1.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    training = sorted(
        row["id"] for row in rows if int(row["fold"]) == 0 and row["partition"] == "train"
    )
    clips, metadata, observed = [], [], set()
    seconds = settings["clip_seconds"]

    with (
        zipfile.ZipFile(raw / "annotation.zip") as labels,
        zipfile.ZipFile(raw / "audio_mono-mic.zip") as audio,
    ):
        jams = {
            Path(name).stem: name
            for name in labels.namelist()
            if name.endswith(".jams") and not name.startswith("__MACOSX")
        }
        wavs = {
            Path(name).stem.removesuffix("_mic"): name
            for name in audio.namelist()
            if name.endswith(".wav") and not name.startswith("__MACOSX")
        }

        for recording in training:
            document = json.loads(labels.read(jams[recording]))
            layers = [
                layer
                for layer in document["annotations"]
                if layer["namespace"] == "chord"
                and "Chord sheet-informed" in layer["annotation_metadata"]["annotation_rules"]
            ]
            if len(layers) != 1:
                raise ValueError("Ambiguous performed annotation")

            events = layers[0]["data"]
            for first, second in zip(events, events[1:]):
                pair = tuple(map_symbol(event["value"])["complete"] for event in (first, second))
                key = tuple(label == -100 for label in pair) if vocabulary_size == 289 else pair
                boundary = second["time"]
                start = math.floor((boundary - seconds / 2) * 10) / 10
                if (
                    not fitting_pair(pair, vocabulary_size)
                    or key in observed
                    or abs(first["time"] + first["duration"] - boundary) > 1e-6
                    or start < first["time"] + 0.1
                    or start + seconds > boundary + second["duration"] - 0.1
                ):
                    continue

                samples, rate = sf.read(io.BytesIO(audio.read(wavs[recording])), dtype="float32")
                if rate != 44100 or samples.ndim != 1:
                    raise ValueError("Expected the admitted 44.1-kHz mono audio")
                begin, end = round(start * rate), round((start + seconds) * rate)
                clip = samples[begin:end]
                if len(clip) != round(seconds * rate):
                    raise ValueError("Clip exceeds audio duration")

                clips.append(clip)
                metadata.append(
                    dict(
                        recording=recording,
                        partition="train",
                        start_seconds=start,
                        duration_seconds=seconds,
                        events=[(0.0, pair[0]), (boundary - start, pair[1])],
                        symbols=[first["value"], second["value"]],
                        pcm_sha256=hashlib.sha256(clip.tobytes()).hexdigest(),
                    )
                )
                observed.add(key)
                if len(clips) == settings["clips"]:
                    return torch.from_numpy(np.stack(clips)), metadata, inventory["source_sha256"]

    raise ValueError("Insufficient distinct supported train-only clips")


def native_mask_probe(author):
    """Exercise the actual native decode method with controlled logits, without fitting."""
    probe = SimpleNamespace(
        n_labels=288, position_emb_dec=SimpleNamespace(pos_table=torch.zeros(1, 8, 1))
    )
    probe._make_masks = MethodType(author.ChordTransformer._make_masks, probe)
    probe._choose_mask = MethodType(author.ChordTransformer._choose_mask, probe)
    probe.enc_embedding = lambda **kwargs: kwargs["spec_seq"]
    probe._encoding = lambda features: features
    probe.dec_embedding = lambda **kwargs: kwargs["dec_seq"]

    def logits_for_probe(memory, prefix):
        logits = torch.zeros(len(prefix), prefix.shape[1], 288)
        logits[:, -1, 257 if prefix.shape[1] == 1 else EOS] = 100
        return prefix, logits

    probe._decoding = logits_for_probe
    tokens = author.ChordTransformer.decoding(probe, spec_seq=torch.zeros(2, 2, 144))
    valid = True
    try:
        decode_events(tokens[0].tolist(), 2.0)
    except ValueError:
        valid = False

    return dict(
        controlled_batch2_tokens=tokens.tolist(),
        controlled_batch2_valid=valid,
        native_SOS_allows_EOS=not bool(probe._choose_mask(SOS)[EOS]),
        native_N_root_allows_major_quality=not bool(probe._choose_mask(269)[270]),
        scope="Actual native decoding/mask functions, scripted logits rather than a learned-model accuracy result.",
    )


@torch.no_grad()
def fitted_sequences(model, features, expected, duration, *, vocabulary_size=288):
    results = []
    for index, sequence in enumerate(expected):
        generated = greedy_tokens(
            model,
            features[index : index + 1],
            duration,
            max_tokens=32,
            vocabulary_size=vocabulary_size,
        )
        intervals = decode_events(generated["tokens"], duration, vocabulary_size=vocabulary_size)
        results.append(
            dict(
                **generated,
                expected=sequence,
                exact_match=generated["tokens"] == sequence,
                intervals=intervals,
            )
        )
    return results


def run(config, raw, output):
    if output.exists():
        raise FileExistsError("Use a fresh TE-DS diagnostic output directory")
    cfg = json.loads(config.read_text())
    size = cfg.get("vocabulary_size", 288)
    labels, _, _, pad = vocabulary(size)
    if cfg["model"]["n_labels"] != size:
        raise ValueError("Config model/token vocabulary mismatch")
    started = time.perf_counter()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)

    author = load_author(Path(cfg["upstream"]), vocabulary_size=size)
    waveform, clips, source_hashes = select_clips(raw, cfg["diagnostic"], vocabulary_size=size)
    audio = cfg["audio"]
    extractor = author.CqtLayer(
        sr=audio["sample_rate"],
        hop_length=audio["hop_length"],
        n_bins=audio["n_bins"],
        bins_per_octave=audio["bins_per_octave"],
        apply_log=audio["apply_log"],
    )
    with torch.no_grad():
        features = extractor(waveform).transpose(1, 2).contiguous()
    expected_frames = waveform.shape[1] // audio["hop_length"] + 1
    if features.shape != (len(clips), expected_frames, 144) or not torch.isfinite(features).all():
        raise ValueError("Author CQT/time contract failed")

    model = author.ChordTransformer(**cfg["model"])
    sequences = [
        encode_events(clip["events"], clip["duration_seconds"], vocabulary_size=size)
        for clip in clips
    ]
    tokens = torch.tensor(sequences, dtype=torch.long)

    # Full 25.6-second input geometry is separate from the short real-audio fit.
    geometry = model(spec_seq=torch.randn(1, 257, 144), dec_seq=tokens[:1, :-1])["logits"]
    geometry_loss = F.cross_entropy(geometry.transpose(1, 2), tokens[:1, 1:], ignore_index=pad)
    geometry_loss.backward()
    gradient = model.enc_emb.weight.grad
    if (
        not torch.isfinite(geometry).all()
        or gradient is None
        or not torch.isfinite(gradient).all()
        or not gradient.abs().sum()
    ):
        raise ValueError("Full-size model forward/backward failed")

    output.mkdir(parents=True)
    probe = native_mask_probe(author) if size == 288 else None
    if probe is not None and probe["controlled_batch2_valid"]:
        raise ValueError("Native-mask source observation changed; review the pinned contract")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["diagnostic"]["learning_rate"], betas=(0.9, 0.98), eps=1e-9
    )
    history = []
    passed = False
    for update in range(1, cfg["diagnostic"]["max_updates"] + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(spec_seq=features, dec_seq=tokens[:, :-1])["logits"]
        loss = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], ignore_index=pad)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite TE-DS training loss")
        loss.backward()
        if any(
            not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
            if parameter.grad is not None
        ):
            raise ValueError("Nonfinite TE-DS gradient")
        optimizer.step()

        if update == 1 or update % cfg["diagnostic"]["check_every"] == 0:
            generated = fitted_sequences(
                model, features, sequences, cfg["diagnostic"]["clip_seconds"], vocabulary_size=size
            )
            passed = all(item["exact_match"] and not item["forced_stop"] for item in generated)
            row = dict(
                update=update,
                teacher_forced_loss=float(loss.detach()),
                free_running_exact_matches=sum(item["exact_match"] for item in generated),
                clips=len(clips),
                passed=passed,
            )
            history.append(row)
            print(json.dumps(row), flush=True)
            if passed:
                break

    checkpoint = output / "diagnostic.pt"
    torch.save(dict(state_dict=model.state_dict(), config=cfg, update=update), checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    generated = fitted_sequences(
        model, features, sequences, cfg["diagnostic"]["clip_seconds"], vocabulary_size=size
    )
    if passed and not all(item["exact_match"] and not item["forced_stop"] for item in generated):
        raise ValueError("Checkpoint reload changed free-running fitting result")

    report = dict(
        stage="B0",
        upstream_commit=author.manifest["commit"],
        config=cfg,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        elapsed_seconds=time.perf_counter() - started,
        torch=torch.__version__,
        numpy=np.__version__,
        vocabulary_size=len(labels),
        paper_vocabulary_size=289,
        features_shape=list(features.shape),
        feature_times_seconds=[
            index * audio["hop_length"] / audio["sample_rate"] for index in range(expected_frames)
        ],
        full_geometry_logits_shape=list(geometry.shape),
        full_geometry_forward_backward_passed=True,
        source_sha256=source_hashes,
        manifest_sha256=digest(Path("splits/guitarset-player-v1.csv")),
        clips=clips,
        native_decoder_probe=probe,
        fit_passed=passed,
        history=history,
        generated=generated,
        checkpoint_sha256=digest(checkpoint),
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        git_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        source_code_sha256={
            path.as_posix(): digest(path)
            for path in (
                Path(__file__).relative_to(Path.cwd()),
                Path("src/acr/models/ted.py"),
                Path("src/acr/data/event_tokens.py"),
            )
        },
        protocol="Pinned native encoder/decoder with explicitly declared 288/289 vocabulary; real train-only 2-second CQT clips, log amplitude, no pretrained weights. Project strict greedy grammar; batch-one decode; SOS alone, no gold prefix. Short fitting and synthetic full-size forward/backward only, not B1 validation or paper reproduction.",
    )
    (output / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(dict(output=str(output), fit_passed=passed, parameters=report["parameters"])),
        flush=True,
    )
    if not passed:
        raise RuntimeError("Sequence fitting gate failed; inspect the preserved diagnostic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baselines/ted-b0.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/guitarset"))
    parser.add_argument("--output", type=Path, default=Path("runs/b0-ted-compatibility"))
    args = parser.parse_args()
    run(args.config, args.raw, args.output)
