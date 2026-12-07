"""Frozen B16 EOS-logit sensitivity screen; rebuild validation features, never train."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
import zipfile

import numpy as np
import torch

from acr.data import chroma, teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import allowed_next, decode_events
from acr.data.multicorpus import read
from acr.evaluation.ted import evaluate
from acr.models.ted import load_author
from acr.training.ted import batch, state_hash
from verify_frontends import checksum, safe_members


@torch.no_grad()
def stop_probe(model, arrays, rows, device):
    totals = {
        str(a): dict(continuations=0, premature_eos=0, terminals=0, correct_eos=0)
        for a in (0.0, 0.5, 1.0)
    }
    for row in rows:
        if row["tokens"] is None:
            continue
        x, tokens = batch(arrays, [row], device)
        memory = model._encoding(model.enc_embedding(spec_seq=x))
        _, logits = model._decoding(memory, model.dec_embedding(dec_seq=tokens[:, :-1]))
        assert torch.isfinite(logits).all()
        for position in range(3, len(row["tokens"]) - 1, 3):
            allowed = allowed_next(
                row["tokens"][: position + 1], row["duration"], vocabulary_size=289
            )
            terminal = row["tokens"][position + 1] == 287
            for alpha, value in totals.items():
                scores = logits[0, position, allowed].clone()
                if len(allowed) > 1:
                    scores[allowed.index(287)] -= float(alpha)
                eos = allowed[int(scores.argmax())] == 287
                value["terminals" if terminal else "continuations"] += 1
                value["correct_eos" if terminal else "premature_eos"] += int(eos)
    return totals


def run(results, checkpoints, output, device):
    if output.exists() or output.with_suffix(".zip").exists():
        raise FileExistsError("Preserve previous screen")
    audit = read("reports/baselines/e-augmentation/b16-result.json")
    assert checksum(results) == audit["results_sha256"]
    assert checksum(checkpoints) == audit["checkpoints_sha256"]
    torch.set_num_threads(4)
    output.mkdir(parents=True)
    report = dict(
        protocol="b17-frozen-eos-logit-v1",
        training=False,
        alphas=[0, 0.5, 1],
        input_results_sha256=checksum(results),
        input_checkpoints_sha256=checksum(checkpoints),
        source_sha256_lf={
            p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in [
                Path(__file__),
                Path("src/acr/models/ted.py"),
                Path("src/acr/evaluation/ted.py"),
            ]
        },
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device=device),
        features={},
        models={},
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        plan = get("inputs/configs/baselines/ted-augmentation.json")
        tools = read(Path(plan["tools_root"]) / "tools.json")
        author = load_author(Path(plan["upstream"]), vocabulary_size=289)
        extractor = author.CqtLayer(
            sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
        )
        arrays, rows, refs = {}, {}, {}
        for c in data.CORPORA:
            prefix = "inputs/" + data.cache_path(plan, c, False).as_posix() + "/"
            metadata = get(prefix + "metadata.json")
            for name, sha in metadata["identity"]["raw_sources"].items():
                assert checksum(Path(name)) == sha
            local = {
                k: v
                for k, v in tools.items()
                if k not in ("host", "plugin", "transform", "transform_sha256")
            }
            assert local == {
                k: v for k, v in metadata["identity"]["tools"].items() if k != "transform_sha256"
            }
            transform = chroma.local_path(tools["transform"]).read_bytes()
            assert hashlib.sha256(transform).hexdigest() == tools["transform_sha256"]
            assert (
                hashlib.sha256(transform.replace(b"\r\n", b"\n")).hexdigest()
                == metadata["identity"]["tools"]["transform_sha256"]
            )
            references = get(prefix + "references.json")
            index = get(prefix + "index.json")
            rows[c] = paired_rows(index, references)["strict"]["validation"]
            refs[c] = {
                rid: r
                for rid, r in references.items()
                if metadata["identity"]["roles"][rid] == "validation"
            }
            original = {(r["recording"], r["crop"]): r for r in index if r["view"] == "control"}
            for rid, reference, source, _ in chroma.records(
                c, {rid: "validation" for rid in refs[c]}
            ):
                assert reference == refs[c][rid]
                for row in (r for r in rows[c] if r["recording"] == rid):
                    clip = data.waveform(*source, row["start"], row["duration"], 0)
                    _, feature = data.extract_pair(clip, row["duration"], extractor, tools)
                    key = (c, rid, row["crop"])
                    row["feature"] = key
                    arrays[key] = feature
                    report["features"][str(key)] = dict(
                        sha256=hashlib.sha256(feature.tobytes()).hexdigest(),
                        waveform_match=hashlib.sha256(clip.tobytes()).hexdigest()
                        == original[rid, row["crop"]]["waveform_sha256"],
                    )
                print("Prepared", c, rid, flush=True)
        assert {c: len(v) for c, v in rows.items()} == dict(guitarset=100, swd=66)
        for policy in ("strict", "backoff"):
            stem = f"full/{policy}/train/"
            payload = weights.read(root + stem + "best.pt")
            assert (
                hashlib.sha256(payload).hexdigest()
                == audit["summaries"]["full"]["diagnostics"][policy]["checkpoint_sha256"]
            )
            cfg = get(stem + "run.json")["identity"]["frontend"]["model_config"]
            model = author.ChordTransformer(**cfg).to(device)
            model.load_state_dict(
                torch.load(io.BytesIO(payload), map_location=device, weights_only=True)[
                    "state_dict"
                ],
                strict=True,
            )
            model.eval()
            before = state_hash(model)
            assert (
                before == audit["summaries"]["full"]["conditions"][policy]["selected_state_sha256"]
            )
            measured = {}
            for alpha in (0.0, 0.5, 1.0):
                measured[str(alpha)] = {}
                for c in rows:
                    destination = output / policy / str(alpha) / c
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    started = time.perf_counter()
                    metrics = evaluate(
                        model, arrays, rows[c], refs[c], device, destination, eos_penalty=alpha
                    )
                    if device == "cuda":
                        torch.cuda.synchronize()
                    metrics["inference_seconds"] = time.perf_counter() - started
                    metrics["peak_cuda_bytes"] = (
                        torch.cuda.max_memory_allocated() if device == "cuda" else None
                    )
                    predictions = read(destination / "crops.json")
                    metrics["forced_stop_crops"] = sum(r["forced_stop"] for r in predictions)
                    metrics["generated_events"] = sum(
                        (len(r["tokens"]) - 2) // 3 for r in predictions
                    )
                    metrics["predicted_X_seconds"] = sum(
                        b - a
                        for row in predictions
                        for a, b, label in decode_events(
                            row["tokens"], row["duration"], vocabulary_size=289
                        )
                        if label < 0
                    )
                    write(destination / "metrics.json", metrics)
                    measured[str(alpha)][c] = metrics
                    if alpha == 0:
                        original = {
                            (r["recording"], r["crop"]): r
                            for r in get(stem + f"selected/{c}/crops.json")
                        }
                        differences = sum(
                            any(
                                r[k] != original[r["recording"], r["crop"]][k]
                                for k in ("tokens", "forced_stop")
                            )
                            for r in predictions
                        )
                        if differences:
                            write(
                                output / "control-replay-failure.json",
                                dict(policy=policy, corpus=c, changed=differences),
                            )
                            raise RuntimeError(
                                "Alpha-zero replay differs; preserve outputs and investigate before interpreting penalties"
                            )
                    print("Scored", policy, alpha, c, flush=True)
            conditional = {c: stop_probe(model, arrays, rows[c], device) for c in rows}
            assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
            report["models"][policy] = dict(
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                state_unchanged=True,
                recognition=measured,
                common_strict_stop_probe=conditional,
            )
    write(output / "summary.json", report)
    files = [p for p in output.rglob("*") if p.is_file()]
    write(output / "manifest.json", {p.relative_to(output).as_posix(): checksum(p) for p in files})
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in files + [output / "manifest.json"]:
            z.write(p, p.relative_to(output.parent))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Export CRC failed")
    print(archive, flush=True)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = parser.parse_args()
    run(a.results, a.checkpoints, a.output, a.device)
