"""Frozen matched train/development component probes from the sealed event manifest."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from acr.data import chroma, teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import allowed_next, TOKEN_QUALITIES
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import target_summary
from acr.models.ted import load_author
from acr.training.ted import state_hash
from acr.vocabulary import COMPONENTS
from verify_frontends import checksum, safe_members


@torch.no_grad()
def probe_event(model, feature, tokens, item, duration, device):
    """Pass only the actual prediction prefix, including the gold root for quality."""
    assert hashlib.sha256(json.dumps(tokens).encode()).hexdigest() == item["strict_tokens_sha256"]
    x = torch.from_numpy(feature).unsqueeze(0).to(device)
    memory = model._encoding(model.enc_embedding(spec_seq=x))
    result = {}
    for name in ("root", "quality"):
        position = item[name + "_logit_position"]
        assert position == (1 if name == "root" else 2) + 3 * item["event"]
        prefix, wanted = tokens[: position + 1], tokens[position + 1]
        seq = torch.tensor([prefix], dtype=torch.long, device=device)
        _, values = model._decoding(memory, model.dec_embedding(dec_seq=seq))
        logits = values[0, -1]
        assert torch.isfinite(logits).all()
        allowed = allowed_next(prefix, duration, vocabulary_size=289)
        assert wanted in allowed
        predicted = allowed[int(logits[allowed].argmax())]
        result[name] = dict(
            target=wanted,
            prediction=predicted,
            correct=predicted == wanted,
            target_ce=float(
                F.cross_entropy(logits.unsqueeze(0), torch.tensor([wanted], device=device))
            ),
            prefix_length=len(prefix),
        )
    assert result["root"]["target"] == 257 + item["root"]
    assert TOKEN_QUALITIES[result["quality"]["target"] - 270] == item["quality"]
    true_quality = item["quality"]
    predicted_quality = TOKEN_QUALITIES[result["quality"]["prediction"] - 270]
    rt, re = COMPONENTS[true_quality]
    pt, pe = COMPONENTS[predicted_quality]
    result.update(
        triad_correct=rt == pt,
        extension_correct=re == pe,
        joint_conditional_correct=result["root"]["correct"] and result["quality"]["correct"],
        previous_X=item["event"] > 0 and tokens[3 * item["event"]] == 285,
        any_X_history=285 in tokens[1 : 2 + 3 * item["event"]],
    )
    return result


def aggregate(events):
    if not events:
        return dict(events=0)
    n = len(events)
    result = dict(
        events=n,
        recordings=len({r["recording"] for r in events}),
        crops=len({(r["recording"], r["crop"]) for r in events}),
    )
    for name in ("root", "quality"):
        result[name + "_accuracy"] = sum(r["measured"][name]["correct"] for r in events) / n
        result[name + "_ce"] = sum(r["measured"][name]["target_ce"] for r in events) / n
        result[name + "_confusion"] = dict(
            Counter(
                f"{r['measured'][name]['target']}->{r['measured'][name]['prediction']}"
                for r in events
            )
        )
    for name in ("triad_correct", "extension_correct", "joint_conditional_correct"):
        result[name] = sum(r["measured"][name] for r in events) / n
    result["special_root_errors"] = sum(r["measured"]["root"]["prediction"] == 269 for r in events)
    result["with_previous_X"] = sum(r["measured"]["previous_X"] for r in events)
    result["with_any_X_history"] = sum(r["measured"]["any_X_history"] for r in events)
    result["mean_root_prefix_length"] = (
        sum(r["measured"]["root"]["prefix_length"] for r in events) / n
    )
    result["first_root_replay_checked"] = sum(
        "first_root_replay_matches" in r["measured"] for r in events
    )
    result["first_root_replay_mismatches"] = sum(
        r["measured"].get("first_root_replay_matches") is False for r in events
    )
    return result


def run(results, checkpoints, output, device):
    if output.exists() or output.with_suffix(".zip").exists():
        raise FileExistsError("Preserve completed/partial probe")
    selection_path = Path("reports/baselines/e-augmentation/component-probe-plan.json")
    selection = read(selection_path)
    audit = read("reports/baselines/e-augmentation/b16-result.json")
    assert checksum(results) == audit["results_sha256"] == selection["archive_sha256"]
    assert checksum(checkpoints) == audit["checkpoints_sha256"]
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    report = dict(
        protocol="b18-frozen-matched-component-v1",
        training=False,
        reselection=False,
        input_results_sha256=checksum(results),
        input_checkpoints_sha256=checksum(checkpoints),
        selection_sha256=checksum(selection_path),
        features={},
        models={},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device=device),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )
    arrays, targets, chosen = {}, {}, {}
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
        for corpus, corpus_plan in selection["corpora"].items():
            prefix = "inputs/" + data.cache_path(plan, corpus, False).as_posix() + "/"
            metadata = get(prefix + "metadata.json")
            for path, sha in metadata["identity"]["raw_sources"].items():
                assert checksum(Path(path)) == sha
            ignored = ("host", "plugin", "transform", "transform_sha256")
            assert {k: v for k, v in tools.items() if k not in ignored} == {
                k: v for k, v in metadata["identity"]["tools"].items() if k != "transform_sha256"
            }
            transform = chroma.local_path(tools["transform"]).read_bytes()
            assert hashlib.sha256(transform).hexdigest() == tools["transform_sha256"]
            assert (
                hashlib.sha256(transform.replace(b"\r\n", b"\n")).hexdigest()
                == metadata["identity"]["tools"]["transform_sha256"]
            )
            refs = get(prefix + "references.json")
            rows = paired_rows(get(prefix + "index.json"), refs)["strict"]
            report.setdefault("target_support", {})[corpus] = {
                part: target_summary(pool) for part, pool in rows.items()
            }
            chosen[corpus] = {}
            needed = {}
            for part in ("train", "validation"):
                entries = [
                    dict(r, cell=cell)
                    for cell, partitions in corpus_plan["matched_cells"].items()
                    for r in partitions[part]
                ]
                assert len(entries) == corpus_plan["selected_events_per_partition"][part]
                chosen[corpus][part] = entries
                indexed = {(r["recording"], r["crop"]): r for r in rows[part]}
                for item in entries:
                    row = indexed[item["recording"], item["crop"]]
                    assert metadata["identity"]["roles"][item["recording"]] == part
                    assert row["tokens"] is not None
                    assert (
                        hashlib.sha256(json.dumps(row["tokens"]).encode()).hexdigest()
                        == item["strict_tokens_sha256"]
                    )
                    needed[item["recording"]] = part
                    targets[corpus, item["recording"], item["crop"]] = row
            for rid, ref, source, _ in chroma.records(corpus, needed):
                assert ref == refs[rid] and metadata["identity"]["roles"][rid] == needed[rid]
                for key, row in (
                    (k, r) for k, r in targets.items() if k[0] == corpus and k[1] == rid
                ):
                    clip = data.waveform(*source, row["start"], row["duration"], 0)
                    _, feature = data.extract_pair(clip, row["duration"], extractor, tools)
                    arrays[key] = feature
                    report["features"][str(key)] = dict(
                        partition=needed[rid], sha256=hashlib.sha256(feature.tobytes()).hexdigest()
                    )
                print("Prepared", corpus, rid, flush=True)
        assert set(arrays) == set(targets) and len(arrays) == 316
        for policy in ("strict", "backoff"):
            stem = f"full/{policy}/train/"
            payload = weights.read(root + stem + "best.pt")
            assert (
                hashlib.sha256(payload).hexdigest()
                == audit["summaries"]["full"]["diagnostics"][policy]["checkpoint_sha256"]
            )
            model = author.ChordTransformer(
                **get(stem + "run.json")["identity"]["frontend"]["model_config"]
            ).to(device)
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
            for corpus, parts in chosen.items():
                measured[corpus] = {}
                for part, entries in parts.items():
                    observations = []
                    for item in entries:
                        key = (corpus, item["recording"], item["crop"])
                        row = targets[key]
                        value = probe_event(
                            model, arrays[key], row["tokens"], item, row["duration"], device
                        )
                        if part == "validation" and item["event"] == 0:
                            saved = get(stem + f"selected/{corpus}/crops.json")
                            predicted = next(
                                r
                                for r in saved
                                if r["recording"] == item["recording"] and r["crop"] == item["crop"]
                            )["tokens"][2]
                            value["first_root_replay_matches"] = (
                                value["root"]["prediction"] == predicted
                            )
                        observations.append(dict(item, measured=value))
                    strata = {}
                    for key in ("quality", "root", "phase", "cell"):
                        strata[key] = {
                            str(v): aggregate([r for r in observations if r[key] == v])
                            for v in sorted({r[key] for r in observations})
                        }
                    strata["previous_X"] = {
                        str(v): aggregate(
                            [r for r in observations if r["measured"]["previous_X"] == v]
                        )
                        for v in (False, True)
                    }
                    measured[corpus][part] = dict(
                        overall=aggregate(observations),
                        strata=strata,
                        events=observations,
                        macro_quality={
                            metric: sum(v[metric] for v in strata["quality"].values())
                            / len(strata["quality"])
                            for metric in (
                                "root_accuracy",
                                "quality_accuracy",
                                "joint_conditional_correct",
                            )
                        },
                        matched_cell_mean={
                            metric: sum(v[metric] for v in strata["cell"].values())
                            / len(strata["cell"])
                            for metric in (
                                "root_accuracy",
                                "quality_accuracy",
                                "joint_conditional_correct",
                            )
                        },
                    )
                    print("Probed", policy, corpus, part, len(observations), flush=True)
            assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
            report["models"][policy] = dict(
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                state_unchanged=True,
                measured=measured,
            )
        report["limitations"] = [
            "Quality receives the gold current root; joint scores are conditional, not free-running accuracy.",
            "Matched events/recordings remain correlated; strict prefixes can differ from native backoff supervision.",
            "Feature reconstruction and full probe remain development analysis, not an independent benchmark.",
        ]
    write(output / "summary.json", report)
    write(output / "selection.json", selection)
    files = [p for p in output.iterdir() if p.is_file()]
    write(output / "manifest.json", {p.name: checksum(p) for p in files})
    with zipfile.ZipFile(output.with_suffix(".zip"), "x", zipfile.ZIP_DEFLATED) as z:
        for p in files + [output / "manifest.json"]:
            z.write(p, p.relative_to(output.parent))
    with zipfile.ZipFile(output.with_suffix(".zip")) as z:
        assert z.testzip() is None
    print(output.with_suffix(".zip"), flush=True)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.results, args.checkpoints, args.output, args.device)
