"""Replay prespecified b13 selected-checkpoint samples on CPU, without optimization."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from acr.data import chroma
from acr.data.multicorpus import read
from acr.models.btc import BTCFrame, btc_to_project, predict_frames
from acr.models.ted import greedy_tokens, load_author
from acr.training.btc import write_json
from verify_frontends import checksum, safe_members
from verify_mixture import state_digest


def replay(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve existing replay evidence")
    torch.set_num_threads(4)
    report = dict(
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        sample_policy="Lexicographically first validation recording per corpus, all E crops for that recording; both arms and families.",
        scope="CPU forward samples only; no optimizer, gold token prefixes, checkpoint selection or normalization refit.",
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device="cpu"),
        samples={},
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as w:
        root = safe_members(z)
        assert safe_members(w) == root
        get = lambda path: json.loads(z.read(root + path))
        plan = get("full-summary.json")["plan"]
        spec = read(Path(plan["tools_root"]) / "tools.json")
        arrays, indices, references = {}, {}, {}
        provenance = {}
        for corpus in chroma.CORPORA:
            cache = chroma.cache_path(plan, corpus, False)
            local = chroma.validate(cache, chroma.identity(plan, corpus, False, spec))
            exported = get("inputs/" + cache.as_posix() + "/metadata.json")
            for key in ("sources", "source_sha256_lf", "roles"):
                assert local["identity"][key] == exported["identity"][key]
            local_tools, exported_tools = local["identity"]["tools"], exported["identity"]["tools"]
            assert {k: v for k, v in local_tools.items() if k != "transform_sha256"} == {
                k: v for k, v in exported_tools.items() if k != "transform_sha256"
            }
            transform = chroma.local_path(spec["transform"]).read_bytes()
            assert hashlib.sha256(transform).hexdigest() == local_tools["transform_sha256"]
            assert (
                hashlib.sha256(transform.replace(b"\r\n", b"\n")).hexdigest()
                == exported_tools["transform_sha256"]
            )
            refs = get("full/control/btc/train/inputs.json")["validation_references"][corpus]
            local_refs = read(cache / "references.json")
            assert all(local_refs[rid] == ref for rid, ref in refs.items())
            rid = sorted(refs)[0]
            references[corpus] = {rid: refs[rid]}
            indices[corpus] = get("inputs/" + cache.as_posix() + "/index.json")
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as a:
                arrays[corpus] = {rid: (a["times"], a["x"])}
            provenance[corpus] = dict(
                recording=rid,
                local_cache_sha256=checksum(cache / "metadata.json"),
                exported_cache_sha256=hashlib.sha256(
                    z.read(root + "inputs/" + cache.as_posix() + "/metadata.json")
                ).hexdigest(),
                same_recipe_sources_splits=True,
                transform_difference="Only CRLF/LF serialization; normalized SHA matches export",
                exact_feature_artifact_hash=checksum(cache / (rid + ".npz"))
                == exported["artifact_sha256"][rid + ".npz"],
            )
        report["features"] = provenance
        features = chroma.EventFeatures(arrays, indices, references)
        for family in ("btc", "ted"):
            for arm in ("control", "billboard"):
                stem = f"full/{arm}/{family}/train/"
                run = get(stem + "run.json")
                cfg = get(
                    "inputs/" + run["identity"]["plan"]["sources"]["guitarset"][family + "_config"]
                )
                model_cfg = run["identity"]["frontend"]["model_config"]
                model = (
                    BTCFrame(model_cfg)
                    if family == "btc"
                    else load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
                        **model_cfg
                    )
                )
                saved = torch.load(
                    io.BytesIO(w.read(root + stem + "best.pt")),
                    map_location="cpu",
                    weights_only=True,
                )
                model.load_state_dict(saved["state_dict"], strict=True)
                model.eval()
                initial = state_digest(model.state_dict())
                assert initial == get(stem + "metrics.json")["selected_state_sha256"]
                inputs = get(stem + "inputs.json")
                for corpus in chroma.CORPORA:
                    started = time.perf_counter()
                    rid = next(iter(references[corpus]))
                    prefix = stem + "selected/" + corpus + "/"
                    measured = dict(recording=rid)
                    if family == "btc":
                        times, x = arrays[corpus][rid]
                        times, x = times[::2], x[::2].copy()
                        norm = inputs["normalization"]
                        logits = predict_frames(
                            model, ((x - norm["mean"]) / norm["std"]).astype(np.float32)
                        )
                        with np.load(
                            io.BytesIO(z.read(root + prefix + rid + ".npz")), allow_pickle=False
                        ) as a:
                            np.testing.assert_array_equal(times, a["times"])
                            measured.update(
                                decisions=len(times),
                                changed_decisions=int(
                                    (logits.argmax(0).numpy() != a["btc_prediction"]).sum()
                                ),
                            )
                        rows = [
                            r
                            for r in csv.DictReader(
                                io.StringIO(z.read(root + prefix + "reference_events.csv").decode())
                            )
                            if r["recording"] == rid
                        ]
                        probability = logits.softmax(0)
                        changed = 0
                        error = 0.0
                        for row in rows:
                            lo, hi = np.searchsorted(
                                times, [float(row["start"]), float(row["end"])]
                            )
                            mean = probability[:, lo:hi].mean(1)
                            changed += int(int(mean.argmax()) != int(row["btc_id"]))
                            error = max(
                                error, abs(float(mean.max()) - float(row["mean_probability"]))
                            )
                        measured.update(
                            event_rows=len(rows),
                            changed_event_winners=changed,
                            max_event_probability_error=error,
                        )
                    else:
                        expected = [r for r in get(prefix + "crops.json") if r["recording"] == rid]
                        source = [
                            (i, r) for i, r in enumerate(indices[corpus]) if r["recording"] == rid
                        ]
                        assert len(expected) == len(source)
                        changed = 0
                        for (i, row), original in zip(source, expected, strict=True):
                            assert row["crop"] == original["crop"]
                            duration = original["observed_duration"]
                            if duration > 0:
                                x = torch.from_numpy(features[corpus, i]).unsqueeze(0)
                                generated = greedy_tokens(
                                    model, x, duration, max_tokens=512, vocabulary_size=289
                                )
                            else:
                                generated = dict(tokens=[], forced_stop=False)
                            changed += int(
                                any(generated[k] != original[k] for k in ("tokens", "forced_stop"))
                            )
                        measured.update(decisions=len(source), changed_decisions=changed)
                    measured["elapsed_seconds"] = time.perf_counter() - started
                    report["samples"][arm + "/" + family + "/" + corpus] = measured
                    print(arm, family, corpus, measured, flush=True)
                assert state_digest(model.state_dict()) == initial
        report["limitations"] = [
            "Only three validation recordings per model, not full-corpus inference or probability verification.",
            "Locally reconstructed feature NPZ container hashes may differ; raw source/recipe/splits match, but byte-identical features are not certified.",
            "CPU/runtime differences can change numerical decisions; deviations are reported rather than hidden.",
        ]
        report["all_sample_decisions_match"] = all(
            r["changed_decisions"] == 0 and r.get("changed_event_winners", 0) == 0
            for r in report["samples"].values()
        )
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("runs/imports/b5-billboard-fe-seed20261119-results.zip"),
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path("runs/imports/b5-billboard-fe-seed20261119-results-checkpoints.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baselines/billboard-mixture/selected-sample-replay.json"),
    )
    args = parser.parse_args()
    replay(args.results, args.checkpoints, args.output)
