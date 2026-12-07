"""Bounded frozen B15 diagnosis with identical strict prefixes and audio."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from acr.data import chroma, teacher_recipes as data
from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import allowed_next, decode_events
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import teacher_forced
from acr.models.ted import load_author
from acr.training.ted import batch, state_hash
from verify_frontends import checksum, safe_members


@torch.no_grad()
def continuation_positions(model, features, rows):
    result = {}
    for row in rows:
        x, tokens = batch(features, [row], "cpu")
        memory = model._encoding(model.enc_embedding(spec_seq=x))
        _, logits = model._decoding(memory, model.dec_embedding(dec_seq=tokens[:, :-1]))
        assert torch.isfinite(logits).all()
        for position in range(3, len(row["tokens"]) - 1, 3):
            wanted = row["tokens"][position + 1]
            if wanted == 287:
                continue
            allowed = allowed_next(
                row["tokens"][: position + 1], row["duration"], vocabulary_size=289
            )
            predicted = allowed[int(logits[0, position, allowed].argmax())]
            key = f"{row['recording']}/{row['crop']}/{position}"
            result[key] = dict(eos=predicted == 287, previous_X=row["tokens"][position] == 285)
    return result


def run():
    output = Path("reports/baselines/e-augmentation/common-prefix-probe.json")
    work = Path("runs/b15-common-prefix-probe")
    if output.exists() or work.exists():
        raise FileExistsError("Preserve completed/partial probe")
    audit = read("reports/baselines/e-augmentation/target-policy-result.json")
    results = Path("runs/imports/b6-e-target-policy-seed20261119-results.zip")
    checkpoints = results.with_name(results.stem + "-checkpoints.zip")
    assert audit["status"] == "passed"
    assert checksum(results) == audit["results_sha256"]
    assert checksum(checkpoints) == audit["checkpoints_sha256"]
    work.mkdir()
    torch.set_num_threads(4)
    report = dict(
        protocol="b15-common-strict-prefix-v1",
        training=False,
        reselection=False,
        sample_policy="Per corpus, lexicographic first six common-eligible validation crops in each strict first-root stratum (known or X). Selection before checkpoint inference; no target N appears in these strata.",
        results_sha256=audit["results_sha256"],
        checkpoints_sha256=audit["checkpoints_sha256"],
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        samples={},
        features={},
        models={},
        paired={},
        runtime=dict(torch=torch.__version__, numpy=np.__version__),
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda path: json.loads(z.read(root + path))
        plan = get("inputs/configs/baselines/ted-augmentation.json")
        tools = read(Path(plan["tools_root"]) / "tools.json")
        author = load_author(Path(plan["upstream"]), vocabulary_size=289)
        extractor = author.CqtLayer(
            sr=44100, hop_length=4410, n_bins=144, bins_per_octave=24, apply_log=True
        )
        rows_by_corpus, arrays = {}, {}
        for corpus in data.CORPORA:
            prefix = "inputs/" + data.cache_path(plan, corpus, False).as_posix() + "/"
            metadata = get(prefix + "metadata.json")
            remote = metadata["identity"]["tools"]
            local = {k: v for k, v in tools.items() if k not in ("host", "plugin", "transform")}
            assert {k: v for k, v in local.items() if k != "transform_sha256"} == {
                k: v for k, v in remote.items() if k != "transform_sha256"
            }
            transform = chroma.local_path(tools["transform"]).read_bytes()
            assert hashlib.sha256(transform).hexdigest() == local["transform_sha256"]
            assert (
                hashlib.sha256(transform.replace(b"\r\n", b"\n")).hexdigest()
                == remote["transform_sha256"]
            )
            for name, sha in metadata["identity"]["raw_sources"].items():
                assert checksum(Path(name)) == sha
            refs = get(prefix + "references.json")
            index = get(prefix + "index.json")
            paired = paired_rows(index, refs)["strict"]["validation"]
            candidates = sorted(
                (r for r in paired if r["tokens"] is not None),
                key=lambda r: (r["recording"], r["crop"]),
            )
            selected = []
            for first_X in (False, True):
                selected.extend([r for r in candidates if (r["tokens"][2] == 269) == first_X][:6])
            assert len(selected) == 12
            report["samples"][corpus] = [
                {k: r[k] for k in ("recording", "crop", "start", "duration", "tokens")}
                for r in selected
            ]
            required = {r["recording"]: "validation" for r in selected}
            storage = {}
            for rid, ref, source, _ in chroma.records(corpus, required):
                assert ref == refs[rid]
                for row in (r for r in selected if r["recording"] == rid):
                    clip = data.waveform(*source, row["start"], row["duration"], 0)
                    _, feature = data.extract_pair(clip, row["duration"], extractor, tools)
                    original = next(
                        r
                        for r in index
                        if r["recording"] == rid
                        and r["crop"] == row["crop"]
                        and r["view"] == "control"
                    )
                    key = (corpus, rid, row["crop"])
                    row["feature"] = key
                    arrays[key] = feature
                    storage[rid + "/" + str(row["crop"])] = feature
                    report["features"]["/".join(map(str, key))] = dict(
                        waveform_hash_matches=hashlib.sha256(clip.tobytes()).hexdigest()
                        == original["waveform_sha256"],
                        feature_sha256=hashlib.sha256(feature.tobytes()).hexdigest(),
                    )
                    print("Rebuilt", key, flush=True)
            assert all("feature" in r for r in selected)
            feature_path = work / (corpus + ".npz")
            np.savez_compressed(feature_path, **storage)
            report.setdefault("feature_files_sha256", {})[feature_path.as_posix()] = checksum(
                feature_path
            )
            rows_by_corpus[corpus] = selected
        positions = {}
        for policy in ("strict", "backoff"):
            stem = "full/" + policy + "/train/"
            cfg = get(stem + "run.json")["identity"]["frontend"]["model_config"]
            saved = torch.load(
                io.BytesIO(weights.read(root + stem + "best.pt")),
                map_location="cpu",
                weights_only=True,
            )
            model = author.ChordTransformer(**cfg)
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            before = state_hash(model)
            assert before == get(stem + "metrics.json")["selected_state_sha256"]
            measured = {}
            for corpus, rows in rows_by_corpus.items():
                predictions = {
                    (r["recording"], r["crop"]): r
                    for r in get(stem + f"selected/{corpus}/crops.json")
                }
                measured[corpus] = teacher_forced(model, arrays, rows, predictions)
                positions[policy, corpus] = continuation_positions(model, arrays, rows)
                assert (
                    len(positions[policy, corpus])
                    == measured[corpus]["extras"]["continuation"]["tokens"]
                )
                print("Probed", policy, corpus, flush=True)
            assert state_hash(model) == before and all(p.grad is None for p in model.parameters())
            report["models"][policy] = dict(
                state_sha256=before, unchanged=True, common_strict_prefix=measured
            )
        for corpus in data.CORPORA:
            a, b = positions["strict", corpus], positions["backoff", corpus]
            assert set(a) == set(b)
            counts = Counter()
            for key in a:
                name = (
                    "both_eos"
                    if a[key]["eos"] and b[key]["eos"]
                    else (
                        "strict_only_eos"
                        if a[key]["eos"]
                        else "backoff_only_eos" if b[key]["eos"] else "neither_eos"
                    )
                )
                counts[name] += 1
                counts[("after_X/" if a[key]["previous_X"] else "after_non_X/") + name] += 1
            report["paired"][corpus] = dict(
                continuation_positions=len(a),
                counts=dict(counts),
                positions={key: dict(strict=a[key], backoff=b[key]) for key in a},
            )
    report["limitations"] = [
        "Bounded stratified development sample, not complete-corpus evidence or an unbiased corpus-rate estimate.",
        "Strict X prefixes can be uncommon under backoff's native supervision; conditional results are not free-running accuracy.",
        "Audio/FFT/runtime bytes may differ from Kaggle; same local feature arrays are used for both checkpoints.",
    ]
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
