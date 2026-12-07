"""Frozen B13 E target/feature audit and bounded train/development decoding diagnosis."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from acr.data import chroma, nnls
from acr.data.event_tokens import decode_events
from acr.data.guitarset.cqt import frame_labels
from acr.data.guitarset.event_crops import canonical_intervals
from acr.data.multicorpus import read
from acr.evaluation.ted_unknown import reference_slices, target_summary, teacher_forced
from acr.models.ted import greedy_tokens, load_author
from acr.training.btc import write_json
from verify_frontends import checksum, safe_members
from verify_mixture import state_digest


def stratum(row):
    events = decode_events(row["tokens"], row["duration"], vocabulary_size=289)
    first = "X" if events[0][2] < 0 else ("N" if events[0][2] == 0 else "chord")
    return "/".join(
        (
            first,
            "multi" if len(events) > 1 else "single",
            "full" if abs(row["duration"] - 25.6) < 1e-8 else "tail",
        )
    )


def select(rows, count=2):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["recording"], r["crop"])):
        if row["tokens"] is not None:
            groups[stratum(row)].append(row)
    return [row for key in sorted(groups) for row in groups[key][:count]]


def decoded(row):
    observed = row.get("observed_duration", row["duration"])
    result = decode_events(row["tokens"], observed, vocabulary_size=289) if observed > 0 else []
    if observed < row["duration"]:
        result.append((observed, row["duration"], -100))
    return result


def compare(row, prediction):
    gold = decode_events(row["tokens"], row["duration"], vocabulary_size=289)
    predicted = decoded(prediction)
    exact = known = known_correct = x_on_known = 0.0
    for a, b, target in gold:
        for c, d, value in predicted:
            seconds = max(0.0, min(b, d) - max(a, c))
            exact += seconds * int(value == target)
            if target > 0:
                known += seconds
                known_correct += seconds * int(value == target)
                x_on_known += seconds * int(value < 0)
    return dict(
        target_events=len(gold),
        predicted_events=len(predicted),
        mapped_exact_seconds_including_X=exact,
        known_target_seconds=known,
        known_correct_seconds=known_correct,
        X_on_known_seconds=x_on_known,
        duration=row["duration"],
        generated_one_X_event=len(predicted) == 1 and predicted[0][2] < 0,
    )


def population(predictions, index, references):
    by_key = {(r["recording"], r["crop"]): r for r in index if r["partition"] == "validation"}
    assert set(by_key) == {(r["recording"], r["crop"]) for r in predictions}
    groups = defaultdict(Counter)
    confusion = defaultdict(Counter)
    for prediction in predictions:
        row = by_key[prediction["recording"], prediction["crop"]]
        kind = "full" if abs(row["duration"] - 25.6) < 1e-8 else "tail"
        events = decoded(prediction)
        g = groups[kind]
        g["crops"] += 1
        g["seconds"] += row["duration"]
        g["generated_one_X_event"] += int(
            prediction["observed_duration"] > 0
            and len(
                decode_events(
                    prediction["tokens"], prediction["observed_duration"], vocabulary_size=289
                )
            )
            == 1
            and events[0][2] < 0
        )
        g["predicted_X_seconds"] += sum(b - a for a, b, c in events if c < 0)
        g["observation_tail_X_seconds"] += row["duration"] - row["observed_duration"]
        slices = reference_slices(references[row["recording"]], row["start"], row["duration"])
        for a, b, target in slices:
            for c, d, value in events:
                confusion[target]["X" if value < 0 else ("N" if value == 0 else "chord")] += max(
                    0.0, min(b, d) - max(a, c)
                )
    return dict(by_duration=dict(groups), reference_group_prediction_seconds=dict(confusion))


def audit_data(z, root, plan):
    arrays, indices, references, samples = {}, {}, {}, {}
    report = {}
    spec = read(Path(plan["tools_root"]) / "tools.json")
    get = lambda p: json.loads(z.read(root + p))
    for corpus in chroma.CORPORA:
        cache = chroma.cache_path(plan, corpus, False)
        metadata = chroma.validate(cache, chroma.identity(plan, corpus, False, spec))
        exported = get("inputs/" + cache.as_posix() + "/metadata.json")
        for key in ("sources", "source_sha256_lf", "roles"):
            assert metadata["identity"][key] == exported["identity"][key]
        for path, sha in metadata["identity"]["sources"].items():
            assert checksum(Path(path)) == sha, path
        refs = read(cache / "references.json")
        rows = read(cache / "index.json")
        assert refs == get("inputs/" + cache.as_posix() + "/references.json")
        assert rows == get("inputs/" + cache.as_posix() + "/index.json")
        by_record = defaultdict(list)
        for row in rows:
            by_record[row["recording"]].append(row)
        observations = Counter()
        raw = defaultdict(Counter)
        native = {}
        for rid, role in metadata["identity"]["roles"].items():
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as a:
                times, x, y = a["times"], a["x"], a["y"]
            assert x.shape == (len(times), 24) and np.isfinite(x).all() and (x >= 0).all()
            assert times[0] == 0 and np.all(np.diff(times) > 0)
            np.testing.assert_allclose(np.diff(times), nnls.STEP / nnls.RATE, atol=1e-8, rtol=0)
            np.testing.assert_array_equal(y, frame_labels(times, refs[rid]["events"]))
            rebuilt = chroma.geometry(times, refs[rid])
            for old, new in zip(by_record[rid], rebuilt, strict=True):
                assert all(old[k] == v for k, v in new.items())
            intervals, _ = canonical_intervals(refs[rid]["events"], refs[rid]["duration"])
            for interval in intervals:
                raw[role][interval["quality"]] += interval["end"] - interval["start"]
            native[rid] = (times, x)
            observations["recordings"] += 1
        references[corpus], indices[corpus], arrays[corpus] = refs, rows, native
        parts = {}
        for partition in ("train", "validation"):
            part = [
                dict(row, feature=(corpus, i))
                for i, row in enumerate(rows)
                if row["partition"] == partition
            ]
            chosen = select(part)
            samples[corpus, partition] = chosen
            parts[partition] = dict(
                targets=target_summary(part),
                raw_duration_by_quality=dict(raw[partition]),
                selected_crops=[
                    dict(recording=r["recording"], crop=r["crop"], stratum=stratum(r))
                    for r in chosen
                ],
            )
        report[corpus] = dict(
            local_metadata_sha256=checksum(cache / "metadata.json"),
            contract_checks=dict(observations),
            partitions=parts,
        )
        print("Audited data", corpus, len(native), "records", len(rows), "crops", flush=True)
    features = chroma.EventFeatures(arrays, indices, references)
    for corpus in chroma.CORPORA:
        valid_frames = padding_frames = 0
        for i, row in enumerate(indices[corpus]):
            view = features[corpus, i]
            assert view.shape == (257, 24) and np.isfinite(view).all()
            times, _ = arrays[corpus][row["recording"]]
            target = row["start"] + np.arange(257) / 10
            valid = (
                (target <= row["start"] + row["duration"] + 1e-9)
                & (target < references[corpus][row["recording"]]["duration"])
                & (target <= times[-1] + nnls.STEP / nnls.RATE + 1e-8)
            )
            assert not view[~valid].any()
            valid_frames += int(valid.sum())
            padding_frames += int((~valid).sum())
        report[corpus]["contract_checks"].update(
            event_views=len(indices[corpus]),
            observed_grid_frames=valid_frames,
            padding_grid_frames=padding_frames,
        )
    return features, indices, references, samples, report


@torch.no_grad()
def invariance(model, features, rows):
    row = max(rows, key=lambda r: len(r["tokens"]))
    x = torch.from_numpy(features[row["feature"]]).unsqueeze(0)
    tokens = torch.tensor([row["tokens"][:-1]])
    logits = model(spec_seq=x, dec_seq=tokens)["logits"]
    short = model(spec_seq=x, dec_seq=tokens[:, :2])["logits"]
    error = float((logits[:, :2] - short).abs().max())
    assert error < 1e-4, "Future decoder tokens changed an initial prediction"
    padded = torch.nn.functional.pad(tokens, (0, 5), value=288)
    padded_logits = model(spec_seq=x, dec_seq=padded)["logits"]
    pad_error = float((padded_logits[:, : tokens.shape[1]] - logits).abs().max())
    assert pad_error < 1e-4, "Trailing PAD changed an earlier prediction"
    return dict(max_prefix_error=error, max_trailing_PAD_error=pad_error, threshold=1e-4)


def run(results, checkpoints, output):
    if output.exists():
        raise FileExistsError("Preserve previous diagnostics")
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    report = dict(
        protocol="b5-frozen-E-diagnostic-v1",
        results_sha256=checksum(results),
        checkpoints_sha256=checksum(checkpoints),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        selection_policy="Before inference: first two recording/crop IDs per target-first-class X/N/chord x single/multiple target events x full/tail duration, separately for each corpus and partition. Encodable targets only for conditional probes; full validation population remains unfiltered.",
        training=False,
        reselection=False,
        models={},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device="cpu"),
    )
    with zipfile.ZipFile(results) as z, zipfile.ZipFile(checkpoints) as weights:
        root = safe_members(z)
        assert safe_members(weights) == root
        get = lambda p: json.loads(z.read(root + p))
        plan = get("full-summary.json")["plan"]
        features, index, references, samples, data = audit_data(z, root, plan)
        report["data"] = data
        write_json(output / "plan.json", {k: v for k, v in report.items() if k != "models"})
        for arm in ("control", "billboard"):
            stem = f"full/{arm}/ted/train/"
            record = get(stem + "run.json")
            cfg = get("inputs/" + record["identity"]["plan"]["sources"]["guitarset"]["ted_config"])
            model = load_author(Path(cfg["upstream"]), vocabulary_size=289).ChordTransformer(
                **record["identity"]["frontend"]["model_config"]
            )
            checkpoint = root + stem + "best.pt"
            payload = weights.read(checkpoint)
            saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            before = state_digest(model.state_dict())
            assert before == get(stem + "metrics.json")["selected_state_sha256"]
            measured = dict(
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                state_sha256=before,
                corpora={},
            )
            for corpus in chroma.CORPORA:
                original = get(stem + "selected/" + corpus + "/crops.json")
                saved_validation = {(r["recording"], r["crop"]): r for r in original}
                current = dict(
                    population_validation=population(original, index[corpus], references[corpus]),
                    conditional={},
                )
                for partition in ("train", "validation"):
                    selected = samples[corpus, partition]
                    generated, details = {}, []
                    started = time.perf_counter()
                    for row in selected:
                        observed = row["observed_duration"]
                        x = torch.from_numpy(features[row["feature"]]).unsqueeze(0)
                        pred = greedy_tokens(
                            model, x, observed, max_tokens=512, vocabulary_size=289
                        )
                        prediction = {**row, **pred}
                        generated[row["recording"], row["crop"]] = prediction
                        detail = dict(
                            recording=row["recording"],
                            crop=row["crop"],
                            stratum=stratum(row),
                            **compare(row, prediction),
                            prediction=pred,
                        )
                        if partition == "validation":
                            old = saved_validation[row["recording"], row["crop"]]
                            detail["saved_tokens_match"] = (
                                pred["tokens"] == old["tokens"]
                                and pred["forced_stop"] == old["forced_stop"]
                            )
                        details.append(detail)
                    tf = teacher_forced(model, features, selected, generated)
                    assert tf["replay"].get("first_root_replay_mismatches", 0) == 0
                    total = Counter()
                    for detail in details:
                        for key in (
                            "duration",
                            "mapped_exact_seconds_including_X",
                            "known_target_seconds",
                            "known_correct_seconds",
                            "X_on_known_seconds",
                            "target_events",
                            "predicted_events",
                        ):
                            total[key] += detail[key]
                    current["conditional"][partition] = dict(
                        crops=len(selected),
                        teacher_forced=tf,
                        free_sample_totals=dict(total),
                        invariance=invariance(model, features, selected),
                        details=details,
                        elapsed_seconds=time.perf_counter() - started,
                    )
                    print(
                        "Diagnosed",
                        arm,
                        corpus,
                        partition,
                        len(selected),
                        "crops; CE",
                        round(tf["ce"], 4),
                        flush=True,
                    )
                measured["corpora"][corpus] = current
                write_json(output / (arm + "-partial.json"), measured)
            assert state_digest(model.state_dict()) == before
            measured["state_unchanged"] = True
            report["models"][arm] = measured
        report["status"] = "completed"
        report["limitations"] = [
            "Diagnostic strata are not population-weighted estimates or replacement headline scores.",
            "Teacher-forced probes receive reference prefixes; probabilities are not calibrated confidence.",
            "Contract/timing-grid checks cannot establish true waveform/annotation alignment for feature-only Billboard.",
            "No training, causal intervention on learning recipe, architecture replacement or paper benchmark reproduction.",
        ]
    write_json(output / "diagnosis.json", report)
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
        "--output", type=Path, default=Path("reports/baselines/billboard-mixture/e-diagnostic")
    )
    args = parser.parse_args()
    run(args.results, args.checkpoints, args.output)
