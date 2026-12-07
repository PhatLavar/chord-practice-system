"""Read-only B17 overlap-component and merged-boundary error analysis."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import mir_eval
import numpy as np

from acr.data.guitarset.labels import map_symbol
from acr.evaluation.guitarset import timeline
from acr.evaluation.ted import merge_timeline
from acr.vocabulary import COMPONENTS, QUALITIES
from verify_frontends import checksum, safe_members


def bucket(reference, prediction):
    r, p = map_symbol(reference), map_symbol(prediction)
    if r["complete"] <= 0:
        return "reference_" + r["quality"]
    if p["complete"] < 0:
        return "predicted_X"
    if p["complete"] == 0:
        return "predicted_N"
    if r["root"] != p["root"]:
        return "wrong_root"
    rt, re = COMPONENTS[r["quality"]]
    pt, pe = COMPONENTS[p["quality"]]
    if rt != pt:
        return "root_right_triad_wrong"
    return "root_triad_right_extension_wrong" if re != pe else "complete_components_right"


def match_boundaries(reference, prediction, tolerance):
    """Chronological one-to-one maximum-cardinality matching within tolerance."""
    i = j = matched = 0
    errors = []
    while i < len(reference) and j < len(prediction):
        if prediction[j] < reference[i] - tolerance:
            j += 1
        elif reference[i] < prediction[j] - tolerance:
            i += 1
        else:
            errors.append(abs(prediction[j] - reference[i]))
            matched += 1
            i += 1
            j += 1
    return dict(
        reference=len(reference),
        predicted=len(prediction),
        matched=matched,
        missed=len(reference) - matched,
        extra=len(prediction) - matched,
        absolute_error_seconds=sum(errors),
    )


def verify_helpers():
    assert bucket("C:maj", "C:min") == "root_right_triad_wrong"
    assert bucket("C:maj7", "C:maj") == "root_triad_right_extension_wrong"
    assert bucket("C:maj", "D:maj") == "wrong_root"
    assert bucket("C:maj", "X") == "predicted_X"
    assert bucket("C:maj", "C:(3,5)") == "complete_components_right"
    a = match_boundaries([1, 1.1], [1.05], 0.1)
    assert a["matched"] == 1 and a["missed"] == 1 and a["extra"] == 0
    assert match_boundaries([], [], 0.1)["matched"] == 0


def run():
    verify_helpers()
    output = Path("reports/baselines/e-augmentation/b17-error-analysis.json")
    if output.exists():
        raise FileExistsError("Preserve completed analysis")
    archive = Path("runs/imports/b17-frozen-eos-screen.zip")
    source = Path("runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip")
    audit = json.loads(Path("reports/baselines/e-augmentation/b17-result.json").read_text())
    assert audit["status"] == "passed" and audit["archive_sha256"] == checksum(archive)
    assert checksum(source) == audit["summary"]["input_results_sha256"]
    report = dict(
        protocol="b17-output-component-boundary-v1",
        archive_sha256=checksum(archive),
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        scope="Overlap classification on strictly supported reference chords; raw OOV/N/X separated. Not causal isolation of acoustic errors from boundary errors.",
        conditions={},
    )
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(source) as raw:
        root, original = safe_members(z), safe_members(raw)
        summary = json.loads(z.read(root + "summary.json"))
        for policy, model in summary["models"].items():
            for alpha in model["recognition"]:
                for corpus in ("guitarset", "swd"):
                    prefix = original + f"inputs/data/processed/e-augmentation/full/{corpus}/"
                    refs = json.loads(raw.read(prefix + "references.json"))
                    crop_index = json.loads(raw.read(prefix + "index.json"))
                    song_ids = sorted(
                        {r["recording"] for r in crop_index if r["partition"] == "validation"}
                    )
                    buckets, confusion = Counter(), Counter()
                    boundary = {str(t): Counter() for t in (0.1, 0.2, 0.5)}
                    prediction_edges = near_seams = 0
                    for rid in song_ids:
                        ref = refs[rid]
                        ri, rl = timeline(
                            ref["events"], ref["duration"], [e["value"] for e in ref["events"]], "X"
                        )
                        lines = [
                            line.split(maxsplit=2)
                            for line in z.read(root + f"{policy}/{alpha}/{corpus}/{rid}.lab")
                            .decode()
                            .splitlines()
                        ]
                        pi = np.asarray([[float(a), float(b)] for a, b, _ in lines])
                        pl = [label for _, _, label in lines]
                        aligned, labels, predicted = mir_eval.util.merge_labeled_intervals(
                            np.asarray(ri), rl, pi, pl
                        )
                        for duration, r, p in zip(np.diff(aligned).ravel(), labels, predicted):
                            name = bucket(r, p)
                            buckets[name] += float(duration)
                            rm, pm = map_symbol(r), map_symbol(p)
                            if (
                                rm["complete"] > 0
                                and pm["complete"] > 0
                                and rm["root"] == pm["root"]
                            ):
                                confusion[rm["quality"] + "->" + pm["quality"]] += float(duration)
                        assert abs(sum(np.diff(aligned).ravel()) - ref["duration"]) < 1e-6
                        merged, _ = merge_timeline(ri, rl)
                        rb, pb = merged[1:, 0].tolist(), pi[1:, 0].tolist()
                        for tolerance in boundary:
                            boundary[tolerance].update(match_boundaries(rb, pb, float(tolerance)))
                        seams = [
                            r["start"]
                            for r in crop_index
                            if r["recording"] == rid and r["view"] == "control" and r["crop"] > 0
                        ]
                        prediction_edges += len(pb)
                        near_seams += sum(any(abs(t - s) < 1e-8 for s in seams) for t in pb)
                    supported = sum(v for k, v in buckets.items() if not k.startswith("reference_"))
                    right = buckets["complete_components_right"]
                    root_right = (
                        right
                        + buckets["root_right_triad_wrong"]
                        + buckets["root_triad_right_extension_wrong"]
                    )
                    for counts in boundary.values():
                        counts["precision"] = (
                            counts["matched"] / counts["predicted"] if counts["predicted"] else 0
                        )
                        counts["recall"] = (
                            counts["matched"] / counts["reference"] if counts["reference"] else 0
                        )
                    report["conditions"][f"{policy}/{alpha}/{corpus}"] = dict(
                        supported_reference_seconds=supported,
                        buckets_seconds=dict(buckets),
                        supported_component_exact_fraction=right / supported,
                        supported_root_fraction=root_right / supported,
                        quality_confusions_given_correct_root_seconds=dict(confusion.most_common()),
                        boundary=dict(boundary),
                        predicted_internal_boundaries=prediction_edges,
                        predicted_boundaries_at_crop_seams=near_seams,
                    )
    report["limitations"] = [
        "Component buckets use overlap durations, so timing errors can appear as root/quality errors; no counterfactual feature pooling or oracle-boundary re-inference.",
        "Boundary matching ignores chord identity, uses all merged raw-reference transitions including X/gaps, and is maximum-cardinality chronological rather than minimum-total-distance matching.",
        "Reference events and per-song errors are correlated; no significance or final teacher selection.",
    ]
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
