"""Read-only Billboard feature admission for the proposed chroma F/E study."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import tarfile
import unicodedata

import numpy as np

from acr.data import nnls
from acr.data.billboard.audit import read_events
from acr.data.guitarset.cqt import digest
from acr.data.guitarset.event_crops import canonical_intervals, inspect_crop
from acr.data.guitarset.labels import map_symbol

PLAN = Path("configs/baselines/billboard-admission.json")


def normalized_credit(value):
    value = unicodedata.normalize("NFKD", value).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in value).split())


def roles(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups, selected = defaultdict(list), {}
    seen = set()
    for row in rows:
        rid = row["id"]
        if (
            not re.fullmatch(r"[0-9]{4}", rid)
            or rid in seen
            or row["partition"] not in {"train_labeled", "train_hidden", "validation", "test"}
        ):
            raise ValueError("Invalid or duplicate Billboard slot")
        seen.add(rid)
        groups[row["group"]].append(row)
    for members in groups.values():
        representative = min(row["id"] for row in members)
        if len({row["partition"] for row in members}) != 1 or any(
            row["representative"] != representative for row in members
        ):
            raise ValueError("Duplicate group crosses partitions or has an invalid representative")
        row = next(row for row in members if row["id"] == representative)
        if row["partition"] in ("train_labeled", "validation"):
            selected[representative] = row
    return rows, selected


def rollon_transform(template):
    """Derive a separate 1% transform; never rewrite the reviewed 0% transform."""
    pattern = r'vamp:parameter_binding\s*\[\s*vamp:parameter\s*\[\s*vamp:identifier "([^"]+)"\s*\]\s*;\s*vamp:value "([^"]+)"\^\^xsd:float\s*;\s*\]'
    parameters = re.findall(pattern, template)
    expected = dict(chromanormalize=0, rollon=0, s=0.7, tuningmode=0, useNNLS=1, whitening=1)
    if len(parameters) != len(expected) or {k: float(v) for k, v in parameters} != expected:
        raise ValueError("Expected the reviewed NNLS default parameter bindings")
    result = re.sub(
        pattern,
        lambda match: (
            match.group(0).replace('vamp:value "0"', 'vamp:value "1"')
            if match.group(1) == "rollon"
            else match.group(0)
        ),
        template,
    )
    assert dict(re.findall(pattern, result))["rollon"] == "1"
    return result


def inspect_recording(times, x, events):
    """No imputed tail features, label simplification, or N-for-OOV substitution."""
    duration = events[-1][1]
    raw = [dict(time=a, duration=b - a, value=label) for a, b, label in events]
    intervals, corrections = canonical_intervals(raw, duration)
    unique = {label: map_symbol(label) for _, _, label in events}
    starts = np.asarray([a for a, _, _ in events])
    ends = np.asarray([b for _, b, _ in events])
    labels = np.asarray([unique[label]["complete"] for _, _, label in events], dtype=np.int64)
    indices = np.searchsorted(starts, times, side="right") - 1
    covered = (indices >= 0) & (times < ends[np.maximum(indices, 0)])
    y = np.where(covered, labels[np.maximum(indices, 0)], -100)
    # The F family uses 2048/22050 s, exactly twice the native Billboard NNLS hop.
    f_labels, f_covered = y[::2], covered[::2]
    frame_counts = Counter(
        "N" if label == 0 else ("X_or_OOV_or_gap" if label < 0 else "supported_chord")
        for label in f_labels
    )
    quality = Counter()
    for a, b, label in events:
        quality[unique[label]["quality"]] += b - a
    crops, retained = [], Counter()
    for index, start in enumerate(np.arange(0, duration, 25.6)):
        end = min(float(start) + 25.6, duration)
        row = inspect_crop(intervals, float(start), end)
        # Full-record NNLS context: sample only real timestamps; zero-pad after true crop end.
        target = start + np.arange(257) / 10
        target = target[(target <= end + 1e-9) & (target < duration)]
        try:
            _, error = nnls.align(times, x, target)
            row["feature_alignment_max_seconds"] = error
            row["feature_coverage"] = True
        except ValueError:
            row["feature_coverage"] = False
        row.update(
            crop=index,
            accepted_E=row["accepted_289"] and row["feature_coverage"],
            valid_input_frames=len(target),
            padded_input_frames=257 - len(target),
        )
        if row["accepted_E"]:
            for interval in intervals:
                length = min(end, interval["end"]) - max(start, interval["start"])
                if length > 0:
                    retained[interval["quality"]] += length
        crops.append(row)
    return (
        dict(
            duration=duration,
            frames=len(times),
            labeled_frames=int(covered.sum()),
            outside_annotation_frames=int((~covered).sum()),
            frame_counts=dict(frame_counts),
            annotation_intervals=len(events),
            quality_seconds=dict(quality),
            corrections=corrections,
            last_frame_seconds=float(times[-1]),
            annotation_end_minus_last_frame=duration - float(times[-1]),
            F_frames=len(f_labels),
            F_covered_frames=int(f_covered.sum()),
            F_scored_frames=int(((f_labels >= 0) & f_covered).sum()),
            E_retained_quality_seconds=dict(retained),
            E_crops=len(crops),
            E_accepted=sum(row["accepted_E"] for row in crops),
        ),
        crops,
    )


def audit(plan_path, output):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan["protocol"] != "b5-billboard-chroma-admission-v1":
        raise ValueError("Unexpected Billboard admission plan")
    manifest_hash = hashlib.sha256(
        Path(plan["manifest"]).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if manifest_hash != plan["manifest_sha256_lf"]:
        raise ValueError("Billboard frozen partition manifest changed")
    if output.exists():
        raise FileExistsError("Preserve prior audits; use a fresh output directory")
    raw = Path(plan["raw"])
    pinned = json.loads(Path(plan["p0_summary"]).read_text())["source_sha256"]
    for name, expected in pinned.items():
        if digest(raw / name) != expected:
            raise ValueError("Billboard source differs from P0: " + name)
    rows, selected = roles(plan["manifest"])
    with (raw / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = {row["id"].zfill(4): row for row in csv.DictReader(stream)}
    credits = defaultdict(list)
    for row in rows:
        source = index[row["id"]]
        if any(row[key] != source[key] for key in ("artist", "title")):
            raise ValueError("Frozen manifest metadata disagrees with source index")
        credits[(normalized_credit(row["artist"]), normalized_credit(row["title"]))].append(row)
    credit_conflicts = [
        members for members in credits.values() if len({r["partition"] for r in members}) > 1
    ]
    report = dict(
        protocol=plan["protocol"],
        source_sha256=pinned,
        manifest_sha256_lf=manifest_hash,
        frozen_groups=len({row["group"] for row in rows}),
        selected_representatives=len(selected),
        selected_partitions=dict(Counter(row["partition"] for row in selected.values())),
        labels_read_only_from=["train_labeled", "validation"],
        recordings={},
        crops=[],
        excluded={},
        normalized_credit_partition_conflicts=credit_conflicts,
        source_feature_recipe=plan["source_feature_recipe"],
        proposed_recipe=plan["proposed_recipe"],
        cross_corpus=dict(
            status="catalog/provenance review only; cross-corpus recording matching is not yet certified",
            guitarset="Improvised performances; no matching commercial song catalog ID is supplied.",
            swd="Schubert Winterreise D911 performances; source recording catalog differs from Billboard pop slots.",
            limit="No Billboard waveform hashes or audio fingerprints are available. Absence of cross-corpus recording/work overlap is not certified.",
        ),
    )
    fingerprints = defaultdict(list)
    with (
        tarfile.open(raw / "full.tar.xz") as labels,
        tarfile.open(raw / "billboard-2.0-chordino.tar.xz", "r|xz") as features,
    ):
        members = {
            Path(m.name).parent.name: m
            for m in labels
            if m.isfile() and m.name.endswith("/full.lab")
        }
        found = set()
        for member in features:
            rid = Path(member.name).parent.name
            if (
                not member.isfile()
                or not member.name.endswith("/bothchroma.csv")
                or rid not in selected
            ):
                continue
            if rid in found or rid not in members:
                raise ValueError("Unexpected/missing selected pair: " + rid)
            found.add(rid)
            data = features.extractfile(member).read()
            annotation = labels.extractfile(members[rid]).read()
            try:
                times, x = nnls.parse_csv(data.decode())
                events = read_events(annotation.decode().splitlines())
                record, crops = inspect_recording(times, x, events)
            except ValueError as exc:
                report["excluded"][rid] = str(exc)
                continue
            fingerprint = hashlib.sha256(times.tobytes() + x.tobytes()).hexdigest()
            fingerprints[fingerprint].append(rid)
            record.update(
                partition=selected[rid]["partition"],
                group=selected[rid]["group"],
                artist=selected[rid]["artist"],
                title=selected[rid]["title"],
                feature_csv_sha256=hashlib.sha256(data).hexdigest(),
                annotation_sha256=hashlib.sha256(annotation).hexdigest(),
                semantic_feature_sha256=fingerprint,
            )
            report["recordings"][rid] = record
            report["crops"].extend(
                dict(recording=rid, partition=record["partition"], **crop) for crop in crops
            )
            if len(found) % 50 == 0:
                print("Billboard admission", len(found), "/", len(selected), flush=True)
        if found != selected.keys():
            raise ValueError("Missing selected features: " + str(selected.keys() - found))
    report["semantic_feature_duplicates"] = [ids for ids in fingerprints.values() if len(ids) > 1]
    totals = {}
    for part in ("train_labeled", "validation"):
        recordings = [row for row in report["recordings"].values() if row["partition"] == part]
        crops = [row for row in report["crops"] if row["partition"] == part]
        quality, retained = Counter(), Counter()
        for row in recordings:
            quality.update(row["quality_seconds"])
            retained.update(row["E_retained_quality_seconds"])
        totals[part] = dict(
            recordings=len(recordings),
            hours=sum(r["duration"] for r in recordings) / 3600,
            native_frames=sum(r["frames"] for r in recordings),
            F_frames=sum(r["F_frames"] for r in recordings),
            F_scored_frames=sum(r["F_scored_frames"] for r in recordings),
            E_crops=len(crops),
            E_accepted=sum(r["accepted_E"] for r in crops),
            E_feature_uncovered=sum(not r["feature_coverage"] for r in crops),
            E_grid_or_length_invalid=sum(not r["accepted_289"] for r in crops),
            quality_seconds=dict(quality),
            E_rejection_reasons=dict(
                Counter(reason for row in crops for reason in row["reasons_289"])
            ),
            E_quantization_disagreement_seconds=sum(
                row["quantization_disagreement_seconds"] or 0 for row in crops if row["accepted_E"]
            ),
            E_retained_quality_seconds=dict(retained),
            maximum_missing_tail_seconds=max(
                r["annotation_end_minus_last_frame"] for r in recordings
            ),
        )
    report["totals"] = totals
    report["status"] = "audit_complete_training_not_started"
    report["gates"] = dict(
        source_hashes=True,
        frozen_duplicate_group_roles=True,
        no_normalized_credit_partition_conflicts=not credit_conflicts,
        no_semantic_duplicate_representatives=not report["semantic_feature_duplicates"],
        all_selected_rows_parse=not report["excluded"],
        feature_compatible_pilot_candidate=not credit_conflicts
        and not report["semantic_feature_duplicates"]
        and not report["excluded"],
        exact_Billboard_extractor_reproduction="unverified: historical host/plugin versions and original audio unavailable",
        cross_corpus_acoustic_deduplication="unavailable without Billboard audio",
        ready_for_full_training=False,
    )
    output.mkdir(parents=True)
    documents = {
        "admission.json": {k: v for k, v in report.items() if k not in ("recordings", "crops")},
        "recordings.json": report["recordings"],
        "crops.json": report["crops"],
    }
    for name, document in documents.items():
        (output / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/baselines/billboard-admission")
    )
    args = parser.parse_args()
    audit(args.plan, args.output)
