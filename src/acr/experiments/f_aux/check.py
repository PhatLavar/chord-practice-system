"""F-AUX-v1 section 5: input check on training inputs only. No model and no score.

python -m acr.experiments.f_aux.check --cache data/processed/f-aux-v1 --output <json>

The F-LEN studies have no clips and no --cache: only the song inputs and the NNLS tools are checked.
F-AAM-v1, F-RWC-v1, F-MIX-v1 and F-POP-v1 check the same, and each pinned input of their own (AAM,
RWC, BPSD, POP909-CL) with F-AAM's level rule. The last three also stop when the
song cache differs from the earlier study's.
"""

import argparse
from pathlib import Path

import numpy as np

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_json
from acr.data import chroma
from acr.data.clip_cache import load, section_sha256, validate
from acr.data.guitarset.cqt import normalization as refit
from acr.data.student import load_inputs
from acr.experiments.f_aux.protocol import (
    PLAN,
    SOURCES,
    check_tools,
    extra_source,
    load_plan,
    refuse_protected,
    source_inputs,
)


def frozen_normalization(plan):
    """F's scalar with the train roster it was fitted on, as `load_inputs` requires."""
    ids = sorted(
        f"{c}/{rid}"
        for c in ("guitarset", "swd")
        for rid, role in chroma.roster(c, False).items()
        if role == "train"
    )
    values = plan["normalization"]
    return dict(
        mean=values["mean"], std=values["std"], fit_partition=values["fit_partition"], train_ids=ids
    )


def load_songs(plan):
    """Admitted train/dev songs under F's pinned scalar, plus the refit of that scalar."""
    refuse_protected(plan, {c: chroma.roster(c, False) for c in chroma.CORPORA})
    data = load_inputs(plan, frozen_normalization(plan), False)
    fitted = {f"{c}/{r}": s for c in ("guitarset", "swd") for r, s in data["train"][c].items()}
    again = refit(fitted, dict.fromkeys(fitted, "train"))
    drift = dict(mean=again["mean"], std_minus_one=again["std"] - 1)
    if max(map(abs, drift.values())) > plan["normalization"]["refit_check_tolerance"]:
        raise ValueError(f"Song cache does not reproduce F's normalization: {drift}")
    return data, drift


def levels(frames):
    """Per-frame peak quantiles after normalization."""
    peaks = frames.max(axis=1)
    names = ("p1", "p25", "median", "p75", "p99")
    values = np.percentile(peaks, [1, 25, 50, 75, 99])
    return dict(frames=len(peaks), **{k: float(v) for k, v in zip(names, values)})


def gate(source, median, low, high, finite):
    reasons = []
    if not finite:
        reasons.append("non-finite chroma")
    elif not low <= median <= high:
        reasons.append("median frame peak outside the song training percentiles")
    return dict(source=source, median_frame_peak=median, passed=not reasons, reasons=reasons)


def source_check(plan, cache, data):
    """Every pin of one outside dataset's input, and its level against the training songs."""
    from acr.experiments.f_aam import inputs  # it imports `gate` and `levels` from here

    windows, metadata = inputs.load(cache, plan)
    own = windows[extra_source(plan)["name"]]
    found = inputs.level(plan, data["train"], own.songs)
    counts = dict(songs=len(own.songs), windows=len(own))
    return dict(counts, cache_metadata_sha256=metadata, level=found)


def song_check(plan, cache=None):
    """Pinned tools, F's normalization refit, finite chroma, and the last study's song cache.

    With `cache`, also the input of the study's own datasets.
    """
    check_tools(plan, read_json(Path(plan["tools"]["root"]) / "tools.json"))
    data, drift = load_songs(plan)  # stops if the refit misses F's stored scalar
    peaks = {}
    for corpus in chroma.CORPORA:
        x = np.concatenate([s["x"] for s in data["train"][corpus].values()])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite song training chroma: " + corpus)
        peaks[corpus] = levels(x)
    earlier, found = plan["earlier_song_cache"], data["cache_metadata_sha256"]
    own = source_inputs(plan, cache).items() if cache else ()
    extra = {name: source_check(view, folder, data) for name, (view, folder) in own}
    holds = all(part["level"]["passed"] for part in extra.values())
    same = {c: found[c] == earlier["metadata_sha256"][c] for c in chroma.CORPORA}
    required = earlier.get("required", False)
    holds = holds and (all(same.values()) or not required)
    return dict(
        status="pass" if holds else "stop",
        **extra,
        normalization_refit_drift=drift,
        normalization_refit_tolerance=plan["normalization"]["refit_check_tolerance"],
        songs={
            part: {c: len(data[part][c]) for c in chroma.CORPORA}
            for part in ("train", "validation")
        },
        song_training_frame_peaks=peaks,
        song_cache_metadata_sha256=found,
        same_song_cache_as=dict(
            protocol=earlier["protocol"],
            corpora=same,
            note="required" if required else "report only, not a gate",
        ),
    )


def check(plan, cache, data):
    songs = [s["x"] for c in chroma.CORPORA for s in data["train"][c].values()]
    x = np.concatenate(songs)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite song training chroma")
    low, high = np.percentile(x.max(axis=1), plan["input_check"]["percentiles"])
    result = dict(
        song_training_frame_peaks=levels(x),
        by_corpus={
            c: levels(np.concatenate([s["x"] for s in data["train"][c].values()]))
            for c in chroma.CORPORA
        },
        allowed_median=[float(low), float(high)],
        sources={},
    )
    summary = read_json(Path(cache) / "summary.json")
    for source in SOURCES:
        clips = load(cache, source, plan["normalization"])
        labelled = clips.x[clips.y > 0]
        result["sources"][source] = dict(
            **summary[source],
            frame_peaks_labelled=levels(labelled),
            frame_peaks_all_clip_frames=levels(clips.x),
            gate=gate(
                source,
                float(np.median(labelled.max(axis=1))),
                low,
                high,
                bool(np.isfinite(clips.x).all()),
            ),
            gate_on_all_clip_frames=gate(
                source, float(np.median(clips.x.max(axis=1))), low, high, True
            ),
        )
    result["status"] = (
        "pass"
        if all(
            s[g]["passed"]
            for s in result["sources"].values()
            for g in ("gate", "gate_on_all_clip_frames")
        )
        else "stop"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    scope = "training inputs only; no model, no score"
    if "auxiliary" not in plan:
        source = source_inputs(plan)
        if source and args.cache is None:
            parser.error("--cache is required for a study with its own dataset")
        result = dict(
            protocol=plan["protocol"],
            scope=scope,
            **song_check(plan, args.cache if source else None),
        )
        write_json(args.output, result)
        drift = result["normalization_refit_drift"]
        print(f"song check {result['status']}; normalization drift", drift)
        print("same song cache as", result["same_song_cache_as"])
        if result["status"] != "pass":
            raise SystemExit("Input check hit a stop condition; stop and report")
        return
    if args.cache is None:
        parser.error("--cache is required for a study with clips")
    meta = validate(args.cache, plan["inputs"]["cache_metadata_sha256"])
    if meta["auxiliary_sha256"] != section_sha256(plan["auxiliary"]):
        raise ValueError("Auxiliary cache was built from another recipe")
    data, drift = load_songs(plan)
    result = dict(
        protocol=plan["protocol"],
        scope=scope,
        normalization_refit_drift=drift,
        cache_metadata_sha256=sha256_file(args.cache / "metadata.json"),
        **check(plan, args.cache, data),
    )
    write_json(args.output, result)
    print("input check", result["status"], result["allowed_median"])
    for source, row in result["sources"].items():
        print(source, row["gate"], "windows", row["windows"], "hours", row["labelled_hours"])
    if result["status"] != "pass":
        raise SystemExit("Input check hit a stop condition; stop and report")


if __name__ == "__main__":
    main()
