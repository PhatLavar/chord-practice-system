"""AUX-AUDIT-v2.2: carried checks, K3, the decision (section 6) and the smoke mode."""

from pathlib import Path
import time

import numpy as np

from acr.common.hashing import lf_sha256, sha256_file
from acr.common.io import read_json, write_json
from acr.experiments.auxaudit import pitch_check as base
from acr.experiments.auxaudit import v2_pitch, v22_secd, v22_validation
from acr.experiments.auxaudit.common import CHECKS
from acr.experiments.auxaudit.v2_audit import pool_map, refuse_overwrite
from acr.experiments.auxaudit.v2_decide import pitch_outcome
from acr.experiments.auxaudit.v22_validation import PROTOCOL, begin, inherited, root

CARRIED = ("A0", "A1", "A2", "A3", "A4", "A6", "A7")
ADMIT = "ADMIT-WITH-MASK (candidate, train side only, after the result-verifier)"
REJECT = "REJECT"
INCONCLUSIVE = "INCONCLUSIVE (not admitted; SECD is closed unless there is a new reason)"
NOT_RUN = "INCONCLUSIVE (the tuning measurement failed its validation; SECD was not run)"


def decide(validated, a5=None, a8=None):
    """Section 6. `validated`: V1 and V2 both hold; `a5`: pass/fail; `a8`: a8_outcome value."""
    if not validated:
        return NOT_RUN
    if a5 == "fail":
        return REJECT
    if a5 != "pass" or a8 not in ("pass", "fail", "inconclusive"):
        raise ValueError(f"Cannot decide from A5 {a5!r} and A8 {a8!r}")
    return {"pass": ADMIT, "fail": REJECT, "inconclusive": INCONCLUSIVE}[a8]


def development_included(record, gates):
    """Development clips join only when P1 and both halves reach 80% at the chosen cap."""
    halves = [record["P4"][half]["win_share"] for half in v22_secd.HALVES]
    return record["P1"]["win_share"] >= gates["P1_min_win_share"] and all(
        share >= gates["P4_min_win_share_each_half"] for share in halves
    )


def carried_checks(cfg):
    """A0-A4, A6 and A7 from the pinned v2 decision; any that is not a pass stops v2.2."""
    status = read_json(cfg["receipts"]["checks"]["path"])["status"]
    wrong = {c: status[c] for c in CARRIED if status[c] != "pass"}
    if wrong:
        raise ValueError(f"Carried checks are not all pass: {wrong}")
    return {c: status[c] for c in CARRIED}


def k3_carries(cfg):
    """[] when the v2 K3 may be carried, otherwise the reasons why it must be rerun."""
    run = read_json(cfg["receipts"]["k3"]["path"])["run"]
    now, reasons = base.environment(), []
    if run["libraries"] != now["libraries"]:
        reasons.append("library versions differ")
    for path, sha in cfg["k3_scoring_code"].items():
        if lf_sha256(path) != sha:
            reasons.append("scoring code differs: " + path)
    return reasons


def k3_record(cfg):
    """(K3 result, where it comes from)."""
    reasons = k3_carries(cfg)
    if not reasons:
        path = cfg["receipts"]["k3"]["path"]
        return read_json(path)["K3"], "carried by hash from " + path
    path = root(cfg) / "k3.json"
    if not path.exists():
        raise FileNotFoundError("K3 cannot be carried, run v22-k3: " + "; ".join(reasons))
    return read_json(path)["K3"], "rerun: " + "; ".join(reasons)


def k3_stage(cfg):
    """Rerun K3; only when it cannot be carried."""
    out = root(cfg) / "k3.json"
    refuse_overwrite([out])
    provenance = begin(cfg)
    reasons = k3_carries(cfg)
    if not reasons:
        raise ValueError("K3 is carried from v2: same scoring code and library versions")
    v2, started, workers = inherited(cfg), time.perf_counter(), cfg["workers"]["k3"]
    segments, files = v2_pitch.k3_inputs(v2)
    base.deduplicate(segments, base.hash_files(files))
    groups = base.by_file(segments)
    tasks = [v2_pitch.halves_task(n, files[n], group, False) for n, group in groups.items()]
    results = base.execute(v2_pitch.work, tasks, workers, "K3")
    result = v2_pitch.evaluate_k3(v2, segments, {name: v for name, v, _ in results})
    run = v22_validation.finish(cfg, provenance, started, workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, dict(protocol=PROTOCOL, reasons=reasons, K3=result, run=run))
    return dict(written=out.as_posix())


def decide_stage(cfg):
    out = root(cfg)
    path = out / "checks.json"
    refuse_overwrite([path])
    provenance = begin(cfg)
    status = dict(dict.fromkeys(CHECKS, "not run"), **carried_checks(cfg))
    validation = v22_validation.validation_results(cfg)
    record = dict(protocol=PROTOCOL, dataset="secd", validation=validation)
    if not all(validation.values()):
        decision = decide(False)
    else:
        choice, development = v22_secd.read_choice(cfg)
        if not (out / "timing.json").exists():
            raise FileNotFoundError("Run the confirmation stage first")
        status["A5"] = read_json(out / "timing.json")["status"]
        record["cap_seconds"] = choice["cap_seconds"]
        if status["A5"] == "pass":
            k3, record["K3_source"] = k3_record(cfg)
            status["A8"] = pitch_outcome(read_json(out / "pitch_check.json"), k3)
        decision = decide(True, status["A5"], status["A8"])
        if decision == ADMIT:
            included = development_included(development, inherited(cfg)["gates"])
            record["development_clips_included"] = included
            record["mask"] = (
                "v2 L1-L4 and S1-S6 with the v2.2 cap and note-based S5: only clips with an "
                "empty rule in clips.csv, only their kept frames; everything else is X, never N"
                + ("" if included else "; clips whose part is development are X as well")
            )
            record["allowed_use"] = "train side only, never for scoring F"
    skip = ("checks.json", "setup-verification.json")
    files = [p for p in sorted(out.iterdir()) if p.is_file() and p.name not in skip]
    record.update(
        status=status,
        mechanical_decision=decision,
        carried_from_v2=list(CARRIED),
        v2_result="unchanged: INCONCLUSIVE under v2 stays on record",
        receipts={p.as_posix(): sha256_file(p) for p in files},
        run=provenance,
    )
    write_json(path, record)
    return dict(decision=decision, written=path.as_posix())


# Smoke


_warm = []


def _seconds(function, task):
    started = time.perf_counter()
    result = function(task)
    return time.perf_counter() - started, result


def smoke_task(task):
    """Seconds and shapes of one task; every estimate and vector is dropped here."""
    kind, item = task
    if kind not in _warm:
        _warm.append(kind)
        smoke_task(task)  # compile and fill caches once per worker, untimed
    if kind in ("jazznet", "strings"):
        function = getattr(v22_validation, "measure_" + kind)
        return kind, dict(one=_seconds(function, item)[0]), []
    seconds = {}
    seconds["hash"], _ = _seconds(sha256_file, item["source"])
    seconds["caps"], _ = _seconds(v22_secd.measure_clip, dict(item, levels=False))
    seconds["A5"], result = _seconds(
        v22_secd.measure_clip, dict(item, caps=[None, item["caps"][1]], levels=True)
    )
    span = result[0][0]
    if span is None:
        return kind, seconds, []
    place = dict(span, type="chord-clip")
    halves = v2_pitch.halves_task("s", item["source"], [place], True)
    seconds["pitch"], (_, vectors, _) = _seconds(v22_secd.pitch_work, halves)
    shift = base.make_task("s", item["source"], [place], 1)
    seconds["K1"], _ = _seconds(v22_secd.pitch_work, shift)
    detune = dict(halves, spans=[(span["start"], span["end"])], cents=20, notes=item["notes"])
    seconds["K4"], _ = _seconds(v22_secd.pitch_work, detune)
    return kind, seconds, [None if v is None else v.shape for v, _ in vectors]


def smoke(cfg, count=60):
    """Times and shapes only, 6 workers. The strings part uses a seed other than the locked one."""
    v2, workers, caps = inherited(cfg), cfg["workers"], cfg["cap"]["candidates_seconds"]
    setup, clips = _seconds(v22_secd.load_clips, cfg)
    setup_jazznet, (jazz, files) = _seconds(v22_validation.jazznet_clips, cfg)
    spec = cfg["validation"]
    other = dict(cfg, validation=dict(spec, seed=spec["seed"] + 1000, clips=count))
    jobs = [("secd", t) for t in v22_secd.span_tasks(clips, caps, False)[:: len(clips) // count]]
    for p in v22_validation.jazznet_plan(other, jazz):
        source, sha = files[p["clip"]]
        jobs.append(("jazznet", dict(p, source=source, sha256_16=sha)))
    notes = {c["clip"]: c["notes"] for c in clips}
    jobs += [("strings", p) for p in v22_validation.strings_plan(other, notes)]
    results = pool_map(smoke_task, jobs, 6, "smoke")
    mean, shapes = {}, set()
    for kind in ("secd", "jazznet", "strings"):
        rows = [s for k, s, _ in results if k == kind]
        steps = {step for row in rows for step in row}
        mean[kind] = {s: float(np.mean([r[s] for r in rows if s in r])) for s in sorted(steps)}
    for _, _, found in results:
        shapes.update(str(shape) for shape in found)
    one, parts = mean["secd"], [c["part"] for c in clips]
    development, confirmation = (parts.count(p) for p in ("development", "confirmation"))
    controls = v2["controls"]
    pool = workers["secd"]
    total = dict(
        jazznet=setup_jazznet + spec["clips"] * mean["jazznet"]["one"] / workers["jazznet"],
        strings=setup + spec["clips"] * mean["strings"]["one"] / workers["strings"],
        development=setup + development * (one["caps"] + len(caps) * one["pitch"]) / pool,
        confirmation=2 * setup
        + (
            len(v22_secd.Secd(v2).files) * one["hash"]
            + len(clips) * one["A5"]
            + confirmation * one["pitch"]
            + controls["K1_files"] * one["K1"]
            + controls["K4_files"] * one["K4"]
        )
        / pool,
    )
    minutes = {name: round(seconds / 60, 1) for name, seconds in total.items()}
    return dict(
        note="time and shapes only; no estimate, accuracy or score was kept or printed",
        clips_after_whole_clip_rules=dict(development=development, confirmation=confirmation),
        smoke_items=len(jobs),
        setup_seconds=dict(secd=round(setup, 1), jazznet=round(setup_jazznet, 1)),
        mean_seconds={k: {s: round(v, 4) for s, v in m.items()} for k, m in mean.items()},
        vector_shapes=sorted(shapes),
        extrapolated_minutes=minutes,
        cap_minutes=cfg["cap_minutes"],
        within_cap=max(minutes.values()) <= cfg["cap_minutes"],
        k3_must_be_rerun_because=k3_carries(cfg),
        environment=base.environment(),
    )
