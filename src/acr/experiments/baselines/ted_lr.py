"""Match full-corpus SWD LR comparisons to a verified or fresh control."""

import copy
import math

RUNTIME = ("torch", "numpy", "mir_eval", "python", "device")


def validate_configs(candidate, control):
    expected = copy.deepcopy(control)
    if expected["training"]["learning_rate"] != 1e-5:
        raise ValueError("Expected original LR 1e-5 control")
    expected["training"]["learning_rate"] = 3e-5
    if candidate != expected:
        raise ValueError("Full-corpus candidate may change only learning_rate to 3e-5")


def control_checks(control, current_identity, initial_state):
    """New experiment-only modules may be added; every baseline source must still match."""
    previous = control["identity"]
    sources = current_identity["source_sha256_lf"]
    return dict(
        runtime_matches=all(previous[k] == current_identity[k] for k in RUNTIME),
        cache_metadata_matches=previous["cache_metadata_sha256"]
        == current_identity["cache_metadata_sha256"],
        baseline_source_matches=all(
            sources.get(p) == h for p, h in previous["source_sha256_lf"].items()
        ),
        effective_policy_matches=previous["effective"] == current_identity["effective"],
        full_cuda_run=current_identity["smoke"] is False
        and current_identity["device"]["type"] == "cuda",
        initial_weights_match=control["initial_state_sha256"] == initial_state,
    )


def compare(control, candidate_run, candidate_metrics, fresh_control=None):
    cfg = candidate_run["identity"]["config"]
    validate_configs(cfg, control["identity"]["config"])
    checks = control_checks(
        control, candidate_run["identity"], candidate_run["initial_state_sha256"]
    )
    if not checks["full_cuda_run"]:
        raise ValueError("Comparison requires full CUDA runs, not smoke results")
    if fresh_control is None:
        if not all(checks.values()):
            raise ValueError("Historical control is unmatched; a fresh paired control is required")
        chosen = control
        mode = "verified_historical_control"
    else:
        if fresh_control["status"] != "complete" or fresh_control["kind"] != "train":
            raise ValueError("Fresh control training must be complete")
        expected = copy.deepcopy(candidate_run["identity"])
        expected["config"] = control["identity"]["config"]
        if (
            fresh_control["identity"] != expected
            or fresh_control["initial_state_sha256"] != candidate_run["initial_state_sha256"]
        ):
            raise ValueError(
                "Fresh control differs in source, data, runtime, policy or initialization"
            )
        chosen = fresh_control
        mode = "fresh_paired_control"
    if candidate_run["status"] != "complete" or candidate_run["kind"] != "train":
        raise ValueError("Candidate training must be complete")
    previous = chosen["metrics"]
    for key, expected in (("validation_recordings", 10), ("validation_crops", 66)):
        if candidate_metrics[key] != expected or previous[key] != expected:
            raise ValueError("Full validation audio coverage changed")
    if candidate_metrics["validation_ce_coverage"]["crops"] != 64:
        raise ValueError("Validation CE target coverage changed")
    for key in ("crops", "audio_crops", "seconds", "audio_seconds"):
        if not math.isclose(
            candidate_metrics["validation_ce_coverage"][key],
            previous["validation_ce_coverage"][key],
            abs_tol=1e-8,
            rel_tol=0,
        ):
            raise ValueError("Validation CE coverage differs between arms")
    deltas = {}
    for metric, values in previous["metrics"].items():
        actual = candidate_metrics["metrics"][metric]
        for key in ("eligible_seconds", "excluded_seconds"):
            if not math.isclose(actual[key], values[key], abs_tol=1e-8, rel_tol=0):
                raise ValueError("Raw-reference scoring denominator changed")
        deltas[metric] = 100 * (actual["score"] - values["score"])
    return dict(
        control_mode=mode,
        historical_control_checks=checks,
        control_metrics=previous,
        candidate_metrics=candidate_metrics,
        candidate_minus_control_percentage_points=deltas,
        control_initial_state_sha256=chosen["initial_state_sha256"],
        candidate_initial_state_sha256=candidate_run["initial_state_sha256"],
        scope="One matched-seed development LR comparison. CE selects each checkpoint; no metric-based reselection, seed stability or teacher qualification claim.",
    )
