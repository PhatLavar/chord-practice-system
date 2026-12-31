"""T10's locked rules as pure functions. Nothing here reads a file.

A change is candidate minus T, in points, as dict(mean, interval). Clear loss means both: the mean
is beyond the limit and the whole interval lies on the bad side of 0. A mean beyond the limit whose
interval reaches 0 is a warning.
"""

from acr.decoding import hmm
from acr.experiments.t10.protocol import Invalid

KEEP, REPLACE = "KEEP", "REPLACE"


# HMM -----------------------------------------------------------------------------------------


def calibrate_equal(count, target, spec):
    """C-equal: the smallest penalty with which the candidate changes as often as T + HMM.

    count(penalties) -> pooled changes on dev. target: T + HMM's changes there. No label enters.
    """
    found = hmm.calibrate(
        count, target, spec["grid"], spec["bisection_steps"], spec["count_tolerance"]
    )
    without = next(row["changes"] for row in found["trace"] if row["penalty"] == 0)
    found["changes_without_hmm"] = without
    if without < target and found["status"] != "matched":
        # Already calmer than T + HMM without any smoothing.
        return dict(found, status="argmax", penalty=0.0, changes=without)
    if found["status"] != "matched":
        raise Invalid(f"C-equal is unmatched ({found['status']}); no grid extension, no C-train")
    return found


def keep_hmm(with_hmm, without, spec):
    """Does the HMM stay in the candidate's system? Both arguments: points on dev."""
    change = {k: with_hmm[k] - without[k] for k in ("tetrads", "seg", "boundary_f1")}
    checks = {k: change[k] >= -spec[k + "_fall"] for k in change}
    return dict(keep=all(checks.values()), checks=checks, change=change)


# Decision ------------------------------------------------------------------------------------


def gain(change, minimum):
    return change["mean"] >= minimum and change["interval"][0] > 0


def loss(change, limit, rises=False):
    """(clear loss, warning). rises: a higher value is the bad side."""
    low, high = change["interval"]
    if rises:
        beyond, certain = change["mean"] > limit, low > 0
    else:
        beyond, certain = change["mean"] < -limit, high < 0
    return beyond and certain, beyond and not certain


def show(change):
    low, high = change["interval"]
    return f"{change['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"


def judge(changes, rule, guards=None, guard_changes=None):
    """R1 to R4 on one set of songs, and the dev gate's two guards when they are given."""
    rows, reasons, warnings = {}, [], []
    for name in ("R1", "R2"):
        metric, minimum = rule[name]["metric"], rule[name]["minimum"]
        holds = gain(changes[metric], minimum)
        rows[name] = dict(holds=holds)
        if not holds:
            need = f"needs {minimum:+g} and an interval above 0"
            reasons.append(f"{name}: {metric} {show(changes[metric])}, {need}")
    limits = [(name, rule[name], changes) for name in ("R3", "R4")]
    if guards is not None:
        limits.append(("guards", guards, guard_changes))
    for name, limited, found in limits:
        rows[name] = dict(holds=True, metrics={})
        for metric, limit in limited.items():
            clear, warned = loss(found[metric], limit, metric in rule["rises"])
            rows[name]["metrics"][metric] = "clear loss" if clear else "warning" if warned else "ok"
            rows[name]["holds"] = rows[name]["holds"] and not clear
            text = f"{name}: {metric} {show(found[metric])}, limit {limit:g}"
            if clear:
                reasons.append(text)
            if warned:
                warnings.append(text + ", but the interval reaches 0")
    passed = all(row["holds"] for row in rows.values())
    return dict(passed=passed, rules=rows, reasons=reasons, warnings=warnings)


def outcome(dev, sealed=None):
    """Section 7 for a valid study. dev, sealed: `judge`; sealed is None when it stayed closed."""
    if not dev["passed"]:
        if sealed is not None:
            raise AssertionError("The sealed songs may not be scored after a failed dev gate")
        return dict(verdict=KEEP, stage="dev gate", reasons=dev["reasons"], pending=[])
    if sealed is None:
        raise AssertionError("A passed dev gate needs the sealed songs for a verdict")
    if not sealed["passed"]:
        return dict(verdict=KEEP, stage="sealed songs", reasons=sealed["reasons"], pending=[])
    pending = ["independent verification", "PhatLavar's final yes"]
    return dict(verdict=REPLACE, stage="sealed songs", reasons=[], pending=pending)
