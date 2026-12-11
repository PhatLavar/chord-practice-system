"""One-shot guard for the Billboard test split.

The ledger is created exclusively before the first test label is read. Its existence, the test
cache or a non-fresh output folder make a full run refuse to start, so the test is scored at most
once per run identity.
"""

import hashlib
import json
from pathlib import Path


class TestAlreadyOpened(RuntimeError):
    pass


def preflight(plan, output):
    """Refuse a full run when any trace of an earlier test opening or result exists."""
    output = Path(output)
    ledger = Path(plan["test_guard"]["ledger"])
    cache = Path(plan["data"]["billboard"]["test_cache"])
    if output.exists():
        raise FileExistsError("Preserve previous analyses; choose a fresh output path")
    if ledger.exists():
        raise TestAlreadyOpened(
            "The Billboard test was already opened for this run identity: " + ledger.as_posix()
        )
    if cache.exists():
        raise TestAlreadyOpened(
            "A Billboard test cache already exists; the test may have been opened: "
            + cache.as_posix()
        )


def before_test(smoke, validity_only, unmatched, valid, elapsed_seconds, cap_hours):
    """Status that ends the run before the test, or "open_test" when the test may be opened.

    Smoke and validity-only runs never open the test, whatever V says.
    """
    if unmatched:
        return "STOP_calibration_unmatched"
    if not valid:
        return "smoke" if smoke else "INVALID"
    if smoke:
        return "smoke"
    if validity_only:
        return "validity_only_passed"
    if elapsed_seconds > 3600 * cap_hours:
        return "STOP_budget_exceeded"
    return "open_test"


def parameters_sha256(parameters):
    """Hash of the frozen decoding parameters (canonical JSON)."""
    text = json.dumps(parameters, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def open_test(plan, record):
    """Create the ledger exclusively; fails if it exists. Call before reading any test label."""
    ledger = Path(plan["test_guard"]["ledger"])
    ledger.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ledger.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    except FileExistsError as error:
        raise TestAlreadyOpened("The Billboard test ledger already exists") from error
    return ledger
