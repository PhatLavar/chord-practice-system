"""The 111 sealed songs: closed until the dev gate has passed and the ledger is written, once.

Two locks. The process guard refuses every file open below the sealed folder: before the dev gate
even for hashing, before the ledger for anything but hashing. `SealedSongs` itself refuses to give a
path without the same two conditions. The ledger is created exclusively, so a second opening of the
same run identity is refused, also after a crash.
"""

import os
from pathlib import Path

from acr.common.io import read_json
from acr.experiments.s2a import heldout
from acr.experiments.t01 import guard


class SealedGuard(heldout.AccessGuard):
    """S2a's guard with one more lock in front: the dev gate."""

    def __init__(self, forbidden, folder):
        super().__init__(forbidden, folder)
        self.gate_passed = False

    def check(self, path, frame):
        if not self.gate_passed and self.key(path).startswith(self.test_cache):
            self.refused.append(os.fsdecode(path))
            raise PermissionError("Sealed song opened before the dev gate: " + os.fsdecode(path))
        super().check(path, frame)

    def pass_gate(self, gate):
        if gate["passed"] is not True:
            raise PermissionError("The dev gate did not pass; the sealed songs stay closed")
        self.gate_passed = True

    def report(self):
        return dict(super().report(), gate_passed=self.gate_passed)


def preflight(plan):
    """Refuse a full run after an earlier opening or an earlier finished analysis."""
    ledger = Path(plan["test_guard"]["ledger"])
    if ledger.exists():
        raise guard.TestAlreadyOpened(
            "The sealed songs were already opened for this run identity: " + ledger.as_posix()
        )
    if Path(plan["outputs"]["analysis"]).exists():
        raise FileExistsError("Preserve the earlier analysis: " + plan["outputs"]["analysis"])


class SealedSongs:
    def __init__(self, plan, access):
        self.plan, self.access, self.ids = plan, access, None

    def check_bytes(self, checks):
        """Hash every sealed file against T1's committed receipt. Nothing is parsed."""
        if not self.access.gate_passed:
            raise PermissionError("The sealed songs stay closed: the dev gate has not passed")
        self.ids = heldout.check_test_cache(self.plan, checks)
        return self.ids

    def open(self, record):
        """Write the ledger, then give (cache folder, references)."""
        if self.ids is None or not self.access.gate_passed:
            raise PermissionError("The sealed songs stay closed: gate or byte check is missing")
        guard.open_test(self.plan, dict(record, test_recordings=self.ids))
        self.access.ledger_written = True
        folder = Path(self.plan["sources"]["test_cache"])
        references = read_json(folder / "references.json")
        if sorted(references) != self.ids:
            raise ValueError("The sealed references differ from the 111 representatives")
        return folder, references
