"""Integrity of returned result archives and the checkpoints they select.

Archive bytes are pinned by a verification record; members are checked against the archive's
own export manifest by `acr.common.archives.ManifestArchive`.
"""

from pathlib import Path

from acr.common.archives import ManifestArchive
from acr.common.io import read_json


def passed_records(paths_and_statuses):
    """Read verification records; every record must carry its accepted status.

    `paths_and_statuses` is a sequence of (path, accepted_status) pairs. Returns the records in
    the same order.
    """
    records = [read_json(Path(path)) for path, _ in paths_and_statuses]
    if any(
        record["status"] != status
        for record, (_, status) in zip(records, paths_and_statuses, strict=True)
    ):
        raise ValueError("Source verification has not passed")
    return records


def pinned_archive(path, root, record):
    """Open a result ZIP whose bytes must equal the `results_sha256` of its verification."""
    return ManifestArchive(path, root, record["results_sha256"])


def selected_checkpoint(archive, prefix, pin, name):
    """Check that a completed run selected exactly the pinned checkpoint; return its metrics.

    `pin` carries `state_sha256` and `update` (or `selected_update`) from the verification.
    """
    metrics = archive.json(prefix + "metrics.json")
    run = archive.json(prefix + "run.json")
    update = pin.get("update", pin.get("selected_update"))
    if (
        run["status"] != "complete"
        or metrics["selected_state_sha256"] != pin["state_sha256"]
        or metrics["selected_update"] != update
    ):
        raise ValueError("Selected checkpoint differs from verification: " + name)
    return metrics
