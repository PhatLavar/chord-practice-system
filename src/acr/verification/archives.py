"""Integrity of returned result archives and the checkpoints they select.

Archive bytes are pinned by a verification record; members are checked against the archive's
own export manifest by `acr.common.archives.ManifestArchive`.
"""

from pathlib import Path

from acr.common.archives import ManifestArchive
from acr.common.hashing import sha256_bytes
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


def manifest_mismatches(archive):
    """Every member of a `ManifestArchive` against its own export manifest.

    Returns sorted lists: `unlisted` (present, not in the manifest), `missing` (listed, absent)
    and `changed` (bytes differ from the manifest hash). All empty means the archive is intact.
    """
    present = {
        name.removeprefix(archive.root) for name in archive.zip.namelist() if not name.endswith("/")
    } - {"export_manifest.json"}
    listed = set(archive.manifest)
    changed = [
        name
        for name in sorted(present & listed)
        if sha256_bytes(archive.zip.read(archive.root + name)) != archive.manifest[name]
    ]
    return dict(
        unlisted=sorted(present - listed), missing=sorted(listed - present), changed=changed
    )


def stage_inventory(archive, prefix, record, dropped=(".pt",)):
    """Exported members of one completed stage folder against its `run.json` artifact hashes.

    `record["artifact_sha256"]` lists every file the stage wrote except run.json; files ending in
    `dropped` are exported elsewhere (checkpoint ZIP). Returns sorted `missing`, `unexpected`
    and `changed` member names relative to `prefix`.
    """
    exported = {n.removeprefix(prefix) for n in archive.manifest if n.startswith(prefix)}
    expected = {n for n in record["artifact_sha256"] if not n.endswith(dropped)} | {"run.json"}
    changed = [
        n
        for n in sorted(expected & exported - {"run.json"})
        if archive.manifest[prefix + n] != record["artifact_sha256"][n]
    ]
    return dict(
        missing=sorted(expected - exported), unexpected=sorted(exported - expected), changed=changed
    )
