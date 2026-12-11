"""Compare a local cache or run against a pinned identity and artifact hashes."""

from pathlib import Path

from acr.common.hashing import lf_sha256, sha256_file


def identity_matches(local, pinned, keys):
    """Per-key equality of two identity dictionaries."""
    return {key: local[key] == pinned[key] for key in keys}


def equal_except(local, pinned, ignored):
    """Dictionary equality after dropping the `ignored` keys from both sides."""
    return {k: v for k, v in local.items() if k not in ignored} == {
        k: v for k, v in pinned.items() if k not in ignored
    }


def lf_matches(folder, names, artifact_sha256):
    """Per-file equality of line-ending-normalized hashes (text artifacts)."""
    folder = Path(folder)
    return {name: lf_sha256(folder / name) == artifact_sha256[name] for name in names}


def byte_mismatches(folder, names, artifact_sha256):
    """Names whose raw byte hash differs from the pin, in the given order."""
    folder = Path(folder)
    return [name for name in names if sha256_file(folder / name) != artifact_sha256[name]]


def sealed(folder, artifact_sha256):
    """True when every file listed in a metadata record still has its recorded hash."""
    folder = Path(folder)
    return all(sha256_file(folder / name) == pin for name, pin in artifact_sha256.items())
