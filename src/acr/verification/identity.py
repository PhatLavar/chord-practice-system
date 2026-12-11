"""Compare a local cache or run against a pinned identity and artifact hashes."""

from pathlib import Path
import subprocess

from acr.common.hashing import lf_sha256, sha256_bytes, sha256_file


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


def revision_commit(revision):
    """Full commit hash of a local tag/branch/commit."""
    return subprocess.run(
        ["git", "rev-parse", revision + "^{commit}"], check=True, capture_output=True, text=True
    ).stdout.strip()


def revision_sources_lf(revision, folder="src/acr", suffix=".py"):
    """Line-ending-normalized hashes of tracked `folder/**suffix` files at a git revision.

    Keys are POSIX paths as recorded by run identities (`source_sha256_lf`).
    """
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", revision + "^{commit}", "--", folder],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    result = {}
    for name in sorted(n for n in names if n.endswith(suffix)):
        blob = subprocess.run(
            ["git", "show", f"{revision}:{name}"], check=True, capture_output=True
        ).stdout
        result[name] = sha256_bytes(blob.replace(b"\r\n", b"\n"))
    return result
