"""SHA-256 helpers for files, line-ending-normalized sources and model states."""

import hashlib
from pathlib import Path


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lf_sha256(path):
    """Hash with CRLF folded to LF, so Windows and Kaggle checkouts agree."""
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def state_sha256(state):
    """Ordered parameter names and raw CPU bytes of a torch state dict."""
    result = hashlib.sha256()
    for name, tensor in state.items():
        result.update(name.encode("utf-8"))
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()
