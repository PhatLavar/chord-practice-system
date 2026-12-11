"""Safe ZIP reading: member-name checks, CRC checks, pinned manifests and safe extraction."""

import json
from pathlib import Path, PurePosixPath
import zipfile

from acr.common.hashing import sha256_bytes, sha256_file


def check_names(names, root=None):
    """Reject duplicate, absolute, parent-relative or backslash names, and foreign roots."""
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive members")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("Unsafe archive member: " + name)
        if root is not None and not name.startswith(root):
            raise ValueError("Unexpected archive member outside " + root + ": " + name)


def check_crc(archive):
    if archive.testzip() is not None:
        raise ValueError("Corrupt archive member (CRC mismatch)")


def safe_members(archive):
    """Single top-level root of a safe, CRC-clean archive, returned as 'root/'."""
    names = archive.namelist()
    check_names(names)
    roots = {name.split("/")[0] for name in names}
    if len(roots) != 1:
        raise ValueError("Expected exactly one archive root")
    check_crc(archive)
    return next(iter(roots)) + "/"


def extract(archive, destination, root):
    """Write every member under `root/` to `destination`, stripping the root folder."""
    destination = Path(destination)
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or path.parts[0] != root:
            raise ValueError("Unsafe archive member: " + name)
        if name.endswith("/"):
            continue
        target = destination.joinpath(*path.parts[1:])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
    return destination


class ManifestArchive:
    """Read members of one sha-pinned exported ZIP, each checked against its manifest."""

    def __init__(self, path, root, expected_sha256, manifest="export_manifest.json"):
        if sha256_file(path) != expected_sha256:
            raise ValueError("Archive differs from its verification record: " + str(path))
        self.zip = zipfile.ZipFile(path)
        if safe_members(self.zip) != root:
            raise ValueError("Unexpected archive root: " + str(path))
        self.root = root
        self.manifest = json.loads(self.zip.read(root + manifest))
        self.consumed = {}

    def raw(self, name):
        content = self.zip.read(self.root + name)
        if sha256_bytes(content) != self.manifest[name]:
            raise ValueError("Consumed export member changed: " + name)
        self.consumed[name] = self.manifest[name]
        return content

    def json(self, name):
        return json.loads(self.raw(name))

    def names(self, prefix, suffix):
        return {
            n.removeprefix(prefix).removesuffix(suffix)
            for n in self.manifest
            if n.startswith(prefix) and n.endswith(suffix)
        }


class MemberSource:
    """Members below one root of a safe ZIP or of an expanded directory; never extracts."""

    def __init__(self, path, root):
        self.path, self.archive, self.archive_sha256 = Path(path), None, None
        self.root = root.rstrip("/") + "/"
        if self.path.is_file():
            self.archive_sha256 = sha256_file(self.path)
            self.archive = zipfile.ZipFile(self.path)
            try:
                check_names(self.archive.namelist(), self.root)
                check_crc(self.archive)
            except Exception:
                self.archive.close()
                raise
        elif self.path.is_dir():
            if (self.path / self.root).is_dir():
                self.path = self.path / self.root
        else:
            raise FileNotFoundError(path)

    def read(self, relative):
        if self.archive:
            return self.archive.read(self.root + relative)
        return (self.path / relative).read_bytes()

    def close(self):
        if self.archive:
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
