"""A0/A1: publisher checksums, archive integrity and safe unpacking of untrusted downloads."""

import hashlib
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


def file_digests(path):
    """MD5 (publisher comparison) and SHA-256 (local identity) in one pass."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def unsafe_reason(name, kind="file"):
    """Why one archive member is refused, or None when it is a plain relative file/dir."""
    if kind not in ("file", "dir"):
        return "non-regular member (" + kind + ")"
    if not name or "\\" in name or ":" in name.split("/")[0]:
        return "backslash, drive or empty name"
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        return "absolute or parent-relative path"
    return None


def members(path):
    """(name, kind, size) for every member of a ZIP or tar(.gz) archive, without extracting."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            result = []
            for info in archive.infolist():
                mode = info.external_attr >> 16
                if (mode & 0o170000) == 0o120000:
                    kind = "symlink"
                elif info.is_dir():
                    kind = "dir"
                else:
                    kind = "file"
                result.append((info.filename, kind, info.file_size))
            return result
    with tarfile.open(path) as archive:
        result = []
        for info in archive.getmembers():
            if info.isfile():
                kind = "file"
            elif info.isdir():
                kind = "dir"
            elif info.issym() or info.islnk():
                kind = "symlink"
            else:
                kind = "special"
            result.append((info.name, kind, info.size))
        return result


def integrity(path):
    """Full read of every member: ZIP CRC test or complete tar stream decode."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
        return dict(kind="zip", ok=bad is None, first_bad_member=bad)
    with tarfile.open(path) as archive:
        for info in archive:
            if info.isfile():
                stream = archive.extractfile(info)
                while stream.read(1 << 20):
                    pass
    return dict(kind="tar", ok=True, first_bad_member=None)


def safe_unpack(path, destination, skip=lambda name: False):
    """Unpack into a new empty directory; refuse the whole archive on any unsafe member.

    Every member is checked; files for which `skip(name)` is true are then left out.
    """
    path, destination = Path(path), Path(destination)
    listing = members(path)
    refused = [(n, unsafe_reason(n, k)) for n, k, _ in listing if unsafe_reason(n, k)]
    if refused:
        raise ValueError(f"Unsafe archive {path.name}: {refused[:5]}")
    names = [n.rstrip("/") for n, _, _ in listing]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive members: " + path.name)
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    count = 0
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir() or skip(info.filename):
                    continue
                target = _target(root, info.filename)
                target.write_bytes(archive.read(info))
                count += 1
    else:
        with tarfile.open(path) as archive:
            for info in archive:
                if not info.isfile() or skip(info.name):
                    continue
                target = _target(root, info.name)
                with archive.extractfile(info) as source, target.open("xb") as stream:
                    while block := source.read(1 << 20):
                        stream.write(block)
                count += 1
    return dict(files=count, members=len(listing), refused=0)


def _target(root, name):
    target = (root / name).resolve()
    if root not in target.parents:
        raise ValueError("Member escapes the destination: " + name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError("Member written twice: " + name)
    return target
