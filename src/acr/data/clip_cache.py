"""Labelled one-chord clips and short progressions as 108-frame training windows (F-AUX-v1).

Masks live on the audit's RMS grid (hop 512 at the native rate) and are read at the chroma frame
times. Joining works on already extracted chroma. Unlabelled frames are -100, never N.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from acr.common.hashing import sha256_file
from acr.common.io import read_json
from acr.data.auxaudit.signal import HOP

FRAMES = 108
FRAME_SECONDS = 2 * 2048 / 44100
IGNORE = -100


def frame_times(count):
    """Start times of `count` stride-2 chroma frames."""
    return np.arange(count) * FRAME_SECONDS


def label_frames(times, segments, keep, rate):
    """Project chord id per chroma frame.

    segments: (start_s, end_s, id), half open. keep: audit mask, frame i covers
    [i, i + 1) hops of 512 native samples. Everything else is -100.
    """
    times = np.asarray(times, dtype=np.float64)
    hop = np.floor(times * rate / HOP + 1e-9).astype(int)
    loud = np.zeros(len(times), dtype=bool)
    inside = hop < len(keep)
    loud[inside] = np.asarray(keep, dtype=bool)[hop[inside]]
    y = np.full(len(times), IGNORE, dtype=np.int64)
    for start, end, label in segments:
        if not 1 <= label <= 168:
            raise ValueError("Auxiliary clips carry only the 168 chord classes, never N")
        y[(times >= start) & (times < end) & loud] = label
    return y


def mask_empty_input(x, y):
    """F-AUX-v1.0.1: a frame whose 24 raw chroma values are all exactly 0 gets no label.

    x is the chroma before normalization. Returns (new labels, labelled frames masked).
    """
    empty = (np.asarray(x) == 0).all(axis=1)
    result = np.where(empty, IGNORE, y).astype(np.int64)
    return result, int((empty & (y >= 0)).sum())


def resolve_duplicates(audio, labels, conflicts=()):
    """Same audio with different labels: drop every clip. Same audio and labels: keep one.

    audio: clip -> audio hash. labels: clip -> comparable label record. conflicts: pinned groups
    that are dropped whole. Returns (kept clips sorted, dropped as conflict, dropped as copy).
    """
    listed = {name for group in conflicts for name in group}
    groups = {}
    for name in sorted(audio):
        groups.setdefault(audio[name], []).append(name)
    kept, conflict, copies = [], [], []
    for names in groups.values():
        if any(n in listed for n in names) or len({repr(labels[n]) for n in names}) > 1:
            conflict += names
        else:
            kept.append(names[0])
            copies += names[1:]
    return sorted(kept), sorted(conflict), sorted(copies)


def pack(lengths, seed, size=FRAMES):
    """Seeded order, then join whole clips until the next one no longer fits.

    Returns windows as lists of clip indices; every clip appears exactly once.
    """
    if any(not 0 < n <= size for n in lengths):
        raise ValueError("Every joined clip must fit one window")
    windows, used = [], size + 1
    for index in np.random.default_rng(seed).permutation(len(lengths)).tolist():
        if used + lengths[index] > size:
            windows.append([])
            used = 0
        windows[-1].append(index)
        used += lengths[index]
    return windows


class ClipWindows:
    """Fixed windows of one source: joined clips, zero input and -100 after the last clip."""

    def __init__(self, x, y, offsets, windows, normalization=None):
        if len(x) != len(y) or x.shape[1:] != (24,) or offsets[0] != 0 or offsets[-1] != len(y):
            raise ValueError("Invalid clip cache arrays")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite clip chroma")
        if normalization is not None:
            x = ((x - normalization["mean"]) / normalization["std"]).astype(np.float32)
        self.x, self.y, self.offsets, self.windows = x, y, offsets, windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        x = np.zeros((24, FRAMES), dtype=np.float32)
        y = np.full(FRAMES, IGNORE, dtype=np.int64)
        position = 0
        for clip in self.windows[index]:
            lo, hi = self.offsets[clip], self.offsets[clip + 1]
            stop = position + hi - lo
            x[:, position:stop] = self.x[lo:hi].T
            y[position:stop] = self.y[lo:hi]
            position = stop
        return torch.from_numpy(x), torch.from_numpy(y)


def validate(folder, expected_sha256=None):
    """Metadata after checking every artifact hash and the file inventory."""
    folder = Path(folder)
    if expected_sha256 and sha256_file(folder / "metadata.json") != expected_sha256:
        raise ValueError("Auxiliary cache metadata differs from its pin")
    meta = read_json(folder / "metadata.json")
    if meta["status"] != "complete":
        raise ValueError("Auxiliary cache is not complete")
    if {p.name for p in folder.iterdir()} != set(meta["artifact_sha256"]) | {"metadata.json"}:
        raise ValueError("Auxiliary cache inventory differs")
    for name, checksum in meta["artifact_sha256"].items():
        if sha256_file(folder / name) != checksum:
            raise ValueError("Auxiliary cache artifact changed: " + name)
    return meta


def load(folder, source, normalization=None):
    folder = Path(folder)
    with np.load(folder / f"{source}.npz", allow_pickle=False) as data:
        x, y, offsets = data["x"], data["y"], data["offsets"]
    return ClipWindows(x, y, offsets, read_json(folder / "windows.json")[source], normalization)


def section_sha256(section):
    """Order-independent hash of one config section."""
    return hashlib.sha256(json.dumps(section, sort_keys=True).encode()).hexdigest()
