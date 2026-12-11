"""Reference-free Billboard train_hidden features and pseudo-label windows (S2a).

The hidden reader opens only the official Chordino feature archive. It never opens the
annotation archive (`full.tar.xz`), so no hidden or test reference label can be read.
"""

from pathlib import Path
import tarfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from acr.data import nnls
from acr.data.billboard.admission import roles as billboard_roles
from acr.data.student import StudentWindows

FEATURES = Path("data/raw/billboard-2.0-chordino.tar.xz")
LABELS = "full.tar.xz"
BTC_UNKNOWN, BTC_N = 168, 169


def hidden_roster(split):
    """Representatives of train_hidden groups, disjoint from the labeled train/dev roster."""
    rows, selected = billboard_roles(split)
    hidden = sorted(
        row["id"]
        for row in rows
        if row["partition"] == "train_hidden" and row["id"] == row["representative"]
    )
    if not hidden or set(hidden) & set(selected):
        raise ValueError("Hidden representatives are empty or overlap labeled roles")
    return hidden


def hidden_features(roster, archive=FEATURES):
    """Yield (rid, native times, 24-d chroma) from bothchroma.csv only, sorted by rid."""
    archive = Path(archive)
    if archive.name == LABELS:
        raise ValueError("The hidden feature path must never open the annotation archive")
    wanted, found = set(roster), {}
    with tarfile.open(archive, "r|xz") as source:
        for member in source:
            rid = Path(member.name).parent.name
            if not member.name.endswith("/bothchroma.csv") or rid not in wanted:
                continue
            if rid in found:
                raise ValueError("Duplicate hidden feature member: " + rid)
            found[rid] = nnls.parse_csv(source.extractfile(member).read().decode())
    if set(found) != wanted:
        raise FileNotFoundError(
            "Missing hidden features: " + ", ".join(sorted(wanted - set(found)))
        )
    for rid in sorted(found):
        yield (rid, *found[rid])


def hidden_song(times, x, stride=2, frames=None):
    """Stride grid trimmed to the feature extent (ledger A6), never to an annotation."""
    times, x = np.asarray(times)[::stride], np.asarray(x, dtype=np.float32)[::stride]
    if frames is not None:
        times, x = times[:frames], x[:frames]
    if not len(times) or times[0] != 0 or x.shape != (len(times), 24):
        raise ValueError("Invalid hidden feature grid")
    coverage = float(times[-1]) + stride * nnls.STEP / nnls.RATE
    weights = np.diff(np.r_[times, coverage])
    if np.any(weights <= 0):
        raise ValueError("Invalid hidden frame durations")
    return dict(times=times, x=x, coverage_end=coverage, weights=weights.astype(np.float32))


def smooth_argmax(logits, sigma, mode="nearest", truncate=4.0):
    """Argmax of Gaussian-smoothed softmax posteriors; logits are T x K. Sigma in frames."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not np.isfinite(logits).all() or not sigma >= 0:
        raise ValueError("Expected finite T x K logits and a nonnegative sigma")
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    if sigma > 0:
        probabilities = gaussian_filter1d(
            probabilities, sigma, axis=0, mode=mode, truncate=truncate
        )
    return probabilities.argmax(1).astype(np.int64)


def training_targets(btc_ids):
    """BTC pseudo IDs -> CE targets: X ignored (-100), N and chords kept."""
    ids = np.asarray(btc_ids, dtype=np.int64)
    if ids.ndim != 1 or ((ids < 0) | (ids > BTC_N)).any():
        raise ValueError("Expected BTC pseudo IDs 0..169")
    return np.where(ids == BTC_UNKNOWN, -100, ids)


class HumanWindows(StudentWindows):
    """Exactly the S1 human window list and tensors, without teacher targets."""

    def __init__(self, songs):
        empty = {
            rid: {t: np.full((len(s["times"]), 2), -100) for t in ("F", "E")}
            for rid, s in songs.items()
        }
        super().__init__(songs, empty)

    def __getitem__(self, index):
        rid, start = self.windows[index]
        x, y = self.get_window(rid, start)
        song = self.songs[rid]
        stop = min(start + 108, len(song["times"]))
        weights = np.zeros(108, dtype=np.float32)
        weights[: stop - start] = song["weights"][start:stop]
        return x, y, torch.from_numpy(weights)


class PseudoWindows:
    """All nonoverlapping 108-frame windows; the window list depends on features only."""

    length = 108

    def __init__(self, songs, labels):
        self.songs, self.labels = songs, {}
        self.windows = [
            (rid, start)
            for rid, song in sorted(songs.items())
            for start in range(0, len(song["times"]), self.length)
        ]
        if set(labels) != set(songs):
            raise ValueError("Pseudo labels and hidden songs differ")
        for rid, song in songs.items():
            if np.shape(labels[rid]) != (len(song["times"]),):
                raise ValueError("Pseudo-label/feature time domains differ")
            self.labels[rid] = training_targets(labels[rid])

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        rid, start = self.windows[index]
        song = self.songs[rid]
        stop = min(start + self.length, len(song["times"]))
        x = np.zeros((song["x"].shape[1], self.length), dtype=np.float32)
        x[:, : stop - start] = song["x"][start:stop].T
        y = np.full(self.length, -100, dtype=np.int64)
        y[: stop - start] = self.labels[rid][start:stop]
        weights = np.zeros(self.length, dtype=np.float32)
        weights[: stop - start] = song["weights"][start:stop]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(weights)


class PseudoSampler:
    """Separate pseudo-stream RNG: default_rng(seed + offset).integers(n, size=k) per update."""

    def __init__(self, size, seed, offset, per_update):
        if size < 1 or per_update < 1:
            raise ValueError("Expected pseudo windows and a positive draw size")
        self.size, self.per_update = size, per_update
        self.rng = np.random.default_rng(seed + offset)

    def draw(self):
        return [int(i) for i in self.rng.integers(self.size, size=self.per_update)]
