"""Drawing training windows of a dataset that holds several recordings of the same piece."""

import numpy as np


def piece_of(recording):
    """'Beethoven_Op013-01_FG58' is one version of the piece 'Beethoven_Op013-01'."""
    return recording.rsplit("_", 1)[0]


class PieceSampler:
    """First a piece, with a chance proportional to its length, then one window of any version.

    Length is the mean number of windows of the piece's recordings, so a piece with three versions
    counts like one with four. All `total` picks are made here, first every piece and then every
    window: the order of random calls of the dry run on which the protocol's numbers rest.
    """

    def __init__(self, name, windows, seed, total):
        """windows: [(recording, start)] in the order of their numbers."""
        self.name, self.allowed, self.used = name, [name], 0
        own, versions = {}, {}
        for index, (recording, _) in enumerate(windows):
            own.setdefault(piece_of(recording), []).append(index)
            versions.setdefault(piece_of(recording), set()).add(recording)
        self.pieces = sorted(own)
        self.lengths = np.array([len(own[p]) / len(versions[p]) for p in self.pieces])
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(own), size=total, p=self.lengths / self.lengths.sum())
        numbers = [own[self.pieces[k]] for k in chosen]
        self.picks = [int(windows_[rng.integers(len(windows_))]) for windows_ in numbers]

    def draw(self, size):
        picks = self.picks[self.used : self.used + size]
        if len(picks) != size:
            raise ValueError("More windows drawn than this run was planned for")
        self.used += size
        return [(self.name, index) for index in picks]
