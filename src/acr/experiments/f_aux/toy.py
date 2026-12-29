"""Synthetic songs and clips for smoke runs and tests. No real audio, label or score."""

import numpy as np

from acr.data.clip_cache import FRAME_SECONDS, FRAMES, ClipWindows, pack
from acr.data.windows import Windows
from acr.vocabulary import chord_label

SIZES = dict(guitarset=(4, 2), swd=(3, 2), billboard=(5, 4))
# One id per quality used by the verdict (N, maj, min, maj7, 7, min7) and a few others.
CHORDS = (0, 1, 2, 30, 31, 45, 46, 7, 8, 9, 10, 100, 120)


def sequence(rng, frames, chords=CHORDS):
    """Chroma that points at the label, and one id per frame, in blocks of 12 frames."""
    y = np.repeat(rng.choice(chords, frames // 12 + 1), 12)[:frames].astype(np.int64)
    x = rng.random((frames, 24)).astype(np.float32)
    x[np.arange(frames), y % 24] += 2
    return x, y


def songs(seed=0):
    """Same structure as `check.load_songs(...)[0]` for the fields the runner reads."""
    rng = np.random.default_rng(seed)
    train, validation, references = {}, {}, {}
    for corpus, (fitted, held) in SIZES.items():
        train[corpus], validation[corpus], references[corpus] = {}, {}, {}
        for index in range(fitted + held):
            frames = int(rng.integers(150, 260))
            x, y = sequence(rng, frames)
            if index >= fitted:  # every development song holds all toy chords
                y = np.repeat(rng.permutation(CHORDS), 12).astype(np.int64)
                frames = len(y)
                x, _ = sequence(rng, frames)
            times = np.arange(frames) * FRAME_SECONDS
            coverage = float(times[-1] + FRAME_SECONDS)
            song = dict(x=x, y=y, times=times, coverage_end=coverage)
            name = f"{corpus}-toy-{index}"
            if index < fitted:
                train[corpus][name] = song
                continue
            validation[corpus][name] = song
            starts = np.flatnonzero(np.r_[True, np.diff(y) != 0])
            stops = np.r_[times[starts[1:]], coverage]
            references[corpus][name] = dict(
                duration=coverage,
                events=[
                    dict(
                        time=float(times[a]), duration=float(b - times[a]), value=chord_label(y[a])
                    )
                    for a, b in zip(starts, stops)
                ],
            )
    return dict(train=train, validation=validation, references=references)


def clips(seed=1):
    """source -> ClipWindows of joined toy clips with unlabelled edges."""
    rng, result = np.random.default_rng(seed), {}
    for source, (count, frames) in dict(jazznet=(12, 33), guitar=(8, 60)).items():
        parts = [sequence(rng, frames, CHORDS[1:]) for _ in range(count)]
        y = np.concatenate([p[1] for p in parts])
        y[::frames] = -100
        offsets = np.arange(count + 1) * frames
        x = np.concatenate([p[0] for p in parts])
        result[source] = ClipWindows(x, y, offsets, pack([frames] * count, seed))
    return result


def dataset(name, seed=2):
    """{name: windows} of toy songs with plain chords and N; song 0 has no label at all.

    For BPSD, two recordings each are versions of one piece.
    """
    rng, result = np.random.default_rng(seed), {}
    for index in range(6):
        x, y = sequence(rng, int(rng.integers(150, 260)), (0, 1, 2, 15, 16))
        y[:: 12 if index else 1] = -100
        rid = f"{index // 2:04d}_{index % 2}" if name == "bpsd" else f"{index:04d}"
        result[rid] = dict(x=x, y=y)
    return {name: Windows(result, FRAMES, 0)}
