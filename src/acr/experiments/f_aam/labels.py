"""F-AAM-v1 section 3: which moments of an AAM song carry which training label.

A chord counts when the song's bass and chord tracks support it (the v1.2.2 rule). N counts only
while no pitched instrument sounds. Everything else is ignored, never N.
"""

import hashlib
import json

import numpy as np

from acr.data.auxaudit.labels import chord_set, content_class
from acr.data.auxaudit.midi import coverage_grid, grid_classes, parse
from acr.data.clip_cache import FRAME_SECONDS, FRAMES, IGNORE, frame_times
from acr.experiments.auxaudit.aam import AAM, RESOLUTION
from acr.experiments.auxaudit.aam_content import tracks
from acr.experiments.auxaudit.common import load as load_audit
from acr.experiments.f_aux.protocol import pinned
from acr.vocabulary import QUALITIES, encode

N = 0


def silent_spans(sounding, start, end):
    """Parts of [start, end) in which no grid step sounds, as (start, end)."""
    lo, hi = round(start / RESOLUTION), round(end / RESOLUTION)
    quiet = np.ones(max(hi - lo, 0), dtype=bool)
    part = sounding[lo:hi]
    quiet[: len(part)] = ~part
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int)))
    spans = [(lo + a, lo + b) for a, b in zip(edges[::2], edges[1::2])]
    return [
        (start if a == lo else a * RESOLUTION, end if b == hi else b * RESOLUTION) for a, b in spans
    ]


def training_spans(segments, notes, fraction):
    """(start_s, end_s, id) of everything F may learn from.

    segments: (raw, harte, start, end). notes: (onset, offset, pitch, track, role).
    """
    end = max([s[3] for s in segments] + [n[1] for n in notes])
    accompaniment = coverage_grid(notes, end, RESOLUTION, lambda n: n[4] in ("drums", "melody"))
    pitched = coverage_grid(notes, end, RESOLUTION, lambda n: n[4] == "drums").any(axis=0)
    spans = []
    for _, harte, start, stop in segments:
        label = encode(harte)
        if label == N:
            spans += [(a, b, N) for a, b in silent_spans(pitched, start, stop)]
        elif label > 0:
            sounding = grid_classes(accompaniment, start, stop, fraction, RESOLUTION)
            if content_class(chord_set(harte), sounding) in ("exact", "superset"):
                spans.append((start, stop, label))
    return spans


def frames(count, spans):
    """One id per stride-2 frame: the span that holds the frame's start, as for F's songs."""
    times, y = frame_times(count), np.full(count, IGNORE, dtype=np.int64)
    for start, end, label in spans:
        lo, hi = np.searchsorted(times, [start, end], side="left")
        y[lo:hi] = label
    return y


def mask_empty_chords(x, y):
    """A chord label needs sound (v1.0.1). N stays N where the chroma is empty: it is true there."""
    empty = (np.asarray(x) == 0).all(axis=1)
    return np.where(empty & (y > 0), IGNORE, y).astype(np.int64)


def read_songs(spec, ids):
    """{song: segments, chord spans, training spans, last label end} from annotations and MIDI."""
    dataset = AAM(load_audit(pinned(spec["audit_config"]))["v11"])
    files, result = tracks(dataset.midis, dataset.roles), {}
    for sid in ids:
        notes = [
            (*note[:3], name, dataset.roles[name])
            for name, path in sorted(files[sid].items())
            for note in parse(path.read_bytes())
        ]
        segments = dataset.segments[sid]
        result[sid] = dict(
            segments=[list(s) for s in segments],
            chords=[[s[2], s[3], encode(s[1])] for s in segments if encode(s[1]) > 0],
            spans=[
                list(s)
                for s in training_spans(segments, notes, spec["labels"]["sounding_fraction"])
            ],
            end=segments[-1][3],
        )
    return result


def digest(songs):
    """Hash of every label and time that training, step 4 and the pitch check use."""
    rows = [
        [sid, song["end"], song["segments"], song["chords"], song["spans"]]
        for sid, song in sorted(songs.items())
    ]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def account(labels):
    """Hours per label, windows and songs without a label. labels: {song: ids per frame}."""
    ids = np.concatenate([np.asarray(y) for y in labels.values()])
    hours = {"N": ids == N}
    hours |= {q: (ids > 0) & ((ids - 1) % len(QUALITIES) == i) for i, q in enumerate(QUALITIES)}
    hours = {q: float(m.sum() * FRAME_SECONDS / 3600) for q, m in hours.items() if m.any()}
    windows = [
        (y[i : i + FRAMES] >= 0).any() for y in labels.values() for i in range(0, len(y), FRAMES)
    ]
    return dict(
        labelled_frames=int((ids >= 0).sum()),
        labelled_hours=float((ids >= 0).sum() * FRAME_SECONDS / 3600),
        hours=hours,
        windows_before_dropping=len(windows),
        windows=int(np.sum(windows)),
        songs_without_label=sorted(sid for sid, y in labels.items() if not (y >= 0).any()),
    )
