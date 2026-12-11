"""Native-grid student windows and prediction-only frame/event target alignment."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from acr.common.hashing import sha256_file as digest
from acr.common.io import read_json as read
from acr.data import chroma, nnls
from acr.data.swd_cache import reference_prefix
from acr.data.windows import Windows
from acr.evaluation.metrics import validate
from acr.vocabulary import COMPONENTS, QUALITIES, TRIADS


def project_components(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [-100, *range(169)]).all():
        raise ValueError("Expected project chord IDs, N0 or unknown -100")
    result = np.full((len(labels), 2), -100, dtype=np.int64)
    chord = labels > 0
    result[chord, 0] = (labels[chord] - 1) // 14
    triads = np.array([TRIADS.index(COMPONENTS[q][0]) for q in QUALITIES])
    result[chord, 1] = triads[(labels[chord] - 1) % 14]
    return result


def align_predictions(intervals, labels, times):
    """Half-open lookup of generated project labels; no reference argument."""
    intervals = validate(intervals, labels)
    times = np.asarray(times)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite increasing student timestamps")
    index = np.searchsorted(intervals[:, 0], times, side="right") - 1
    valid = (index >= 0) & (times < intervals[np.maximum(index, 0), 1])
    result = np.full(len(times), -100, dtype=np.int64)
    result[valid] = np.asarray(labels, dtype=np.int64)[index[valid]]
    return result


def load_inputs(plan, normalization, smoke):
    """Read admitted caches; retain every feature-derived train window/crop."""
    source = read(plan["billboard_plan"])
    expected_ids = sorted(
        c + "/" + rid
        for c in ("guitarset", "swd")
        for rid, role in chroma.roster(c, False).items()
        if role == "train"
    )
    if (
        normalization["fit_partition"] != "train"
        or normalization["train_ids"] != expected_ids
        or not np.isfinite([normalization["mean"], normalization["std"]]).all()
        or normalization["std"] <= 0
    ):
        raise ValueError("Use the frozen F full G/S-train scalar, including in smoke")
    tools = read(Path(source["tools_root"]) / "tools.json")
    metadata, arrays, geometry, durations, train, validation, references = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    seen, audio = {}, []
    for corpus in chroma.CORPORA:
        cache = chroma.cache_path(source, corpus, smoke)
        metadata[corpus] = chroma.validate(cache, chroma.identity(source, corpus, smoke, tools))
        roles = metadata[corpus]["identity"]["roles"]
        refs = read(cache / "references.json")
        geometry[corpus] = [
            {
                k: r[k]
                for k in (
                    "recording",
                    "partition",
                    "crop",
                    "start",
                    "duration",
                    "observed_duration",
                )
            }
            for r in read(cache / "index.json")
        ]
        arrays[corpus], durations[corpus], train[corpus], validation[corpus], references[corpus] = (
            {},
            {},
            {},
            {},
            {},
        )
        for rid, role in roles.items():
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as saved:
                raw_times, raw_x, raw_y = saved["times"], saved["x"], saved["y"]
            fingerprint = hashlib.sha256(raw_times.tobytes() + raw_x.tobytes()).hexdigest()
            if fingerprint in seen and seen[fingerprint] != (corpus, role):
                raise ValueError("Identical feature sequence crosses source/partition")
            seen[fingerprint] = (corpus, role)
            times, x, y = raw_times[::2], raw_x[::2], raw_y[::2]
            coverage = min(refs[rid]["duration"], float(times[-1]) + 2048 / 22050)
            duration = refs[rid]["duration"]
            if smoke:
                times, x, y = times[:108], x[:108], y[:108]
                duration = min(duration, float(times[-1]) + 2048 / 22050)
                coverage = min(coverage, duration)
            song = dict(
                x=((x - normalization["mean"]) / normalization["std"]).astype(np.float32),
                times=times,
                y=y,
                coverage_end=coverage,
            )
            weights = np.diff(np.r_[times, coverage])
            if len(times) != len(y) or times[0] != 0 or np.any(weights <= 0):
                raise ValueError("Invalid native frame time/coverage domain")
            song["weights"] = weights.astype(np.float32)
            (train if role == "train" else validation)[corpus][rid] = song
            if role == "validation":
                references[corpus][rid] = (
                    reference_prefix(refs[rid], duration) if smoke else refs[rid]
                )
            arrays[corpus][rid] = raw_times, raw_x
            durations[corpus][rid] = dict(duration=duration)
        if corpus != "billboard":
            audio.append(read(cache / "audio.json"))
    if set(audio[0].values()) & set(audio[1].values()):
        raise ValueError("GuitarSet/SWD waveform overlap")
    crops = {}
    for corpus, rows in geometry.items():
        crops[corpus] = []
        for i, row in enumerate(rows):
            if row["partition"] != "train":
                continue
            duration = durations[corpus][row["recording"]]["duration"]
            if row["start"] >= duration:
                continue
            length = min(row["duration"], duration - row["start"])
            crops[corpus].append(
                dict(
                    row,
                    feature=(corpus, i),
                    duration=length,
                    observed_duration=min(row["observed_duration"], length),
                )
            )
    return dict(
        train=train,
        validation=validation,
        references=references,
        metadata=metadata,
        cache_metadata_sha256={
            c: digest(chroma.cache_path(source, c, smoke) / "metadata.json") for c in chroma.CORPORA
        },
        features=chroma.EventFeatures(arrays, geometry, durations),
        crops=crops,
        normalization=normalization,
    )


class StudentWindows(Windows):
    """All nonoverlapping windows, without human/teacher-label-based admission."""

    def __init__(self, songs, targets):
        self.songs, self.length, self.context, self.targets = songs, 108, 0, targets
        self.include_padding_mask = False
        self.windows = [
            (rid, start)
            for rid, song in sorted(songs.items())
            for start in range(0, len(song["times"]), 108)
        ]
        for rid, song in songs.items():
            for teacher in ("F", "E"):
                if targets[rid][teacher].shape != (len(song["times"]), 2):
                    raise ValueError("Teacher/student target time domains differ")

    def __getitem__(self, index):
        rid, start = self.windows[index]
        x, y = self.get_window(rid, start)
        song = self.songs[rid]
        stop = min(start + 108, len(song["times"]))
        weights = np.zeros(108, dtype=np.float32)
        weights[: stop - start] = song["weights"][start:stop]
        teachers = []
        for name in ("F", "E"):
            values = np.full((108, 2), -100, dtype=np.int64)
            values[: stop - start] = self.targets[rid][name][start:stop]
            teachers.append(torch.from_numpy(values))
        return x, y, torch.from_numpy(weights), *teachers
