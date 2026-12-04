"""Validated GuitarSet/SWD inputs without duplicating caches or fitting on validation."""

from pathlib import Path
import json

import numpy as np

from acr.data.guitarset.cqt import load_cache as guitar_frames, normalization, selected_records
from acr.data.guitarset.ted_cache import load_cache as guitar_events
from acr.data.swd_cache import load_cache as swd_cache, reference_prefix, selected_roles

CORPORA = ("guitarset", "swd")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recording_roles(corpus):
    if corpus == "guitarset":
        return selected_records(0, folds_path=Path("splits/guitarset-player-v1.csv"))
    if corpus == "swd":
        return selected_roles(False)
    raise ValueError("Unknown corpus")


def selected_ids(roles, smoke):
    if not smoke:
        return set(roles)
    return {
        rid
        for part in ("train", "validation")
        for rid in sorted(k for k, value in roles.items() if value == part)[:2]
    }


class EventFeatures:
    """Route (corpus, native feature index) to an existing read-only memory map."""

    def __init__(self, arrays):
        self.arrays = arrays

    def __getitem__(self, key):
        corpus, index = key
        return self.arrays[corpus][index]


def frame_inputs(plan, allowed, smoke):
    raw, refs, metas, partitions = {}, {}, {}, {}
    for corpus in CORPORA:
        spec = plan["sources"][corpus]
        cfg = read(spec["btc_config"])
        cache = Path(spec["btc_cache"])
        if corpus == "guitarset":
            checked, reference, meta = guitar_frames(cache, read(cfg["data_config"]), False)
        else:
            checked, reference, meta = swd_cache(cache, cfg, False, family="btc")
        del checked

        roles = recording_roles(corpus)
        if meta["recordings"] != roles or set(reference) != set(roles):
            raise ValueError("Frame partition/reference roster changed")
        metas[corpus], partitions[corpus] = meta, roles
        raw[corpus], refs[corpus] = {}, {}

        for rid in sorted(selected_ids(roles, smoke)):
            with np.load(cache / (rid + ".npz"), allow_pickle=False) as arrays:
                song = {key: arrays[key] for key in ("x", "y", "times")}
            ref = reference[rid]
            # The first 108 GuitarSet train frames can all be OOV. Keep full train
            # recordings so the pipeline smoke contains actual supervised windows.
            if smoke and roles[rid] == "validation":
                duration = min(ref["duration"], 108 * 2048 / 22050)
                song = {key: value[:108] for key, value in song.items()}
                ref = reference_prefix(ref, duration)
            raw[corpus][rid], refs[corpus][rid] = song, ref

    # Namespace IDs so a future shared recording name cannot merge training entries.
    fitted_songs = {
        corpus + "/" + rid: song
        for corpus in allowed
        for rid, song in raw[corpus].items()
        if partitions[corpus][rid] == "train"
    }
    stats = normalization(fitted_songs, {rid: "train" for rid in fitted_songs})

    training, validation = {}, {}
    for corpus in CORPORA:
        songs = {
            rid: dict(song, x=((song["x"] - stats["mean"]) / stats["std"]).astype(np.float32))
            for rid, song in raw[corpus].items()
        }
        training[corpus] = {
            rid: s for rid, s in songs.items() if partitions[corpus][rid] == "train"
        }
        validation[corpus] = {
            rid: s for rid, s in songs.items() if partitions[corpus][rid] == "validation"
        }
        refs[corpus] = {rid: refs[corpus][rid] for rid in validation[corpus]}

    return dict(
        train=training, validation=validation, references=refs, metadata=metas, normalization=stats
    )


def event_inputs(plan, allowed, smoke):
    arrays, training, validation, refs, metas = {}, {}, {}, {}, {}
    for corpus in CORPORA:
        spec = plan["sources"][corpus]
        cfg = read(spec["ted_config"])
        loader = guitar_events if corpus == "guitarset" else swd_cache
        features, index, reference, meta = loader(Path(spec["ted_cache"]), cfg)

        roles = recording_roles(corpus)
        if set(reference) != set(roles) or any(
            roles.get(r["recording"]) != r["partition"] for r in index
        ):
            raise ValueError("Event partition/reference roster changed")
        selected = selected_ids(roles, smoke)
        rows = [
            dict(r) for r in index if r["recording"] in selected and (not smoke or r["crop"] == 0)
        ]
        for row in rows:
            if row["feature"] is not None:
                row["feature"] = (corpus, row["feature"])

        training[corpus] = [
            r for r in rows if r["partition"] == "train" and r["tokens"] is not None
        ]
        validation[corpus] = [r for r in rows if r["partition"] == "validation"]
        expected = {rid for rid in selected if roles[rid] == "validation"}
        if {r["recording"] for r in validation[corpus]} != expected or any(
            r["feature"] is None for r in validation[corpus]
        ):
            raise ValueError("Missing validation audio; invalid targets must not remove audio")
        if not training[corpus] or not any(r["tokens"] is not None for r in validation[corpus]):
            raise ValueError("Missing supervised train/validation crops")
        if not smoke and (len(training[corpus]), len(validation[corpus])) != (
            (394, 100) if corpus == "guitarset" else (259, 66)
        ):
            raise ValueError("Event admission counts changed")

        refs[corpus] = {rid: reference[rid] for rid in expected}
        if smoke:
            refs[corpus] = {
                r["recording"]: reference_prefix(reference[r["recording"]], r["duration"])
                for r in validation[corpus]
            }
        arrays[corpus], metas[corpus] = features, meta

    return dict(
        train=training,
        validation=validation,
        references=refs,
        metadata=metas,
        normalization=None,
        features=EventFeatures(arrays),
    )


def load_inputs(plan, family, arm, smoke=False):
    guitar = read(Path(plan["sources"]["guitarset"]["btc_cache"]) / "metadata.json")
    swd = read("reports/baselines/swd-admission/admission.json")
    if set(guitar["audio_sha256"].values()) & {r["audio_sha256"] for r in swd["records"].values()}:
        raise ValueError("Identical WAV files occur across corpora")
    allowed = plan["arms"][arm]["sources"]
    return (frame_inputs if family == "btc" else event_inputs)(plan, allowed, smoke)
