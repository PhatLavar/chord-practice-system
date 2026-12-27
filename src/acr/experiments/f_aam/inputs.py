"""F-AAM-v1's training input: AAM chroma, labels and windows, their ZIP and their pins.

    python -I -m acr.experiments.f_aam.inputs pin   # after the data stage: fill the config's pins

The data stage (`run.py`) writes the input, `f_aux.run` trains on it. A rehearsal input is marked
in its receipt, metadata, manifest and name, and is refused everywhere but in the rehearsal.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import soundfile as sf

from acr.common.hashing import sha256_file
from acr.common.io import read_json, write_rows
from acr.data import chroma
from acr.data.clip_cache import FRAME_SECONDS, FRAMES, section_sha256, validate
from acr.data.windows import Windows
from acr.experiments.auxaudit.common import sample
from acr.experiments.f_aux.cache import probe_chroma, seal
from acr.experiments.f_aux.check import gate, levels
from acr.experiments.f_aux.protocol import PLAN_AAM, load_plan

SOURCE = "aam"
RIGHTS = (
    "PRIVATE: only for this study. Holds features, labels and ten short excerpts of AAM; keep the "
    "dataset private and keep ATTRIBUTION.txt with it."
)
MARK = "-REHEARSAL-NOT-FOR-TRAINING"
SEALED = (2026, 12, 27)


# Cache ---------------------------------------------------------------------------------------


def training_songs(songs):
    """Songs with at least one labelled frame; the others give no window."""
    return {sid: song for sid, song in sorted(songs.items()) if (song["y"] >= 0).any()}


def write_cache(folder, plan, songs, table, origin):
    """songs: {song: x raw chroma, y ids}. table: one row per song of the archive.

    `origin` says where the audio came from and whether this is the rehearsal. Nothing here depends
    on the clock, so an interrupted run ends with the same bytes.
    """
    folder, songs = Path(folder), training_songs(songs)
    folder.mkdir(parents=True)
    offsets = np.cumsum([0] + [len(song["y"]) for song in songs.values()])
    np.savez_compressed(
        folder / "aam.npz",
        x=np.concatenate([song["x"] for song in songs.values()]).astype(np.float32),
        y=np.concatenate([song["y"] for song in songs.values()]).astype(np.int64),
        offsets=offsets,
    )
    windows = [list(window) for window in Windows(songs, FRAMES, 0).windows]
    (folder / "windows.json").write_text(
        json.dumps(dict(songs=list(songs), windows=windows)) + "\n", encoding="utf-8", newline="\n"
    )
    write_rows(folder / "songs.csv", table)
    labelled = sum(int((song["y"] >= 0).sum()) for song in songs.values())
    meta = dict(
        status="complete",
        protocol=plan["protocol"],
        **origin,
        aam_sha256=section_sha256(plan["aam"]),
        attribution=plan["aam"]["attribution"],
        songs=len(songs),
        windows=len(windows),
        labelled_frames=labelled,
        labelled_hours=labelled * FRAME_SECONDS / 3600,
        artifact_sha256={p.name: sha256_file(p) for p in sorted(folder.iterdir())},
    )
    (folder / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return validate(folder)


def read_cache(folder):
    """{song: raw chroma and ids} and the fixed windows of a validated cache."""
    folder = Path(folder)
    listed = read_json(folder / "windows.json")
    with np.load(folder / "aam.npz", allow_pickle=False) as data:
        x, y, offsets = data["x"], data["y"], data["offsets"]
    if len(offsets) != len(listed["songs"]) + 1 or not offsets[-1] == len(x) == len(y):
        raise ValueError("AAM cache arrays do not fit together")
    if x.shape[1:] != (24,) or not np.isfinite(x).all():
        raise ValueError("AAM chroma is not finite 24-bin chroma")
    songs = {
        sid: dict(x=x[a:b], y=y[a:b]) for sid, a, b in zip(listed["songs"], offsets, offsets[1:])
    }
    return songs, listed["windows"]


def normalized(songs, normalization):
    """F's stored scalar, fitted on GuitarSet and SWD. AAM is never used to fit one."""
    mean, std = normalization["mean"], normalization["std"]
    return {
        sid: dict(song, x=((song["x"] - mean) / std).astype(np.float32))
        for sid, song in songs.items()
    }


def level(plan, train, songs):
    """Step 8, F-AUX-v1's input check. train: {corpus: normalized songs}. songs: normalized AAM."""
    real = np.concatenate([s["x"] for c in chroma.CORPORA for s in train[c].values()])
    low, high = np.percentile(real.max(axis=1), plan["aam"]["level_percentiles"])
    x = np.concatenate([song["x"] for song in songs.values()])
    chords = x[np.concatenate([song["y"] for song in songs.values()]) > 0]
    finite = bool(np.isfinite(x).all())
    gates = {
        name: gate(SOURCE, float(np.median(part.max(axis=1))), low, high, finite)
        for name, part in (("chord_frames", chords), ("all_frames", x))
    }
    return dict(
        passed=all(g["passed"] for g in gates.values()),
        allowed_median=[float(low), float(high)],
        gates=gates,
        song_training_frame_peaks=levels(real),
        aam_frame_peaks=levels(x),
    )


def load(folder, plan):
    """({"aam": windows}, metadata hash) for training; refuses everything the pins do not name."""
    pins = plan["inputs"]
    if empty := [name for name, value in pins.items() if value is None]:
        raise ValueError(
            "No training yet: the data stage has not filled these pins: " + ", ".join(empty)
        )
    folder = Path(folder)
    meta = validate(folder, pins["cache_metadata_sha256"])
    if meta["rehearsal"]:
        raise ValueError("This is the rehearsal input; it is never trained on")
    if meta["aam_sha256"] != section_sha256(plan["aam"]):
        raise ValueError("AAM input was built from another recipe")
    if meta["artifact_sha256"]["windows.json"] != pins["windows_sha256"]:
        raise ValueError("AAM windows differ from their pin")
    songs, listed = read_cache(folder)
    windows = Windows(normalized(songs, plan["normalization"]), FRAMES, 0)
    if [list(window) for window in windows.windows] != listed:
        raise ValueError("AAM windows differ from the fixed list")
    found = dict(
        songs=len(songs),
        windows=len(windows),
        labelled_frames=sum(int((song["y"] >= 0).sum()) for song in songs.values()),
    )
    if wrong := [name for name, value in found.items() if value != pins[name]]:
        raise ValueError("AAM input differs from its pinned counts: " + ", ".join(wrong))
    return {SOURCE: windows}, sha256_file(folder / "metadata.json")


# Private ZIP ---------------------------------------------------------------------------------


def excerpt(samples, rate, seconds):
    """Mono 16-bit WAV of the middle of one song."""
    count = round(seconds * rate)
    if len(samples) < count:
        raise ValueError("Song is shorter than the excerpt")
    start = (len(samples) - count) // 2
    part = np.clip(samples[start : start + count].mean(axis=1), -1, 1)
    stream = io.BytesIO()
    sf.write(stream, part, rate, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def excerpt_songs(plan, songs):
    spec = plan["aam"]["excerpts"]
    return sample(sorted(songs), spec["count"], spec["seed"])


def package(cache, excerpts, tools, plan, output):
    """One PRIVATE Kaggle Input ZIP. excerpts: {song: WAV bytes}."""
    output, meta = Path(output), validate(cache)
    if output.exists():
        raise FileExistsError("Refusing to overwrite " + str(output))
    name = plan["inputs_name"] + (MARK if meta["rehearsal"] else "")
    if output.name != name + ".zip":
        raise ValueError("This input must be named " + name + ".zip")
    if len(excerpts) != plan["parity"]["probes"][SOURCE]:
        raise ValueError("Unexpected number of excerpts")
    members = {f"probes/{SOURCE}/{sid}.wav": raw for sid, raw in excerpts.items()}
    reference = {m.replace("/", "|"): probe_chroma(raw, tools) for m, raw in members.items()}
    stream = io.BytesIO()
    np.savez_compressed(stream, **reference)
    members["probes/reference.npz"] = stream.getvalue()
    members["ATTRIBUTION.txt"] = (plan["aam"]["attribution"] + "\n").encode()
    for path in sorted(Path(cache).iterdir()):
        members["cache/" + path.name] = path.read_bytes()
    head = dict(
        name=name,
        protocol=plan["protocol"],
        rehearsal=meta["rehearsal"],
        rights=RIGHTS,
        attribution=plan["aam"]["attribution"],
        reference_tools={k: v for k, v in tools.items() if k not in ("host", "plugin")},
    )
    return seal(head, members, output, SEALED)


# Pins ----------------------------------------------------------------------------------------


def pins_from(receipt, archive, plan):
    """The config's `inputs` values, from the data stage's receipt and the ZIP itself."""
    spec = plan["aam"]
    if receipt.get("rehearsal") is not False or receipt.get("status") != "complete":
        raise ValueError("Pins come only from a complete data stage, never from the rehearsal")
    if receipt["protocol"] != plan["protocol"] or receipt["aam_sha256"] != section_sha256(spec):
        raise ValueError("The receipt belongs to another protocol or recipe")
    if any(receipt["archive"][key] != spec["archive"][key] for key in ("bytes", "md5")):
        raise ValueError("The receipt is not about the locked archive")
    if [step["status"] for step in receipt["steps"]] != ["pass"] * 8:
        raise ValueError("Not every step of the data stage passed")
    if sha256_file(archive) != receipt["input"]["sha256"]:
        raise ValueError("The input ZIP differs from its receipt")
    root = plan["inputs_name"]
    with zipfile.ZipFile(archive) as stream:
        manifest = stream.read(root + "/manifest.json")
        metadata = stream.read(root + "/cache/metadata.json")
        windows = stream.read(root + "/cache/windows.json")
    head, meta = json.loads(manifest), json.loads(metadata)
    if head["rehearsal"] is not False or meta["rehearsal"] is not False:
        raise ValueError("This is the rehearsal input")
    return dict(
        zip_sha256=receipt["input"]["sha256"],
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        cache_metadata_sha256=hashlib.sha256(metadata).hexdigest(),
        windows_sha256=hashlib.sha256(windows).hexdigest(),
        songs=meta["songs"],
        windows=meta["windows"],
        labelled_frames=meta["labelled_frames"],
    )


def pin(plan_path, receipt, archive):
    """Fill the null pins of the config. Pins that are already filled are never changed."""
    plan = load_plan(plan_path)
    pins = pins_from(read_json(receipt), archive, plan)
    if set(pins) != set(plan["inputs"]):
        raise ValueError("The config names other pins")
    if plan["inputs"] == pins:
        return pins
    if any(value is not None for value in plan["inputs"].values()):
        raise ValueError("The config already holds other pins")
    path = Path(plan_path)
    text = json.dumps(dict(plan, inputs=pins), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pin",))
    parser.add_argument("--plan", type=Path, default=PLAN_AAM)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    paths = load_plan(args.plan)["data_stage"]
    receipt = args.receipt or Path(paths["reports"]) / "data-stage.json"
    print(json.dumps(pin(args.plan, receipt, args.input or Path(paths["input"])), indent=2))


if __name__ == "__main__":
    main()
