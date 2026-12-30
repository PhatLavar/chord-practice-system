"""F-POP-v1 stage 1: the work of one process. Results go to small files, never audio."""

import tempfile
import time

import numpy as np

from acr.data.auxaudit import meters, pitch
from acr.data.auxaudit.signal import mono
from acr.experiments.auxaudit import pitch_check
from acr.experiments.auxaudit.v3_audit import frame_times, label_frames
from acr.experiments.f_aam import mixes
from acr.experiments.f_aam.run import arrays, save
from acr.experiments.f_aux.cache import extract_waves
from acr.experiments.f_pop import labels, relabel, render, song


def read_song(task):
    """Checks 2 and 3 for one file, and what check 4 needs. Exceptions become findings."""
    sid, raw, bpm = task
    result = dict(sid=sid, song=None, problems=[], different=0, frames=0)
    try:
        found = song.read(raw)
        result["problems"] = song.problems(found)
        if result["problems"]:
            return result
        parts = labels.segments(found)
        pace = found.pace(bpm)
        count = labels.first_frame(found.end, found.ppq, pace)
        first = labels.frames(count, parts, found.ppq, pace)
        second = relabel.frame_labels(raw, count, bpm)
        marked, unlike = labels.marker_differences(found)
    except ValueError as error:
        result["problems"] = [str(error)]
        return result
    return dict(
        result,
        song=found,
        pace=pace,
        segments=parts,
        vectors=labels.chord_vectors(found, parts, pace),
        different=int((first != second).sum()),
        frames=count,
        marked=marked,
        unlike=unlike,
    )


def preset_task(task):
    """Check 5 for one preset of one SoundFont: the strongest pitch class of one held C."""
    started, found = time.perf_counter(), dict(strongest=None, error="")
    try:
        with tempfile.TemporaryDirectory(prefix="f-pop-") as folder:
            path = render.render(
                task["midi"], task["soundfont"], task["tools"], task["settings"], folder
            )
            samples, rate = mono(path.read_bytes())
        ((vector, _),) = pitch.span_vectors(samples, rate, [(0.0, task["seconds"])], False)
        if vector is None:
            raise ValueError("no sound")
        found["strongest"] = int(np.argmax(vector))
        found["share"] = float(vector[found["strongest"]])
    except ValueError as error:
        found["error"] = str(error)
    save(task["path"], {}, dict(found, seconds=time.perf_counter() - started))


def song_task(task):
    """Render, chroma and pitch vectors of one song; only numbers are kept.

    With `twice` the song is rendered again and compared. With `shift` (control K1) the render must
    repeat the first one byte for byte, and only the shifted pitch vectors are measured.
    """
    seconds, clock, facts, stored = {}, time.perf_counter(), {}, {}

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        seconds[name], clock = now - clock, now

    try:
        with tempfile.TemporaryDirectory(prefix="f-pop-") as folder:
            sound = task["midi"], task["soundfont"], task["tools"], task["settings"], folder
            path = render.render(*sound)
            raw = path.read_bytes()
            lap("render")
            samples, rate = mixes.decode(raw)
            facts = mixes.facts(raw, samples, rate)
            if task.get("expected_sha256", facts["sha256"]) != facts["sha256"]:
                raise ValueError("a second render gives other bytes")
            if not task["shift"]:
                waves = [("song", samples.mean(axis=1), rate)]
                stored["x"] = extract_waves(waves, task["nnls"], stride=1)[0][1]
                lap("chroma")
            measured = pitch_check.measure(
                dict(
                    id=0,
                    source=str(path),
                    spans=task["spans"],
                    shift=task["shift"],
                    onset_mask=False,
                )
            )[1]
            lap("pitch")
            if task.get("twice"):
                facts["same_twice"] = render.render(*sound).read_bytes() == raw
    except ValueError as error:
        facts, stored = dict(facts, error=str(error)), {}
    else:
        empty = np.full(12, np.nan)
        rows = [empty if v is None else v for v, _ in measured]
        stored["vectors"] = np.array(rows).reshape(-1, 12)
        stored["kept"] = np.array([kept for _, kept in measured], dtype=np.int64)
    save(task["path"], stored, dict(facts, seconds=seconds))


def timing_task(task):
    """Check 8's meter for one song, with and without the put-in errors."""
    path, spans, minimum = task
    x = arrays(path)["x"]
    times, chroma = frame_times(len(x)), meters.shape(x)
    y = label_frames(times, spans)
    errors = meters.errors(times, y)
    versions = {"as labelled": y, **{name: errors[name] for name in ("shift 0.2 s", "jump 0.5 s")}}
    return {name: meters.timing(times, chroma, v, minimum) for name, v in versions.items()}
