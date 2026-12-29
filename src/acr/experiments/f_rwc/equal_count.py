"""F-RWC-v1 section 5, "equal count": sevenths scores of two arms that say equally many sevenths.

For each seed one constant is added to the other arm's 36 outputs of 7, min7 and maj7 before the
answer is picked. The constant is the one with which that arm calls as much Billboard dev time a
seventh as the target arm does. Finding it needs outputs and frame times only; `find_constant` never
sees a reference. The target arm is never changed. Runs on CPU from the returned checkpoints.
"""

from collections import defaultdict
from pathlib import Path

import mir_eval
import numpy as np
import torch

from acr.common.hashing import sha256_file, state_sha256
from acr.common.io import read_json
from acr.data import chroma
from acr.data.guitarset.labels import map_symbol
from acr.evaluation.metrics import merge_timeline, read_lab, reference_timeline
from acr.evaluation.student import quality_of
from acr.experiments.f_aux import toy
from acr.experiments.f_aux.protocol import refuse_protected
from acr.experiments.f_aux.score import SEVENTHS, percent
from acr.models.btc import BTCFrame, btc_symbols
from acr.vocabulary import QUALITIES

OUTPUTS, FRAMES, BATCH = 170, 108, 8
MINOR = ("min", "min7")
CHECKPOINTS = dict(selected="best.pt", last="last.pt")
SYMBOLS = btc_symbols(torch.arange(OUTPUTS))
IS_SEVENTH = np.array([quality_of(symbol) in SEVENTHS for symbol in SYMBOLS])
IS_DOMINANT = np.array([quality_of(symbol) == "7" for symbol in SYMBOLS])


class Invalid(ValueError):
    """The replay, the pairing or the constants cannot be trusted: the matrix is INVALID."""


# Outputs -------------------------------------------------------------------------------------


def split(logits, moved=IS_SEVENTH):
    """What a constant can change. logits: frames x 170 outputs. moved: the outputs that get it.

    Best seventh, best other output, and the margin between them: with a constant c the answer is
    the seventh exactly where margin < c.
    """
    sevenths, others = np.flatnonzero(moved), np.flatnonzero(~moved)
    first = sevenths[logits[:, sevenths].argmax(1)]
    second = others[logits[:, others].argmax(1)]
    rows = np.arange(len(logits))
    margin = logits[rows, second].astype(np.float64) - logits[rows, first]
    return dict(seventh=first, other=second, margin=margin)


def answers(outputs, constant=0.0):
    """{song: output number per frame} after the constant was added to the sevenths."""
    return {
        rid: np.where(song["margin"] < constant, song["seventh"], song["other"])
        for rid, song in outputs.items()
    }


def seventh_time(ids, intervals, moved=IS_SEVENTH):
    """Percent of the whole timeline that is called a seventh; a tail without frames counts too."""
    called = total = 0.0
    for rid, values in ids.items():
        seconds = np.diff(intervals[rid], axis=1).ravel()
        called += float(seconds[: len(values)][moved[values]].sum())
        total += float(seconds.sum())
    return 100 * called / total


def find_constant(outputs, intervals, target, moved=IS_SEVENTH):
    """dict(constant, seventh_time, gap): the constant that comes closest to `target` percent.

    outputs: {song: `split`}. intervals: {song: frame intervals, and a tail if there is one}. A
    constant is the middle between two neighbouring margins, so rounding cannot flip a frame.
    """
    if not np.isfinite(target):
        raise Invalid("The seventh time to reach is not a number")
    songs = sorted(outputs)
    margins = np.concatenate([outputs[rid]["margin"] for rid in songs])
    if not np.isfinite(margins).all():
        raise Invalid("An output is not finite")
    seconds = [np.diff(intervals[rid], axis=1).ravel() for rid in songs]
    total = sum(float(part.sum()) for part in seconds)
    frames = np.concatenate([s[: len(outputs[r]["margin"])] for r, s in zip(songs, seconds)])
    order = np.argsort(margins, kind="stable")
    margins, reached = margins[order], np.r_[0.0, 100 * np.cumsum(frames[order]) / total]
    # A cut after `i` frames is possible only where the next margin is really larger.
    cuts = np.flatnonzero(np.r_[True, np.diff(margins) > 0, True])
    best = int(cuts[np.abs(reached[cuts] - target).argmin()])
    if best == 0:
        constant = float(margins[0]) - 1.0
    elif best == len(margins):
        constant = float(margins[-1]) + 1.0
    else:
        constant = float(margins[best - 1] + margins[best]) / 2
    found = seventh_time(answers(outputs, constant), intervals, moved)
    return dict(constant=constant, seventh_time=found, gap=found - target)


# Scores --------------------------------------------------------------------------------------


def account(reference, intervals, labels):
    """Seconds of one song, by reference type, in Tetrads and on the same root.

    quality: {type: [correct, eligible]}. same_root: {type: {type F wrote: seconds}}, only where F's
    root is the reference's. Only time that counts in Tetrads is taken.
    """
    ri, rl = reference_timeline(reference)
    pi, pl = merge_timeline(intervals, labels)
    cuts, truth, answer = mir_eval.util.merge_labeled_intervals(ri, rl, pi, pl)
    known = {symbol: map_symbol(symbol) for symbol in {*truth, *answer}}
    quality = defaultdict(lambda: [0.0, 0.0])
    same_root = defaultdict(lambda: defaultdict(float))
    correct = mir_eval.chord.tetrads(truth, answer)
    for length, symbol, called, value in zip(np.diff(cuts).ravel(), truth, answer, correct):
        if value < 0:
            continue
        told, said, length = known[symbol], known[called], float(length)
        quality[told["quality"]][0] += length * float(value)
        quality[told["quality"]][1] += length
        if told["root"] >= 0 and told["root"] == said["root"]:
            same_root[told["quality"]][said["quality"]] += length
    return dict(quality=dict(quality), same_root={k: dict(v) for k, v in same_root.items()})


def scores_of(ids, intervals, references):
    """{song: `account`} of one arm's answers."""
    result = {}
    for rid, values in ids.items():
        labels = [SYMBOLS[value] for value in values]
        labels += ["X"] * (len(intervals[rid]) - len(labels))
        result[rid] = account(references[rid], intervals[rid], labels)
    return result


def pick(song, types=None):
    """[correct, eligible] seconds of one song over some reference types, or over all."""
    rows = [v for k, v in song["quality"].items() if types is None or k in types]
    return [sum(row[0] for row in rows), sum(row[1] for row in rows)]


def pooled(songs):
    """The numbers of one arm from its songs' accounts, in percent of eligible time."""

    def total(types=None):
        return np.sum([pick(song, types) for song in songs.values()], axis=0)

    minor = sum(
        song["same_root"].get(told, {}).get(said, 0.0)
        for song in songs.values()
        for told in MINOR
        for said in MINOR
    )
    confusion = {}
    for told, others in (("min", ("min7",)), ("min7", ("min",)), ("maj", ("7", "maj7"))) + tuple(
        (seventh, ("maj",)) for seventh in ("7", "maj7")
    ):
        for said in others:
            seconds = sum(s["same_root"].get(told, {}).get(said, 0.0) for s in songs.values())
            confusion[f"{told} written as {said}"] = percent(seconds, float(total((told,))[1]))
    return dict(
        sevenths=percent(*map(float, total(SEVENTHS))),
        tetrads=percent(*map(float, total())),
        minor_chord=percent(minor, float(total(MINOR)[1])),
        recall={q: percent(*map(float, total((q,)))) for q in ("N", *QUALITIES)},
        same_root_confusions=confusion,
    )


# Replay --------------------------------------------------------------------------------------


def development_songs(plan, smoke=False):
    """{song: normalized chroma, frame times, labels} of Billboard dev, from the local cache."""
    if smoke:
        return toy.songs()["validation"]["billboard"]
    roles = {r: v for r, v in chroma.roster("billboard", False).items() if v == "validation"}
    refuse_protected(plan, dict(billboard=roles))
    folder = chroma.cache_path(read_json(plan["billboard_plan"]), "billboard", False)
    hashes, scalar = read_json(folder / "metadata.json")["artifact_sha256"], plan["normalization"]
    songs = {}
    for rid in sorted(roles):
        path = folder / (rid + ".npz")
        if sha256_file(path) != hashes[path.name]:
            raise Invalid("Cached song changed: " + path.name)
        with np.load(path, allow_pickle=False) as data:
            times, x, y = (data[key][::2] for key in ("times", "x", "y"))
        x = ((x - scalar["mean"]) / scalar["std"]).astype(np.float32)
        songs[rid] = dict(x=x, times=times, y=y)
    return songs


def saved(folder, kind, songs):
    """({song: predicted output numbers}, {song: intervals}) as the runner wrote them."""
    folder, ids, intervals = Path(folder) / kind / "billboard", {}, {}
    if {path.stem for path in folder.glob("*.npz")} != set(songs):
        raise Invalid(f"{folder.as_posix()}: other songs than Billboard dev")
    for rid, song in songs.items():
        with np.load(folder / (rid + ".npz"), allow_pickle=False) as data:
            same = np.array_equal(data["times"], song["times"])
            if not same or not np.array_equal(data["reference"], song["y"]):
                raise Invalid(f"{folder.as_posix()}: {rid} has other frames than the local cache")
            ids[rid] = data["btc_prediction"]
        intervals[rid], labels = read_lab((folder / (rid + ".lab")).read_bytes())
        if labels[: len(ids[rid])] != [SYMBOLS[value] for value in ids[rid]]:
            raise Invalid(f"{folder.as_posix()}: {rid} has two different saved predictions")
    return ids, intervals


def load_model(folder, kind):
    """The checkpoint of a finished run, after a check of its weights against the summary."""
    folder = Path(folder)
    config = read_json(folder / "run.json")["identity"]["config"]["model"]
    model = BTCFrame(config)
    state = torch.load(folder / CHECKPOINTS[kind], map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    if (
        state_sha256(model.state_dict())
        != read_json(folder / "summary.json")[kind + "_state_sha256"]
    ):
        raise Invalid(f"{folder.as_posix()}: {CHECKPOINTS[kind]} is not the {kind} checkpoint")
    return model.eval()


@torch.inference_mode()
def replay(model, songs, dominant=False):
    """{song: `split`} on CPU: F's own blocks of 108 frames, a few at a time.

    dominant: also the split for a constant on the 12 outputs of `7` alone, under that name.
    """
    result = {}
    for rid, song in songs.items():
        count = len(song["x"])
        blocks = -(-count // FRAMES)
        x = np.zeros((blocks * FRAMES, song["x"].shape[1]), dtype=np.float32)
        x[:count] = song["x"]
        x = torch.from_numpy(x.reshape(blocks, FRAMES, -1)).transpose(1, 2)
        parts = [model(part).transpose(1, 2) for part in x.split(BATCH)]
        logits = torch.cat(parts).reshape(-1, OUTPUTS)[:count].numpy()
        if not np.isfinite(logits).all():
            raise Invalid(f"{rid}: an output is not finite")
        result[rid] = split(logits)
        if dominant:
            result[rid]["dominant"] = split(logits, IS_DOMINANT)
    return result


def same_answers(outputs, ids, allowed_points=None):
    """Constant 0 must give the saved predictions apart from a few frames (None: only count)."""
    again = answers(outputs)
    frames = sum(len(values) for values in ids.values())
    different = sum(int((again[rid] != values).sum()) for rid, values in ids.items())
    if allowed_points is not None and 100 * different / frames > allowed_points:
        raise Invalid(f"constant 0 changes {different} of {frames} saved frames")
    return dict(frames=frames, different_frames=different)


# One seed ------------------------------------------------------------------------------------


def seed_scores(task):
    """All arms of one seed at one checkpoint. task: see `score.equal_counts`.

    pairs: [(target arm, arm that is moved to its count)]. curve: percents of seventh time to which
    every arm is moved, for the report only. dominant (optional): also compare `7` alone, after a
    constant on `7` alone has made both arms say as much of it.
    """
    torch.set_num_threads(1)
    kind, folders, rule = task["kind"], task["folders"], task["rule"]
    songs = development_songs(task["plan"], task["smoke"])
    references = {arm: read_json(Path(f) / "references.json") for arm, f in folders.items()}
    references = {arm: value["billboard"] for arm, value in references.items()}
    first = next(iter(references.values()))
    if any(value != first for value in references.values()):
        raise Invalid("The arms of one seed have different references")
    # The toy songs have too few frames for a share, and a GPU smoke is replayed on CPU.
    allowed = None if task["smoke"] else rule["maximum_replay_difference_points"]
    alone = dict(dominant=True) if task.get("dominant") else {}
    arms, frames = {}, {}
    for arm, folder in folders.items():
        ids, intervals = saved(folder, kind, songs)
        outputs = replay(load_model(folder, kind), songs, **alone)
        check = same_answers(outputs, ids, allowed)
        arms[arm] = dict(ids=ids, outputs=outputs)
        frames[arm] = dict(check, seventh_time=seventh_time(ids, intervals))
    # Every constant is fixed here, before a reference is used for the first time.
    moved = {
        (a, b): find_constant(arms[b]["outputs"], intervals, frames[a]["seventh_time"])
        for a, b in task["pairs"]
    }
    if not task["smoke"]:
        for (a, b), found in moved.items():
            if not abs(found["gap"]) <= rule["tolerance_points"]:
                raise Invalid(f"{b} cannot say as much seventh time as {a}: {found}")
    dominant = {}
    for a, b in task["pairs"] if alone else ():
        outputs = {rid: song["dominant"] for rid, song in arms[b]["outputs"].items()}
        target = seventh_time(arms[a]["ids"], intervals, IS_DOMINANT)
        found = find_constant(outputs, intervals, target, IS_DOMINANT)
        dominant[a, b] = dict(found, target_time=target), answers(outputs, found["constant"])
    curve = {
        (arm, point): find_constant(part["outputs"], intervals, point)
        for arm, part in arms.items()
        for point in task["curve"]
    }
    raw = {arm: scores_of(part["ids"], intervals, first) for arm, part in arms.items()}

    def at(arm, found):
        ids = answers(arms[arm]["outputs"], found["constant"])
        return scores_of(ids, intervals, first)

    pairs = {}
    for (a, b), found in moved.items():
        songs_b = at(b, found)
        pairs[f"{a}-{b}"] = dict(
            found,
            target_seventh_time=frames[a]["seventh_time"],
            scores=pooled(songs_b),
            songs={rid: pick(song, SEVENTHS) for rid, song in songs_b.items()},
        )
    points, rest = defaultdict(dict), {}
    for (arm, point), found in curve.items():
        numbers = pooled(at(arm, found))
        points[arm][str(point)] = dict(
            found, sevenths=numbers["sevenths"], tetrads=numbers["tetrads"]
        )
    if alone:
        rest["dominant"] = dict(
            raw={a: {rid: pick(song, ("7",)) for rid, song in v.items()} for a, v in raw.items()},
            pairs={
                f"{a}-{b}": dict(
                    found,
                    songs={
                        rid: pick(song, ("7",))
                        for rid, song in scores_of(ids, intervals, first).items()
                    },
                )
                for (a, b), (found, ids) in dominant.items()
            },
        )
    return dict(
        replay=frames,
        raw={
            arm: dict(
                scores=pooled(value),
                songs={rid: pick(song, SEVENTHS) for rid, song in value.items()},
            )
            for arm, value in raw.items()
        },
        pairs=pairs,
        curve=dict(points),
        **rest,
    )
