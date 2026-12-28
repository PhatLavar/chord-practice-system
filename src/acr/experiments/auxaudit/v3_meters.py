"""AUX-AUDIT-v3 part B: test the meters on trusted training songs before any RWC sound is scored.

`code_check` repeats the coordinator's trial on its 122 Billboard songs with this code. `meters`
then runs once on the other 245, on GuitarSet, SWD and jazznet.
"""

import json
import time
import zipfile

import numpy as np

from acr.data import clip_cache
from acr.data.auxaudit import meters
from acr.experiments.auxaudit import v3_common as common
from acr.experiments.auxaudit.pitch_check import load_guitarset
from acr.vocabulary import encode

TYPES = tuple(meters.SEVENTHS)


# One song ------------------------------------------------------------------------------------


def measure(times, x, y, rules, by_clock=False, with_errors=True):
    """Everything part B needs from one song: timing with and without errors, seventh ratios."""
    started = time.perf_counter()
    minimum = 0 if by_clock else rules["minimum_changes_per_third"]
    chroma = meters.shape(x)
    versions = {"as labelled": y}
    if with_errors:
        versions |= meters.errors(times, y)
    timing = {
        name: meters.timing(times, chroma, labels, minimum, by_clock)
        for name, labels in versions.items()
    }
    seconds = time.perf_counter() - started
    found = meters.profiles(
        meters.energy(x), y, float(np.median(np.diff(times))), rules["segment_seconds"]
    )
    ratios = {q: meters.pairs(found, q, rules["segments_per_side"]) for q in TYPES}
    return dict(timing=timing, ratios=ratios, seconds=seconds)


def song(task):
    songs, rid, rules, options = task
    return dict(measure(*songs[rid], rules, **options), song=rid)


# Sound meter ---------------------------------------------------------------------------------


def median_offset(results):
    """Median over the songs that have an offset; a song without chord frames has none."""
    offsets = [r["timing"]["as labelled"]["offset"] for r in results]
    return float(np.median([v for v in offsets if v is not None]))


def passes(results, version, centre, limits):
    """[(offset holds, drift holds)] of every song for one version of its labels."""
    return [meters.within(r["timing"][version], centre, limits) for r in results]


def timing_summary(results, limits):
    """Shares of songs within the limits of part D, and shares of put-in errors that they catch."""
    centre = median_offset(results)
    plain = passes(results, "as labelled", centre, limits)
    good = [near and steady for near, steady in plain]
    caught, caught_of_good = {}, {}
    for version in results[0]["timing"]:
        if version != "as labelled":
            missed = [near and steady for near, steady in passes(results, version, centre, limits)]
            caught[version] = 1 - float(np.mean(missed))
            left = [m for m, ok in zip(missed, good) if ok]
            caught_of_good[version] = 1 - float(np.mean(left)) if left else None
    return dict(
        songs=len(results),
        median_offset=centre,
        offset_within=float(np.mean([near for near, _ in plain])),
        drift_within=float(np.mean([steady for _, steady in plain])),
        both_within=float(np.mean(good)),
        without_drift_value=sum(r["timing"]["as labelled"]["drift"] is None for r in results),
        errors_caught=caught,
        errors_caught_among_songs_that_pass_without_error=caught_of_good,
    )


# Seventh meter -------------------------------------------------------------------------------


def sevenths(ratios, draws, seed):
    """{type: mean separation, interval, songs} from {song: {type: pairs}}."""
    result = {}
    for quality in TYPES:
        values = [meters.separation(found[quality]) for found in ratios.values() if found[quality]]
        result[quality] = meters.interval(values, draws, seed)
    return result


def shuffled(ratios, seed):
    """The same pairs with the seventh and plain labels dealt out again inside song and root."""
    rng = np.random.default_rng(seed)
    return {
        name: {q: meters.shuffled(ratios[name][q], rng) for q in TYPES} for name in sorted(ratios)
    }


def by_song(results):
    return {r["song"]: r["ratios"] for r in results}


def jazznet(cfg, rules):
    """Known answers: seventh segments against plain triads of the same root, all at the piano."""
    spec = cfg["shared"]["jazznet"]
    folder = common.Path(spec["root"])
    clip_cache.validate(folder, spec["metadata_sha256"])
    clips = clip_cache.load(folder, "jazznet")
    kinds = [r["kind"] for r in common.read_table(folder / "clips.csv") if r["source"] == "jazznet"]
    if len(kinds) != len(clips.offsets) - 1:
        raise ValueError("jazznet clip table and arrays differ")
    result = {}
    for name, wanted in (("all", ("chord", "progression")), ("one-chord clips", ("chord",))):
        pool = {}
        for kind, a, b in zip(kinds, clips.offsets, clips.offsets[1:]):
            if kind in wanted:
                sound = meters.energy(clips.x[a:b])
                found = meters.profiles(
                    sound, clips.y[a:b], clip_cache.FRAME_SECONDS, rules["segment_seconds"]
                )
                for key, vectors in found.items():
                    pool.setdefault(key, []).extend(vectors)
        result[name] = {}
        for quality in TYPES:
            compared = meters.pairs(pool, quality, rules["segments_per_side"])
            result[name][quality] = dict(
                roots=len(compared),
                separation=meters.separation(compared),
                seventh_segments=sum(len(rich) for rich, _ in compared.values()),
                plain_segments=sum(len(plain) for _, plain in compared.values()),
            )
    return result


# Beat meter ----------------------------------------------------------------------------------


def guitarset_beats(cfg, ids):
    """{recording: beat times} of GuitarSet training recordings; player 04 is refused."""
    result = {}
    with zipfile.ZipFile(cfg["guitarset"]["annotations"]) as archive:
        for rid in ids:
            if rid[:2] == common.PROTECTED_PLAYER or rid[:2] not in cfg["guitarset"]["players"]:
                raise ValueError("GuitarSet player 04 is protected")
            document = json.loads(archive.read(rid + ".jams"))
            layers = [a for a in document["annotations"] if a["namespace"] == "beat_position"]
            if len(layers) != 1:
                raise ValueError("Ambiguous beat layer: " + rid)
            result[rid] = sorted(float(event["time"]) for event in layers[0]["data"])
    return result


def beat_rows(segments, beats, rules):
    """Distance of the chord changes to the beats, as annotated and 0.2 s late.

    segments: {recording: [(start, end, id)]}. Recordings with a shorter beat are left out; one
    without a chord change stays in, without a distance.
    """
    rows = []
    for rid, times in sorted(beats.items()):
        period = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
        if period < rules["minimum_beat_seconds"] - 1e-6:
            continue
        changed = np.array(meters.change_times(segments.get(rid, [])))
        distances = [
            meters.beat_distance(changed + late, beats[rid])
            for late in (0.0, rules["put_in_shift"])
        ]
        rows.append(dict(recording=rid, beat=period, distance=distances[0], shifted=distances[1]))
    return rows


def beat_summary(rows, left_out, limit):
    """Shares of all rows: a recording without a chord change is neither within nor caught."""
    good = [r["distance"] is not None and r["distance"] <= limit for r in rows]
    caught = [r["shifted"] is not None and r["shifted"] > limit for r in rows]
    measurable = sum(r["distance"] is not None for r in rows)
    return dict(
        recordings=len(rows),
        left_out_for_a_short_beat=left_out,
        within=float(np.mean(good)) if rows else 0.0,
        shifts_caught=float(np.mean(caught)) if rows else 0.0,
        without_a_chord_change=len(rows) - measurable,
        among_recordings_with_a_chord_change=dict(
            within=sum(good) / measurable if measurable else None,
            shifts_caught=sum(caught) / measurable if measurable else None,
        ),
    )


# Part B --------------------------------------------------------------------------------------


def as_in_trial(result):
    """The trial gave a stretch without any chord the first step of the grid, about -3.02 s.

    The locked rules give it no value. One trial song (1106) has no chord of F's types at all.
    """
    timing = {}
    for name, found in result["timing"].items():
        whole, first, last = (
            float(meters.LAGS[0]) if found[key] is None else found[key]
            for key in ("offset", "first", "last")
        )
        timing[name] = dict(found, offset=whole, drift=last - first)
    return dict(result, timing=timing)


def passing(results, limits):
    centre = median_offset(results)
    held = passes(results, "as labelled", centre, limits)
    return {r["song"] for r, both in zip(results, held) if all(both)}


def code_check(cfg, clock, workers=None):
    """The trial again, exactly as it was, then the locked rules on the same 122 songs."""
    common.refuse_repeat(cfg, "B0")
    rules, trial = cfg["parts"]["B"], cfg["parts"]["B"]["trial"]
    songs, limits = common.TrainSongs(cfg, "billboard"), rules["timing_limits"]
    drawn = np.random.default_rng(trial["seed"]).choice(
        songs.ids, len(songs.ids) // 3, replace=False
    )
    if sorted(drawn.tolist()) != trial["songs"]:
        raise ValueError("The listed trial songs are not the draw of the note")
    found = {}
    for name, by_clock in (("as in the trial", True), ("locked rules", False)):
        tasks = [(songs, rid, rules, dict(by_clock=by_clock)) for rid in trial["songs"]]
        workers = workers or common.worker_count(cfg)
        found[name] = common.pooled(song, tasks, workers, f"trial songs, {name}", clock)
    found["as in the trial"] = [as_in_trial(r) for r in found["as in the trial"]]
    summary = {name: timing_summary(results, limits) for name, results in found.items()}
    # The trial drew the three intervals from one random stream, in this order.
    stream = np.random.default_rng(trial["interval_seed"])
    seventh = sevenths(by_song(found["as in the trial"]), rules["draws"], stream)
    first, expected = summary["as in the trial"], trial["expected"]
    measured = {
        "median offset": round(first["median_offset"], 3),
        "offset within": round(100 * first["offset_within"], 1),
        "drift within": round(100 * first["drift_within"], 1),
        "both within": round(100 * first["both_within"], 1),
        **{f"caught: {k}": round(100 * v, 1) for k, v in first["errors_caught"].items()},
    }
    for quality, value in seventh.items():
        measured[quality] = [
            round(value["separation"], 3),
            *(round(v, 3) for v in value["interval"]),
            value["songs"],
        ]
    differences = {k: [measured[k], v] for k, v in expected.items() if measured[k] != v}
    before, after = (passing(results, limits) for results in found.values())
    return common.write_receipt(
        cfg,
        "B0",
        "complete" if not differences else "DIFFERENT",
        clock,
        measured=measured,
        differences_measured_then_expected=differences,
        timing=summary,
        songs_that_pass_only_in_the_trial=sorted(before - after),
        songs_that_pass_only_by_the_locked_rules=sorted(after - before),
        sevenths=seventh,
    )


def test(name, value, limit, needs):
    return dict(
        test=name,
        value=value,
        limit=limit,
        holds=value is not None and value >= limit,
        needed_for=needs,
    )


def meter_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "B")
    common.require(cfg, "B0")
    rules, shared = cfg["parts"]["B"], cfg["shared"]
    workers = workers or common.worker_count(cfg)
    songs = {corpus: common.TrainSongs(cfg, corpus) for corpus in common.CORPORA}
    held = [rid for rid in songs["billboard"].ids if rid not in set(rules["trial"]["songs"])]
    if len(held) != rules["songs"]:
        raise ValueError(f"{len(held)} Billboard songs outside the trial, not {rules['songs']}")

    segments, _, recordings = load_guitarset(cfg)
    comping = [rid for rid in songs["guitarset"].ids if rid.endswith("_comp")]
    if len(comping) != recordings:
        raise ValueError("The GuitarSet cache and split list different chord recordings")
    chords = {}
    for s in segments:
        chords.setdefault(s["file"], []).append((s["start"], s["end"], encode(s["label"])))
    results = common.pooled(
        song, [(songs["billboard"], rid, rules, {}) for rid in held], workers, "Billboard", clock
    )
    medians, others = dict(billboard=median_offset(results)), {}
    for corpus, ids in (("guitarset", comping), ("swd", songs["swd"].ids)):
        tasks = [(songs[corpus], rid, rules, dict(with_errors=False)) for rid in ids]
        others[corpus] = common.pooled(song, tasks, workers, corpus, clock)
        medians[corpus] = median_offset(others[corpus])

    limits, need = rules["timing_limits"], rules["minimum"]
    timing = timing_summary(results, limits)
    ratios = by_song(results)
    real = sevenths(ratios, rules["draws"], shared["seed"])
    random = sevenths(shuffled(ratios, shared["seed"]), rules["draws"], shared["seed"])
    known = jazznet(cfg, rules)
    rows = beat_rows(chords, guitarset_beats(cfg, comping), rules)
    beat = beat_summary(rows, recordings - len(rows), rules["beat_distance"])

    tests = [
        test("offset", timing["offset_within"], need["offset_within"], "timing"),
        test("offset and drift", timing["both_within"], need["both_within"], "timing"),
        *(
            test("caught: " + name, share, need["errors_caught"], "timing")
            for name, share in timing["errors_caught"].items()
        ),
        test("beat meter, known good", beat["within"], need["beat_within"], "beats"),
        test("beat meter, shift caught", beat["shifts_caught"], need["beat_caught"], "beats"),
    ]
    for quality in TYPES:
        low, high = random[quality]["interval"] or (1.0, 0.0)
        tests += [
            test(f"{quality}, pop", real[quality]["separation"], need["separation"], quality),
            test(
                f"{quality}, known answers",
                known["all"][quality]["separation"],
                need["known_separation"],
                quality,
            ),
            dict(
                test=f"{quality}, shuffled labels",
                value=[low, high],
                limit="contains 0.50",
                holds=low <= 0.5 <= high,
                needed_for=quality,
            ),
        ]
    valid = {
        name: all(t["holds"] for t in tests if t["needed_for"] == name)
        for name in ("timing", "beats", *TYPES)
    }
    table = []
    for r in results:
        plain = r["timing"]["as labelled"]
        near = {
            k: all(meters.within(v, medians["billboard"], limits)) for k, v in r["timing"].items()
        }
        table.append(
            dict(
                song=r["song"],
                offset="" if plain["offset"] is None else round(plain["offset"], 4),
                drift="" if plain["drift"] is None else round(plain["drift"], 4),
                changes_first_third=plain["changes"][0],
                changes_last_third=plain["changes"][1],
                **{f"passes {k}": int(v) for k, v in near.items()},
                **{
                    f"separation {q}": (
                        round(meters.separation(r["ratios"][q]), 4) if r["ratios"][q] else ""
                    )
                    for q in TYPES
                },
            )
        )
    return common.write_receipt(
        cfg,
        "B",
        "complete",
        clock,
        needs=("B0",),
        rows=table,
        valid=valid,
        tests=tests,
        median_offsets=medians,
        songs={"billboard": len(results), **{c: len(r) for c, r in others.items()}},
        timing=timing,
        sevenths=dict(real=real, shuffled=random, jazznet=known),
        beats=beat,
        meter_seconds_per_song=float(np.mean([r["seconds"] for r in results])),
    )
