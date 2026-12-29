"""AUX-AUDIT-v4 part B: every meter is tested on trusted recordings before a candidate is opened.

JAAH, SWD train, RWC-Pop's labels with its MIDI, and GuitarSet train. Each test has its limit in the
config; the numbers of the note's section 10 are compared and never tuned to.
"""

import numpy as np

from acr.data import clip_cache
from acr.data.auxaudit import meters, played, rwc
from acr.experiments.auxaudit import pitch_check, v3_audit, v3_common, v3_meters
from acr.experiments.auxaudit import v4_common as common
from acr.experiments.auxaudit.v3_common import pooled
from acr.experiments.f_aam import mixes

PART = common.METERS


# One recording -------------------------------------------------------------------------------


def with_errors(times, chroma, y, rules):
    """Timing with the labels as they are and with every put-in error."""
    versions = {
        "as labelled": y,
        **played.timing_errors(times, y, rules["stretch_ends_late_seconds"]),
    }
    minimum = rules["minimum_changes_per_third"]
    return {k: meters.timing(times, chroma, labels, minimum) for k, labels in versions.items()}


def sound_task(task):
    """Timing by sound, seventh pairs, and the chord segments on F's chroma."""
    songs, name, rules = task
    times, x, y = songs[name]
    found = meters.profiles(
        meters.energy(x), y, float(np.median(np.diff(times))), rules["segment_seconds"]
    )
    return dict(
        song=name,
        timing=with_errors(times, meters.shape(x), y, rules),
        ratios={q: meters.pairs(found, q, rules["segments_per_side"]) for q in v3_meters.TYPES},
        segments=played.chroma_segments(name, x[::2], y[::2], clip_cache.FRAME_SECONDS),
    )


def pitch_task(task):
    """Best pitch of one recording after moving its labels by the median offset of its set."""
    songs, name, median = task
    times, x, y = songs[name]
    return played.own_pitch(times, meters.shape(x), y, median)


def notes_task(task):
    """RWC-Pop: the notes rule, timing by notes, and MIDI against the sound, for one song."""
    notes, sid, rules, chroma_path = task
    duration = notes.duration(sid)
    segments, band = rwc.segments(notes.chords(sid), duration), notes.band(sid)
    frames = int(duration / played.STEP) + 1
    times, y = np.arange(frames) * played.STEP, played.frame_labels(segments, frames)
    track, count = played.chord_track(band, frames), np.zeros((frames, 12))
    for start, end, midi_pitch, *_ in band:
        a, b = np.searchsorted(times, [start, max(end, start + 1e-3)])
        count[a:b, midi_pitch % 12] += 1
    vectors = played.note_vectors(track, segments)
    with np.load(chroma_path, allow_pickle=False) as data:
        chroma = meters.shape(data["x"])
    return dict(
        song=sid,
        tally=played.tally(vectors),
        segments=played.note_segments(sid, vectors),
        timing=with_errors(times, played.unit(track), y, rules),
        band=with_errors(times, played.unit(count - count.min(axis=1, keepdims=True)), y, rules),
        fit=played.notes_fit(track, chroma),
    )


def tuning_task(task):
    """Error in cents of the tuning meter for every put-in detuning.

    A recording is detuned by telling the meter a sample rate that is 2^(cents / 1200) as high.
    """
    source, cents = task
    samples, rate = mixes.decode(pitch_check.read_audio(source))
    samples = samples.mean(axis=1)
    plain = played.tuning(samples, rate)
    return [played.apart(played.tuning(samples, rate * 2 ** (c / 1200)), plain + c) for c in cents]


# Summaries -----------------------------------------------------------------------------------


def wins(segments):
    return pitch_check.p1(pitch_check.scored_rows(segments), 0)["win_share"]


def wrong_wins(segments, seeds):
    """Win shares with v3's wrong-label draw, one per seed, and segments without a wrong label."""
    usable = drawable(segments)
    shares = [wins(pitch_check.wrong_pairs(usable, seed)) for seed in seeds]
    return shares, len(segments) - len(usable)


def drawable(segments):
    """Segments for which another recording has the same chord type on other notes."""
    known = {}
    for s in segments:
        known.setdefault(s["type"], set()).add((s["file"], s["set"]))
    return [
        s for s in segments if any(f != s["file"] and c != s["set"] for f, c in known[s["type"]])
    ]


def dealt(segments, seed):
    """Labels dealt out inside each recording: harder, reported only."""
    rng, result = np.random.default_rng(seed), []
    for group in pitch_check.by_file(segments).values():
        order = rng.permutation(len(group))
        result += [dict(s, set=group[j]["set"]) for s, j in zip(group, order)]
    return wins(result)


def halves(results):
    """Odd and even RWC songs, as in the note."""
    odd = [r for r in results if int(r["song"][-3:]) % 2]
    return dict(odd=odd, even=[r for r in results if not int(r["song"][-3:]) % 2])


FALSE_CLAIMS = tuple((q, "claimed as " + c) for q, cs in played.FALSE.items() for c in cs)


def notes_rule(results):
    """{odd, even: {(type, claim): share}} of the one chord-playing track."""
    return {
        half: {key: found["share"] for key, found in played.pool([r["tally"] for r in rs]).items()}
        for half, rs in halves(results).items()
    }


def judged_share(results):
    pooled_time = [r["tally"][k] for r in results for k in r["tally"] if k[1] == "time"]
    return sum(h for _, h in pooled_time) / sum(s for s, _ in pooled_time)


# Part B --------------------------------------------------------------------------------------


def test(name, value, limit, meter, at_least=True):
    holds = value is not None and (value >= limit if at_least else value <= limit)
    return dict(test=name, value=value, limit=limit, holds=bool(holds), needed_for=meter)


def timing_tests(name, summary, rules, meter):
    limit = rules["minimum"]
    caught = summary["errors_caught"].items()
    return [
        test(f"{name}: pass both limits", summary["both_within"], limit["good_recordings"], meter),
        *(test(f"{name}: caught, {k}", v, limit["errors_caught"], meter) for k, v in caught),
    ]


def notes_tests(shares, rules):
    """True labels and false claims, in both halves of the songs. `min7` false: a plain `min`."""
    low, high, tests = rules["minimum"]["notes_true"], rules["maximum"]["notes_false"], []
    for half, found in shares.items():
        for quality in played.THIRD:
            for claim, limit, at_least in (("third", low, True), ("third flipped", high, False)):
                value = found.get((quality, claim))
                name = f"{quality}, {claim}, {half} songs"
                tests.append(test(name, value, limit, "notes: third", at_least))
        for quality in played.SEVENTH:
            value = found.get((quality, "seventh"))
            tests.append(test(f"{quality}, seventh, {half} songs", value, low, "notes: " + quality))
        for quality, claim in FALSE_CLAIMS:
            meter = "notes: " + claim.removeprefix("claimed as ")
            name = f"{quality} {claim}, {half} songs"
            tests.append(test(name, found.get((quality, claim)), high, meter, False))
    return tests


def meter_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, PART)
    old, own = cfg["v3"], cfg["parts"]["B"]
    rules = dict(old["parts"]["B"], **own)
    limits, minimum, maximum = rules["timing_limits"], own["minimum"], own["maximum"]
    workers = workers or v3_common.worker_count(cfg)
    before = v3_common.require(old, "B")["B"]["valid"]

    # By sound: JAAH and SWD train.
    sets = dict(jaah=common.Jaah(cfg), swd=v3_common.TrainSongs(old, "swd"))
    sound, timing, own_pitches, tests = {}, {}, {}, []
    for name, songs in sets.items():
        tasks = [(songs, rid, rules) for rid in songs.ids]
        sound[name] = pooled(sound_task, tasks, workers, f"by sound, {name}", clock)
        timing[name] = v3_meters.timing_summary(sound[name], limits)
        tests += timing_tests(f"timing by sound, {name}", timing[name], rules, f"timing: {name}")
        tasks = [(songs, rid, timing[name]["median_offset"]) for rid in songs.ids]
        found = pooled(pitch_task, tasks, workers, f"own pitch, {name}", clock)
        own_pitches[name] = dict(own=found.count(0), recordings=len(found))
        share = found.count(0) / len(found)
        tests.append(
            test(f"own pitch fits best, {name}", share, minimum["own_pitch"], f"pitch: {name}")
        )

    # By notes: RWC-Pop.
    annotations, chroma = v3_audit.Annotations(old), v3_audit.work_folder(old, "songs")
    tasks = [
        (annotations, sid, rules, str(chroma / (sid + ".npz"))) for sid in v3_audit.song_ids(old)
    ]
    notes = pooled(notes_task, tasks, workers, "by notes, RWC-Pop", clock)
    band = [dict(r, timing=r["band"]) for r in notes]
    timing["notes"] = v3_meters.timing_summary(notes, limits)
    timing["notes, whole band"] = v3_meters.timing_summary(band, limits)
    timing["notes, odd songs"] = v3_meters.timing_summary(halves(notes)["odd"], limits)
    for name in ("notes", "notes, whole band"):
        tests += timing_tests(f"timing by {name}", timing[name], rules, "timing: notes")
    shares = notes_rule(notes)
    tests += notes_tests(shares, rules)

    # Wrong labels.
    segments = dict(
        notes=[s for r in notes for s in r["segments"]],
        chroma=[s for r in sound["swd"] for s in r["segments"]],
    )
    wrong, true = {}, {k: wins(v) for k, v in segments.items()}
    for name, group in segments.items():
        wrong[name], none = wrong_wins(group, own["wrong_label_seeds"])
        if none:
            raise ValueError(f"{none} segments have no possible wrong label")
    tests.append(
        test(
            "wrong labels by notes",
            max(wrong["notes"]),
            maximum["wrong_notes"],
            "wrong: notes",
            at_least=False,
        )
    )
    value = max(wrong["chroma"])
    tests.append(
        dict(
            test("wrong labels on chroma", value, maximum["wrong_chroma"], "wrong: chroma"),
            holds=value < maximum["wrong_chroma"],
        )
    )

    # `7` by sound: v3's own limits, on pop in v3 and on SWD here.
    ratios, seed = v3_meters.by_song(sound["swd"]), old["shared"]["seed"]
    real = v3_meters.sevenths(ratios, rules["draws"], seed)
    dealt_out = v3_meters.sevenths(v3_meters.shuffled(ratios, seed), rules["draws"], seed)
    low, high = dealt_out["7"]["interval"]
    tests += [
        dict(test="7 by sound in v3", value=before["7"], limit=True, holds=before["7"] is True),
        test("7 by sound, swd", real["7"]["separation"], rules["minimum"]["separation"], ""),
        dict(
            test="7 by sound, swd, shuffled labels",
            value=[low, high],
            limit="contains 0.50",
            holds=low <= 0.5 <= high,
        ),
    ]
    for row in tests[-3:]:
        row["needed_for"] = "sound: 7"

    # Tuning: GuitarSet train.
    spec = own["tuning"]
    files = pitch_check.load_guitarset(old)[1]
    if any(name[:2] == v3_common.PROTECTED_PLAYER for name in files):
        raise ValueError("GuitarSet player 04 is protected")
    names = np.random.default_rng(spec["seed"]).choice(
        sorted(files), spec["recordings"], replace=False
    )
    tasks = [(files[name], spec["cents"]) for name in names]
    off = np.array(pooled(tuning_task, tasks, workers, "tuning, GuitarSet", clock))
    share = float((off <= spec["within_cents"]).mean())
    tests.append(test("tuning within 5 cents", share, minimum["tuning"], "tuning"))

    valid = {}
    for row in tests:
        valid[row["needed_for"]] = valid.get(row["needed_for"], True) and row["holds"]
    fits = [r["fit"] for r in notes]
    near = [abs(seconds) <= cfg["parts"]["C"]["notes_fit_seconds"] for seconds, _ in fits]
    measured = compared(timing, shares, true, wrong, real, own_pitches, off, segments)
    for half, results in halves(notes).items():
        measured[f"judged, {half} songs"] = percent(judged_share(results))
    measured["dealt inside, notes"] = percent(dealt(segments["notes"], 1))
    measured["dealt inside, chroma"] = percent(dealt(segments["chroma"], 1))
    measured["pitch share, jaah"] = percent(wins([s for r in sound["jaah"] for s in r["segments"]]))
    expected = own["expected"]
    return common.write_receipt(
        cfg,
        PART,
        "complete",
        clock=clock,
        rows=table(sound, notes),
        valid=valid,
        tests=tests,
        measured=measured,
        differences_measured_then_section_10={
            k: [measured.get(k), v] for k, v in expected.items() if measured.get(k) != v
        },
        timing=timing,
        notes_rule={h: {" ".join(k): v for k, v in f.items()} for h, f in shares.items()},
        sevenths_by_sound_swd=dict(real=real, shuffled=dealt_out),
        tuning=dict(measurements=off.size, worst_cents=float(off.max())),
        reported_only=dict(
            midi_against_sound_rwc=dict(
                songs=len(fits),
                within_limit=float(np.mean(near)),
                own_pitch=float(np.mean([shift == 0 for _, shift in fits])),
                median_seconds=float(np.median([seconds for seconds, _ in fits])),
            )
        ),
    )


def percent(value):
    return round(100 * value, 1)


def compared(timing, shares, true, wrong, real, own_pitches, off, segments):
    """The numbers of section 10, rounded as they are written there."""
    result = {}
    for key, name in (("jaah", "jaah"), ("swd", "swd"), ("notes, whole band", "whole band")):
        result[f"timing, {name}"] = percent(timing[key]["both_within"])
        for error, caught in timing[key]["errors_caught"].items():
            result[f"timing, {name}, {error}"] = percent(caught)
    result["timing, one track, odd songs"] = percent(timing["notes, odd songs"]["both_within"])
    result["median offset, jaah"] = round(timing["jaah"]["median_offset"], 3)
    result["median offset, swd"] = round(timing["swd"]["median_offset"], 3)
    result["median offset, whole band"] = round(timing["notes, whole band"]["median_offset"], 3)
    for half, found in shares.items():
        for (quality, claim), value in found.items():
            if quality in played.THIRD and claim not in ("time", "both"):
                result[f"{quality}, {claim}, {half} songs"] = percent(value)
    for name in ("notes", "chroma"):
        result[f"true labels, {name}"] = percent(true[name])
        result[f"wrong labels, {name}"] = [percent(v) for v in wrong[name]]
        result[f"segments, {name}"] = len(segments[name])
    result["7 by sound, swd"] = [
        round(real["7"]["separation"], 3),
        *(round(v, 3) for v in real["7"]["interval"]),
        real["7"]["songs"],
    ]
    for name, found in own_pitches.items():
        result[f"own pitch, {name}"] = [found["own"], found["recordings"]]
    result["tuning, share within 5 cents"] = percent(float((off <= 5).mean()))
    result["tuning, worst cents"] = round(float(off.max()), 1)
    return result


def table(sound, notes):
    """Numbers per recording: offset, drift, and which versions pass is in the summaries."""
    rows = []
    for name, results in (*sound.items(), ("rwc notes", notes)):
        for r in results:
            plain = r["timing"]["as labelled"]
            rows.append(
                dict(
                    set=name,
                    recording=r["song"],
                    offset="" if plain["offset"] is None else round(plain["offset"], 4),
                    drift="" if plain["drift"] is None else round(plain["drift"], 4),
                    segments=len(r["segments"]),
                    wins=sum(x["win"] for x in pitch_check.scored_rows(r["segments"])),
                )
            )
    return rows
