"""AUX-AUDIT-v1.2.1 note-range rules for jazznet (R1-R5), from the shipped MIDI only.

R1: a labelled segment is X when a note above 116 (G#8) sounds during its span.
R2: a clip with any MIDI note number above 127 is X as a whole.
R3: byte-identical audio with the same span and set shares its twin's exclusion.
R4: the exclusion is permanent (`range_excluded.csv`), also for any later training list.
R5: K1 files come only from files whose scored segments stay within 26-110.
"""

from collections import Counter

from acr.data.auxaudit import pitch

RULES = ("R1", "R2", "R3")


def segment_notes(notes, start, end):
    """Lowest/highest note sounding in [start, end) and the highest note of the whole clip."""
    sounding = [n[2] for n in notes if n[0] < end - 1e-6 and n[1] > start + 1e-6]
    if not sounding:
        raise ValueError(f"No MIDI note sounds in the labelled span {start}-{end}")
    return dict(low=min(sounding), high=max(sounding), clip_high=max(n[2] for n in notes))


def identity(s):
    return s["audio"], s["start"], s["end"], s["set"]


def exclude(segments, limits):
    """(kept, excluded). Excluded segments get `rules` (all that apply) and `twin`."""
    direct, source = {}, {}
    for s in segments:
        rules = []
        if s["high"] > limits["R1_highest_note"]:
            rules.append("R1")
        if s["clip_high"] > limits["R2_highest_midi_number"]:
            rules.append("R2")
        if rules:
            direct[s["key"]] = rules
            source.setdefault(identity(s), s["key"])
    kept, excluded = [], []
    for s in segments:
        twin = source.get(identity(s))
        if s["key"] in direct:
            excluded.append(dict(s, rules=direct[s["key"]], twin=""))
        elif twin is not None:
            excluded.append(dict(s, rules=["R3"], twin=twin))
        else:
            kept.append(s)
    return kept, excluded


def require_within(segments):
    """Replaces v1.2's W2 stop: every remaining segment must be visible to the feature."""
    low, high = pitch.MIDI_RANGE
    bad = [s["key"] for s in segments if s["low"] < low or s["high"] > high]
    if bad:
        raise ValueError(f"{len(bad)} scored segments leave MIDI {low}-{high}: {bad[:3]}")


def k1_eligible(pool, limits):
    """R5: files whose every scored segment stays within the K1 note range."""
    low, high = limits["K1_note_range"]
    return {
        name: group
        for name, group in pool.items()
        if all(low <= s["low"] and s["high"] <= high for s in group)
    }


def hours(segments):
    return round(sum(s["end"] - s["start"] for s in segments) / 3600, 6)


def size(segments):
    return dict(
        segments=len(segments),
        chord_clips=sum(s["type"] == "chord-clip" for s in segments),
        progression_chords=sum(s["type"] == "progression" for s in segments),
        files=len({s["file"] for s in segments}),
        hours=hours(segments),
    )


def account(segments, kept, excluded):
    """Counts and hours: every segment a rule matches, and what each adds in order R1, R2, R3."""
    return dict(
        before=size(segments),
        matched_by_rule={r: size([s for s in excluded if r in s["rules"]]) for r in RULES},
        added_by_rule={r: size([s for s in excluded if s["rules"][0] == r]) for r in RULES},
        excluded=size(excluded),
        remaining=size(kept),
        remaining_hours=hours(kept),
    )


def clip_counts(clips, limits):
    """Whole-clip counts over every audio file. `clips`: (type, lowest note, highest note)."""
    result = Counter()
    low, high = limits["K1_note_range"]
    for kind, bottom, top in clips:
        result[f"{kind}_clips"] += 1
        result[f"{kind}_above_116"] += top > limits["R1_highest_note"]
        result[f"{kind}_above_127"] += top > limits["R2_highest_midi_number"]
        result[f"{kind}_all_notes_within_{low}_{high}"] += low <= bottom and top <= high
    return dict(sorted(result.items()))


def pessimistic_p1(p1, excluded):
    """Not gated: the P1 share when every excluded segment (twins once) counts as a loss."""
    lost = len({identity(s) for s in excluded})
    total = p1["segments"] + lost
    return dict(
        gated=False,
        excluded_segments_counted_once=lost,
        segments=total,
        wins=p1["wins"],
        win_share=p1["wins"] / total if total else None,
    )


def excluded_rows(excluded):
    return [
        dict(
            key=s["key"],
            file=s["file"],
            label=s["label"],
            start_s=round(s["start"], 6),
            end_s=round(s["end"], 6),
            highest_note=s["high"],
            highest_note_in_clip=s["clip_high"],
            rule="+".join(s["rules"]),
            twin=s["twin"],
        )
        for s in excluded
    ]
