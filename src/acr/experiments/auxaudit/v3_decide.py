"""AUX-AUDIT-v3 part G: the outcome from the receipts of the other parts, first match wins."""

from acr.common.io import read_json
from acr.data.auxaudit import meters
from acr.experiments.auxaudit import v3_common as common
from acr.vocabulary import QUALITIES

SEVENTHS = tuple(meters.SEVENTHS)
KINDS = ("N", *QUALITIES)
ADMITTED = "candidate only: training on it needs its own locked protocol"


def total(songs, seconds, masked):
    """Songs, labelled hours and hours of kept sevenths. A masked type is ignored time."""
    hours = {k: sum(seconds[sid][k] for sid in songs) / 3600 for k in KINDS if k not in masked}
    return dict(
        songs=len(songs),
        labelled_hours=sum(hours.values()),
        sevenths_hours=sum(hours.get(q, 0.0) for q in SEVENTHS),
    )


def missed(found, minimum):
    return [name for name, limit in minimum.items() if found[name] < limit]


def decide(facts, minimum):
    """facts: what the parts found, see `collect`. Returns the outcome and its reasons."""
    if facts["stopped"]:
        return dict(outcome="INVALID", reasons=facts["stopped"])
    types, seconds, songs = facts["types"], facts["seconds"], facts["songs"]
    failed = [q for q in SEVENTHS if types[q]["failed"]]
    masked = [q for q in SEVENTHS if not types[q]["kept"]]
    kept = [sid for sid, result in songs.items() if result == "ok"]
    open_songs = [sid for sid, result in songs.items() if result == "INCONCLUSIVE"]
    left = total(kept, seconds, masked)
    at_best = total(kept + open_songs, seconds, failed)
    below, still_below = missed(left, minimum), missed(at_best, minimum)
    result = dict(
        left=left,
        masked_types=masked,
        missed_minimums=below,
        if_every_inconclusive_song_and_type_counted=at_best,
        minimums_missed_even_then=still_below,
    )
    p1, p2 = facts["P1_holds"], facts["P2_holds"]
    unclear = []
    if not facts["timing_valid"]:
        unclear.append("the sound timing meter is not valid")
    if facts["controls_valid"] is False:
        unclear.append("a pitch control is not valid")
    if p1 is False and facts["P1_excused"]:
        unclear.append("P1 fails, but RWC is close to Billboard train on F's chroma")
    if below and not still_below:
        unclear.append("missed only because of inconclusive songs or types: " + ", ".join(below))
    if unclear:
        return dict(outcome="INCONCLUSIVE", reasons=unclear, **result)
    against = []
    if p1 is False:
        against.append("P1 fails")
    if p2 is False:
        against.append("P2 fails")
    if below:
        against.append("minimum missed: " + ", ".join(below))
    if against:
        return dict(outcome="REJECT", reasons=against, **result)
    if masked:
        reasons = ["masked: " + ", ".join(masked), ADMITTED]
        return dict(outcome="ADMIT-WITH-MASK", reasons=reasons, **result)
    return dict(outcome="ADMIT", reasons=[ADMITTED], **result)


def song_results(tables):
    """{song: ok, REJECT or INCONCLUSIVE} and {song: seconds per kind} over parts C, D and E."""
    results, seconds = {}, {}
    for sid, row in tables["C"].items():
        results[sid], last = row["result"], row
        for part in ("D", "E"):
            later = tables[part].get(sid)
            if results[sid] == "ok" and later:
                state = later["result"]
                results[sid] = "ok" if state in ("OK", "SHIFTED", "ok") else state
                last = later if part == "D" else last
            elif results[sid] == "ok":
                raise ValueError(f"{sid} is missing in part {part}")
        seconds[sid] = {k: float(last[k]) for k in KINDS}
    return results, seconds


def stops(cfg):
    """Reasons of parts that were stopped by a pin or a file check."""
    found = []
    for part in "ABCDEF":
        path = common.receipt_path(cfg, part)
        if path.is_file():
            receipt = read_json(path)
            if receipt["status"] == "STOP":
                found.append(f"part {part}: {receipt['reason']}")
    return found


def collect(cfg):
    """(facts for `decide`, parts they came from)."""
    stopped = stops(cfg)
    if stopped:
        return dict(stopped=stopped), ()
    receipts = common.require(cfg, *"ABCDEF")
    tables = {
        part: (
            {r["song"]: r for r in common.read_table(receipts[part]["table"]["path"])}
            if "table" in receipts[part]
            else {}
        )
        for part in "CDE"
    }
    songs, seconds = song_results(tables)
    pitch = receipts["E"]
    return (
        dict(
            stopped=[],
            songs=songs,
            seconds=seconds,
            types=receipts["F"]["types"],
            timing_valid=receipts["B"]["valid"]["timing"],
            controls_valid=pitch["controls_valid"],
            P1_holds=pitch["P1"]["holds"] if pitch["songs"] else None,
            P1_excused=pitch["P1_excused_by_chroma"] if pitch["songs"] else False,
            P2_holds=pitch["P2"]["holds"] if pitch["songs"] else None,
        ),
        tuple("ABCDEF"),
    )


def decide_part(cfg, clock, workers=None):
    common.refuse_repeat(cfg, "G")
    facts, parts = collect(cfg)
    found = decide(facts, cfg["parts"]["G"]["minimum"])
    results = list(facts.get("songs", {}).values())
    return common.write_receipt(
        cfg,
        "G",
        "complete",
        clock,
        needs=parts,
        **found,
        song_results={r: results.count(r) for r in ("ok", "REJECT", "INCONCLUSIVE")},
        licence=cfg["shared"]["rwc"]["licence"],
    )
