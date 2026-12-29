"""AUX-AUDIT-v4 section 6: the outcome of one dataset, first match wins."""

from acr.common.io import read_json
from acr.data.auxaudit import played
from acr.experiments.auxaudit import v4_common as common
from acr.experiments.auxaudit import v4_data
from acr.experiments.auxaudit.v3_audit import KINDS

LISTED = "on the list for the combined training, which needs its own locked protocol"
NOT_LISTED = "not on the list"


def total(recordings, facts, masked, main):
    """Pieces and hours, each piece counted once as the mean of its recordings.

    A masked type is ignored time, so it leaves the labelled hours as well.
    """
    by_piece = {}
    for rid in recordings:
        by_piece.setdefault(facts["pieces"][rid], []).append(facts["seconds"][rid])
    hours = {
        kind: sum(sum(s[kind] for s in group) / len(group) for group in by_piece.values()) / 3600
        for kind in KINDS
        if kind not in masked
    }
    return dict(
        pieces=len(by_piece),
        labelled_hours=sum(hours.values()),
        sevenths_hours=sum(hours.get(q, 0.0) for q in main),
        main_types_kept=sum(q not in masked for q in main),
    )


def missed(found, minimum):
    return [name for name, limit in minimum.items() if found[name] < limit]


def decide(facts, main, minimum):
    """facts: see `collect`. Returns the outcome, its reasons and what is left."""
    if facts["stopped"]:
        return dict(outcome="INVALID", reasons=facts["stopped"])
    types, results = facts["types"], facts["results"]
    masked = [q for q in types if not types[q]["kept"]]
    failed = [q for q in types if types[q]["failed"]]
    kept = [rid for rid, result in results.items() if result == "ok"]
    undecided = [rid for rid, result in results.items() if result == "INCONCLUSIVE"]
    left = total(kept, facts, masked, main)
    at_best = total(kept + undecided, facts, failed, main)
    below, still_below = missed(left, minimum), missed(at_best, minimum)
    result = dict(
        left=left,
        masked_types=masked,
        missed_minimums=below,
        if_every_inconclusive_recording_and_type_counted=at_best,
        minimums_missed_even_then=still_below,
    )
    unclear = [name + " is not valid" for name, valid in facts["checks"].items() if not valid]
    if facts["P1"] == "undecided":
        unclear.append("P1 is undecided")
    if below and not still_below:
        unclear.append(
            "missed only because of inconclusive recordings or types: " + ", ".join(below)
        )
    if unclear:
        return dict(outcome="INCONCLUSIVE", reasons=[*unclear, NOT_LISTED], **result)
    against = [name + " fails" for name in ("P1", "P2") if facts[name] in ("fail", False)]
    thirds = [q for q in main if types[q]["third"] == "fail"]
    against += ["the third fails for " + ", ".join(thirds)] if thirds else []
    against += ["minimum missed: " + ", ".join(below)] if below else []
    if against:
        return dict(outcome="REJECT", reasons=[*against, NOT_LISTED + ", closed"], **result)
    masked_main = [q for q in main if q in masked]
    if masked_main:
        reasons = ["ignored: " + ", ".join(masked_main), LISTED]
        return dict(outcome="ADMIT-WITH-MASK", reasons=reasons, **result)
    return dict(outcome="ADMIT", reasons=[LISTED], **result)


def recording_results(tables):
    """{recording: ok, REJECT or INCONCLUSIVE}: the first part that does not let it through."""
    results = {}
    for rid, row in tables["C"].items():
        results[rid] = row["result"]
        for part in "DE":
            if results[rid] == "ok":
                if rid not in tables[part]:
                    raise ValueError(f"{rid} is missing in part {part}")
                results[rid] = tables[part][rid]["result"]
    return results


def stops(cfg, dataset):
    """Reasons of parts that a pin or file check has stopped."""
    found = []
    for part in ("download", *"ACDEF"):
        path = common.receipt_path(cfg, part, dataset)
        if path.is_file():
            receipt = read_json(path)
            if receipt["status"] == "STOP":
                found.append(f"part {part}: {receipt['reason']}")
    return found


def collect(receipts, needs, piece):
    """What `decide` needs to know, from the receipts of every part."""
    tables = {part: common.table_rows(receipts[part]) for part in "CDE"}
    results = recording_results(tables)
    nothing = dict.fromkeys(KINDS, 0.0)
    seconds = {
        rid: {k: float(tables["D"][rid][k]) for k in KINDS} if rid in tables["D"] else nothing
        for rid in results
    }
    pitch, valid = receipts["E"], receipts["B"]["valid"]
    checks = {f"meter '{name}'": valid.get(name) is True for name in needs}
    checks |= {f"control {name}": entry["valid"] for name, entry in pitch["controls"].items()}
    return dict(
        stopped=[],
        results=results,
        seconds=seconds,
        pieces={rid: piece(rid) for rid in results},
        types=receipts["F"]["types"],
        checks=checks,
        P1=pitch["P1"]["verdict"],
        P2=pitch["P2"]["holds"],
    )


def decide_part(cfg, dataset, clock, workers=None):
    """INVALID is no verdict: its receipt says STOP, so the part can be repeated after a fix."""
    common.refuse_repeat(cfg, "G", dataset)
    stopped, spec = stops(cfg, dataset), cfg["datasets"][dataset]
    if stopped:
        facts, rows = dict(stopped=stopped, results={}), None
    else:
        receipts = common.gate(cfg, "G", dataset)
        data = v4_data.open_dataset(cfg, dataset, verify=False)
        facts = collect(receipts, spec["needs"], data.piece)
        timed = common.table_rows(receipts["D"])
        rows = [
            dict(
                recording=rid,
                piece=facts["pieces"][rid],
                result=result,
                move=timed[rid]["move"] if rid in timed else "",
            )
            for rid, result in facts["results"].items()
        ]
    found = decide(facts, spec["main_types"], spec["minimum"])
    results = list(facts["results"].values())
    return common.write_receipt(
        cfg,
        "G",
        "STOP" if stopped else "complete",
        dataset,
        clock,
        rows=rows,
        **found,
        minimum=spec["minimum"],
        types_with_a_rule=list(played.THIRD),
        recordings={name: results.count(name) for name in ("ok", "REJECT", "INCONCLUSIVE")},
        licence=spec["licence"],
    )
