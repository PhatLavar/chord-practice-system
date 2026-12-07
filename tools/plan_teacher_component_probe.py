"""Plan a bounded frozen train/dev component probe without model inference."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

from acr.data.event_target_policy import paired_rows
from acr.data.event_tokens import decode_events
from acr.data.multicorpus import read
from acr.vocabulary import QUALITIES
from verify_frontends import checksum, safe_members


def run():
    output = Path("reports/baselines/e-augmentation/component-probe-plan.json")
    if output.exists():
        raise FileExistsError("Preserve completed plan")
    archive = Path("runs/imports/b16-e-target-policy-full-prefix-seed20261119-results.zip")
    audit = read("reports/baselines/e-augmentation/b16-result.json")
    assert audit["status"] == "passed" and checksum(archive) == audit["results_sha256"]
    result = dict(
        protocol="frozen-component-probe-plan-v1",
        inference=False,
        training=False,
        archive_sha256=checksum(archive),
        seed=20261119,
        per_cell_cap=2,
        source_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        sampling="Match corpus/quality/root/first-or-later; cap two events per partition per cell, at most one per recording within a cell. SHA ordering before inference.",
        corpora={},
    )
    with zipfile.ZipFile(archive) as z:
        root = safe_members(z)
        for corpus in ("guitarset", "swd"):
            prefix = root + f"inputs/data/processed/e-augmentation/full/{corpus}/"
            refs = json.loads(z.read(prefix + "references.json"))
            index = json.loads(z.read(prefix + "index.json"))
            rows = paired_rows(index, refs)["strict"]
            cells = {part: defaultdict(list) for part in rows}
            counts = {part: Counter() for part in rows}
            for part, pool in rows.items():
                for row in pool:
                    if row["tokens"] is None:
                        continue
                    for event, (_, _, label) in enumerate(
                        decode_events(row["tokens"], row["duration"], vocabulary_size=289)
                    ):
                        if label <= 0:
                            continue
                        quality = QUALITIES[(label - 1) % 14]
                        pitch = (label - 1) // 14
                        phase = "first" if event == 0 else "later"
                        counts[part][quality] += 1
                        item = dict(
                            recording=row["recording"],
                            crop=row["crop"],
                            event=event,
                            root=pitch,
                            quality=quality,
                            phase=phase,
                            root_logit_position=1 + event * 3,
                            quality_logit_position=2 + event * 3,
                            strict_tokens_sha256=hashlib.sha256(
                                json.dumps(row["tokens"]).encode()
                            ).hexdigest(),
                        )
                        item["selection_sha256"] = hashlib.sha256(
                            json.dumps([20261119, corpus, part, item], sort_keys=True).encode()
                        ).hexdigest()
                        cells[part][f"{quality}/{pitch}/{phase}"].append(item)
            matched, missing = {}, {}
            for key in sorted(set(cells["train"]) | set(cells["validation"])):
                candidates = {}
                for part in rows:
                    unique = {}
                    for row in sorted(cells[part][key], key=lambda r: r["selection_sha256"]):
                        unique.setdefault(row["recording"], row)
                    candidates[part] = list(unique.values())
                n = min(2, len(candidates["train"]), len(candidates["validation"]))
                if n:
                    matched[key] = {part: candidates[part][:n] for part in rows}
                else:
                    missing[key] = {part: len(candidates[part]) for part in rows}
            assert all(len(v["train"]) == len(v["validation"]) for v in matched.values())
            selected = {part: [r for cell in matched.values() for r in cell[part]] for part in rows}
            for part, events in selected.items():
                assert len({(r["recording"], r["crop"], r["event"]) for r in events}) == len(events)
            result["corpora"][corpus] = dict(
                raw_known_event_support={q: {p: counts[p][q] for p in rows} for q in QUALITIES},
                matched_cells=matched,
                unmatched_cells=missing,
                selected_events_per_partition={p: len(v) for p, v in selected.items()},
                selected_crops_per_partition={
                    p: len({(r["recording"], r["crop"]) for r in v}) for p, v in selected.items()
                },
                selected_recordings_per_partition={
                    p: len({r["recording"] for r in v}) for p, v in selected.items()
                },
            )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for corpus, value in result["corpora"].items():
        print(
            corpus,
            value["selected_events_per_partition"],
            value["selected_crops_per_partition"],
            "matched cells",
            len(value["matched_cells"]),
        )


if __name__ == "__main__":
    run()
