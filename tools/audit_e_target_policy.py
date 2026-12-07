"""Read-only strict/base-quality target comparison on the verified B14 references."""

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import mir_eval

from acr.data.event_tokens import encode_events
from acr.data.guitarset.event_crops import canonical_intervals, crop_events
from acr.data.guitarset.labels import map_symbol
from acr.data.multicorpus import read, recording_roles
from acr.data.teacher_recipes import tokens_for_crop
from acr.vocabulary import QUALITIES, chord_label
from verify_frontends import checksum, safe_members


def base_label(symbol):
    """Author-style base quality with explicit X/unsupported safeguards, not a trainer."""
    if symbol in ("N", "X"):
        return 0 if symbol == "N" else -100
    root, _, _ = mir_eval.chord.encode(symbol)
    _, quality, _, _ = mir_eval.chord.split(symbol, reduce_extended_chords=True)
    if quality not in QUALITIES:
        return -100
    assert 0 <= root < 12
    return 1 + int(root) * 14 + QUALITIES.index(quality)


def self_check():
    for symbol in ("C:maj", "D:min7", "F#:hdim7", "N", "X"):
        assert base_label(symbol) == map_symbol(symbol)["complete"]
    assert map_symbol("C:7(*5)")["complete"] == -100
    assert chord_label(base_label("C:7(*5)")) == "C:7"
    assert chord_label(map_symbol("C:maj(*3,2)")["complete"]) == "C:sus2"
    assert chord_label(base_label("C:maj(*3,2)")) == "C:maj"
    assert chord_label(base_label("C:9")) == "C:7"
    assert base_label("C:5") == -100
    assert map_symbol("C:(3,5)")["complete"] > 0 and base_label("C:(3,5)") < 0
    try:
        base_label("invalid chord")
    except mir_eval.chord.InvalidChordException:
        pass
    else:
        raise AssertionError("Malformed symbols must fail")


def run():
    self_check()
    output = Path("reports/baselines/e-augmentation/target-policy-audit.json")
    if output.exists():
        raise FileExistsError("Preserve completed target-policy audit")
    archive = Path("runs/imports/b6-e-augmentation-seed20261119-results.zip")
    verified = read("reports/baselines/e-augmentation/result-verification.json")
    assert verified["status"] == "passed" and checksum(archive) == verified["results_sha256"]
    pin = read("reports/baselines/ted-source.json")
    source = Path("runs/external/ACR_seq2seq/full_train/dataset.py")
    assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == (
        pin["file_sha256_lf"]["full_train/dataset.py"]
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    report = dict(
        scope="Read-only target sensitivity; no cache, trainer, checkpoint or reference rewrite.",
        results_sha256=verified["results_sha256"],
        author_commit=pin["commit"],
        author_loader_sha256_lf=pin["file_sha256_lf"]["full_train/dataset.py"],
        mir_eval=mir_eval.__version__,
        auditor_sha256_lf=hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        loader_parse_passed=isinstance(tree, ast.Module),
        self_checks_passed=True,
        candidate_policy="Keep every strict known/N label; only strict unknown symbols may use a supported base quality. Explicit X and annotation gaps stay X.",
        unconditional_base_is_diagnostic_only=True,
        corpora={},
        limitations=[
            "Base projection matches the observed loader's root/quality operations, not its complete dataset pipeline.",
            "Explicit X/unsupported qualities remain X; the public template does not implement this safeguard.",
            "No recognition gain or causal explanation of EOS is established by label coverage.",
        ],
    )
    with zipfile.ZipFile(archive) as z:
        root = safe_members(z)
        for corpus in ("guitarset", "swd"):
            prefix = root + f"inputs/data/processed/e-augmentation/full/{corpus}/"
            refs = json.loads(z.read(prefix + "references.json"))
            index = json.loads(z.read(prefix + "index.json"))
            roles = recording_roles(corpus)
            assert set(refs) == set(roles)
            rows = defaultdict(Counter)
            symbols = defaultdict(Counter)
            crops = defaultdict(Counter)
            invalid = defaultdict(list)
            for rid, ref in refs.items():
                part = roles[rid]
                strict, _ = canonical_intervals(ref["events"], ref["duration"])
                candidate = [dict(row) for row in strict]
                # Match annotation spans after the same seam/end corrections; gaps retain X.
                annotations = iter(ref["events"])
                for original, changed in zip(strict, candidate, strict=True):
                    if original["quality"] == "gap":
                        continue
                    event = next(annotations)
                    symbol = event["value"]
                    a, raw_base = original["label"], base_label(symbol)
                    # Preserve exact pitch-set matches, including explicit SWD degree syntax.
                    b = a if a >= 0 else raw_base
                    assert a < 0 or a == b
                    changed["label"] = b
                    seconds = original["end"] - original["start"]
                    rows[part]["annotated_seconds"] += seconds
                    rows[part]["strict_X_seconds"] += seconds * (a < 0)
                    rows[part]["base_X_seconds"] += seconds * (b < 0)
                    rows[part]["unconditional_base_X_seconds"] += seconds * (raw_base < 0)
                    rows[part]["protected_exact_label_seconds"] += seconds * (
                        a >= 0 and a != raw_base
                    )
                    category = (
                        "unchanged"
                        if a == b
                        else (
                            "X_to_known"
                            if a < 0 and b >= 0
                            else "known_to_X" if b < 0 else "known_to_different_known"
                        )
                    )
                    rows[part][category + "_seconds"] += seconds
                    symbols[part][symbol, a, b, category] += seconds
                assert next(annotations, None) is None
                for row in index:
                    if row["recording"] != rid or row["view"] != "control":
                        continue
                    a = tokens_for_crop(strict, row["start"], row["duration"])
                    b = tokens_for_crop(candidate, row["start"], row["duration"])
                    assert a == row["tokens"]
                    crops[part]["raw_crops"] += 1
                    crops[part]["strict_eligible"] += a is not None
                    crops[part]["base_eligible"] += b is not None
                    crops[part]["both_eligible"] += a is not None and b is not None
                    crops[part]["strict_only"] += a is not None and b is None
                    crops[part]["base_only"] += a is None and b is not None
                    if a is not None and b is None:
                        try:
                            encode_events(
                                crop_events(
                                    candidate, row["start"], row["start"] + row["duration"]
                                ),
                                row["duration"],
                                vocabulary_size=289,
                            )
                        except ValueError as error:
                            reason = str(error)
                        else:
                            reason = "Decoder token cap exceeded"
                        invalid[part].append(
                            dict(
                                recording=rid,
                                crop=row["crop"],
                                start=row["start"],
                                duration=row["duration"],
                                reason=reason,
                            )
                        )
                    if a is not None and b is not None:
                        crops[part]["strict_events_common"] += (len(a) - 2) // 3
                        crops[part]["base_events_common"] += (len(b) - 2) // 3
            report["corpora"][corpus] = {
                part: dict(
                    seconds=dict(rows[part]),
                    crops=dict(crops[part]),
                    candidate_invalid_on_strict_slots=invalid[part],
                    changed_symbols=[
                        dict(
                            symbol=s,
                            strict="X" if a < 0 else chord_label(a),
                            base="X" if b < 0 else chord_label(b),
                            category=c,
                            seconds=t,
                        )
                        for (s, a, b, c), t in symbols[part].most_common()
                        if c != "unchanged"
                    ],
                )
                for part in ("train", "validation")
            }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for corpus, parts in report["corpora"].items():
        for part, result in parts.items():
            print(corpus, part, result["seconds"], result["crops"])


if __name__ == "__main__":
    run()
