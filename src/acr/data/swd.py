"""Inventory and admit the pinned SWD audio/chord pairs by composition."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zipfile
from urllib.request import urlopen

import mir_eval
import soundfile as sf

from acr.data.guitarset.labels import map_symbol, spelling

ARCHIVE = "Schubert_Winterreise_Dataset_v2-1.zip"
MD5 = "591c377c6d3db522fd159b8b70180978"
RELEASE = "https://zenodo.org/records/10839767"
BASS_DEGREES = ("1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7")
FOLDS = Path("splits/swd-composition-v1.csv")


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / ARCHIVE
    if not target.exists():
        partial = raw / (ARCHIVE + ".part")
        with (
            urlopen(f"{RELEASE}/files/{ARCHIVE}?download=1", timeout=60) as response,
            partial.open("wb") as stream,
        ):
            while block := response.read(4 * 1024 * 1024):
                stream.write(block)
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
                raise ValueError("SWD download checksum mismatch")
        partial.replace(target)
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("Unpinned SWD archive")


def composition_folds(recordings):
    """Hash only composition identifiers, never labels or model outcomes."""
    works = sorted(
        {rid.split("_")[1] for rid in recordings},
        key=lambda work: hashlib.sha256(
            ("swd-composition-v1|20261119|" + work).encode()
        ).hexdigest(),
    )
    groups = {work: i % 5 for i, work in enumerate(works)}
    return [
        dict(
            fold=fold,
            id=rid,
            composition=rid.split("_")[1],
            performance=rid.split("_")[2],
            partition="validation" if groups[rid.split("_")[1]] == fold else "train",
        )
        for fold in range(5)
        for rid in sorted(recordings)
    ]


def canonical_events(rows, duration):
    """Preserve detailed chords; X for real gaps; clip only <=30ms final overshoot."""
    if not rows or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid SWD reference domain")
    events, corrections = [], []
    cursor = 0.0
    for i, row in enumerate(rows):
        start, end = float(row["start"]), float(row["end"])
        if (
            not math.isfinite(start + end)
            or start < 0
            or start < cursor - 1e-9
            or end <= start
            or start >= duration
        ):
            raise ValueError("Malformed, overlapping or out-of-domain SWD interval")
        if end > duration:
            if i != len(rows) - 1 or end - duration > 0.030 + 1e-10:
                raise ValueError("SWD endpoint exceeds declared final-clipping tolerance")
            corrections.append(dict(original_end=end, clipped_end=duration, seconds=end - duration))
            end = duration
        if start > cursor + 1e-9:
            events.append(
                dict(time=cursor, duration=start - cursor, value="X", source="unannotated_gap")
            )
        symbol = normalize_symbol(row["extended"])
        map_symbol(symbol)
        events.append(
            dict(
                time=start,
                duration=end - start,
                value=symbol,
                original_symbol=row["extended"],
                source="extended",
            )
        )
        cursor = end
    if cursor < duration:
        events.append(
            dict(time=cursor, duration=duration - cursor, value="X", source="unannotated_gap")
        )
    return events, corrections


def admit(raw, output):
    """Freeze group manifests and audit both frame labels and native event targets."""
    from acr.data.event_tokens import encode_events
    from acr.data.guitarset.event_crops import crop_events, inspect_crop

    if output.exists():
        raise FileExistsError("Use a fresh SWD admission output")
    download(raw)
    guitar = json.loads(Path("reports/baselines/ted-guitarset-admission/summary.json").read_text())
    guitar_hashes = {r["audio_sha256"] for r in guitar["recordings"].values()}
    references, records, crops = {}, {}, []
    summary = {p: Counter() for p in ("train", "validation")}
    with zipfile.ZipFile(raw / ARCHIVE) as z:
        audio = {
            Path(n).stem: n
            for n in z.namelist()
            if n.startswith("01_RawData/audio_wav/") and n.endswith(".wav")
        }
        folds = composition_folds(audio)
        if len(audio) != 48 or len(folds) != 240:
            raise ValueError("Unexpected SWD roster")
        if FOLDS.exists():
            with FOLDS.open() as f:
                existing = list(csv.DictReader(f))
            if existing != [{k: str(v) for k, v in row.items()} for row in folds]:
                raise ValueError("Frozen SWD folds changed")
        else:
            with FOLDS.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(folds[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(folds)
        roles = {r["id"]: r["partition"] for r in folds if r["fold"] == 0}
        for rid, name in sorted(audio.items()):
            data = z.read(name)
            sha = hashlib.sha256(data).hexdigest()
            if sha in guitar_hashes:
                raise ValueError("Exact audio overlap with admitted GuitarSet")
            info = sf.info(io.BytesIO(data))
            if info.samplerate != 22050 or info.channels != 1:
                raise ValueError("SWD audio contract changed")
            duration = info.frames / info.samplerate
            label_path = f"02_Annotations/ann_audio_chord/{rid}.csv"
            raw_label = z.read(label_path)
            rows = list(csv.DictReader(io.StringIO(raw_label.decode("utf-8-sig")), delimiter=";"))
            events, changes = canonical_events(rows, duration)
            references[rid] = dict(duration=duration, events=events)
            records[rid] = dict(
                partition=roles[rid],
                composition=rid.split("_")[1],
                performance=rid.split("_")[2],
                samples=info.frames,
                audio_sha256=sha,
                annotation_sha256=hashlib.sha256(raw_label).hexdigest(),
                final_clipping=changes,
            )
            counts = summary[roles[rid]]
            counts["recordings"] += 1
            counts["seconds"] += duration
            for event in events:
                mapped = map_symbol(event["value"])
                counts["quality_" + mapped["quality"] + "_seconds"] += event["duration"]
            for i, begin in enumerate(range(0, info.frames, 564480)):
                start = begin / 22050
                duration_samples = min(564480, info.frames - begin)
                crop_duration = duration_samples / 22050
                local = local_intervals(events, start)
                row = dict(recording=rid, partition=roles[rid], crop=i)
                row.update(inspect_crop(local, 0.0, crop_duration))
                row["start"] = start
                crops.append(row)
                counts["ted_crops"] += 1
                counts["ted_accepted_crops"] += int(row["accepted_289"])
                counts["ted_accepted_seconds"] += crop_duration if row["accepted_289"] else 0
                if not row["accepted_289"]:
                    try:
                        encode_events(
                            crop_events(local, 0.0, crop_duration),
                            crop_duration,
                            vocabulary_size=289,
                        )
                    except ValueError as error:
                        row["target_error"] = str(error)
        if len({r["audio_sha256"] for r in records.values()}) != 48:
            raise ValueError("Duplicate SWD audio")
    manifest = dict(
        protocol="swd-admission-v1",
        release=RELEASE,
        archive_md5=MD5,
        folds_sha256=hashlib.sha256(FOLDS.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        records=records,
        counts=summary,
        fold=0,
        final_end_tolerance_seconds=0.030,
        exact_audio_overlap_with_guitarset=False,
        overlap_scope="Exact WAV-file hashes against admitted GuitarSet train/validation; not a near-duplicate/music-similarity test.",
        reference_column="extended",
        gap_label="X",
        status="Canonical references, composition folds and token feasibility; no model scores.",
        event_policy="Train and validation CE use encodable crops only. Free-running validation retains every audio crop and raw reference, including target-grid failures. No target repair or finer grid.",
    )
    output.mkdir(parents=True)
    for name, value in [("admission", manifest), ("references", references), ("crops", crops)]:
        (output / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def local_intervals(events, start):
    """Local origins avoid cancellation in the sample-derived crop duration."""
    return [
        dict(
            start=e["time"] - start,
            end=e["time"] + e["duration"] - start,
            label=map_symbol(e["value"])["complete"],
        )
        for e in events
    ]


def normalize_symbol(symbol):
    """Translate SWD absolute slash bass to a Harte root-relative degree, preserving tones."""
    if "/" not in symbol:
        return symbol
    chord, bass = symbol.rsplit("/", 1)
    if not re.fullmatch(r"[A-G][b#]*", bass):
        raise ValueError("Expected SWD absolute bass spelling")
    root = chord.split(":", 1)[0]
    root_number = mir_eval.chord.pitch_class_to_semitone(root)
    bass_number = mir_eval.chord.pitch_class_to_semitone(bass)
    return chord + "/" + BASS_DEGREES[(bass_number - root_number) % 12]


def inventory(raw, output):
    if output.exists():
        raise FileExistsError("Use a fresh SWD inventory output directory")
    archive = raw / ARCHIVE
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("Unpinned SWD archive")
    with archive.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()

    records, symbols = {}, {}
    totals = Counter()
    qualities = {column: Counter() for column in ("shorthand", "extended")}
    failures = []
    with zipfile.ZipFile(archive) as z:
        audio = {
            Path(name).stem: name
            for name in z.namelist()
            if name.startswith("01_RawData/audio_wav/") and name.endswith(".wav")
        }
        annotations = {
            Path(name).stem: name
            for name in z.namelist()
            if name.startswith("02_Annotations/ann_audio_chord/") and name.endswith(".csv")
        }
        if len(audio) != 48 or len(annotations) != 216 or not audio.keys() <= annotations.keys():
            raise ValueError("Unexpected SWD pair inventory")
        composition_versions = {}
        for recording, name in sorted(audio.items()):
            composer, composition, performance = recording.split("_")
            if composer != "Schubert" or performance not in {"HU33", "SC06"}:
                raise ValueError("Unexpected SWD recording identity")
            composition_versions.setdefault(composition, set()).add(performance)
            data = z.read(name)
            info = sf.info(io.BytesIO(data))
            if info.channels != 1 or info.samplerate != 22050:
                raise ValueError("Unexpected SWD audio contract")
            duration = info.frames / info.samplerate
            rows = list(
                csv.DictReader(
                    io.StringIO(z.read(annotations[recording]).decode("utf-8-sig")), delimiter=";"
                )
            )
            if (
                not rows
                or not {"start", "end", "shorthand", "extended", "majmin"} <= rows[0].keys()
            ):
                raise ValueError("Unexpected detailed chord columns")

            cursor = 0.0
            gaps = overlap = beyond = disagreement = 0.0
            for row in rows:
                start, end = float(row["start"]), float(row["end"])
                if not math.isfinite(start + end) or start < 0 or end <= start:
                    raise ValueError("Invalid SWD annotation times")
                gaps += max(0.0, start - cursor)
                overlap += max(0.0, cursor - start)
                beyond += max(0.0, end - max(start, duration))
                cursor = end
                pitch_sets = {}
                for column in qualities:
                    symbol = row[column]
                    key = (column, symbol)
                    if key not in symbols:
                        try:
                            normalized = normalize_symbol(symbol)
                            mapped = map_symbol(normalized)
                            pitch_set = (
                                spelling(normalized) if normalized not in {"N", "X"} else normalized
                            )
                            symbols[key] = dict(
                                column=column,
                                original=symbol,
                                normalized=normalized,
                                quality=mapped["quality"],
                                complete=mapped["complete"],
                                pitch_set=pitch_set,
                                events=0,
                                seconds=0.0,
                            )
                        except (ValueError, mir_eval.chord.InvalidChordException) as error:
                            failures.append(
                                dict(
                                    recording=recording,
                                    column=column,
                                    symbol=symbol,
                                    error=str(error),
                                )
                            )
                            symbols[key] = dict(
                                column=column,
                                original=symbol,
                                parse_error=str(error),
                                events=0,
                                seconds=0.0,
                            )
                    item = symbols[key]
                    item["events"] += 1
                    item["seconds"] += end - start
                    if "quality" in item:
                        qualities[column][item["quality"]] += end - start
                        pitch_sets[column] = item["pitch_set"]
                if len(pitch_sets) == 2 and pitch_sets["shorthand"] != pitch_sets["extended"]:
                    totals["column_pitch_set_disagreement_events"] += 1
                    disagreement += end - start
            gaps += max(0.0, duration - cursor)
            totals["audio_seconds"] += duration
            totals["annotation_events"] += len(rows)
            totals["unannotated_gap_seconds"] += gaps
            totals["overlap_seconds"] += overlap
            totals["annotation_beyond_audio_seconds"] += beyond
            totals["column_pitch_set_disagreement_seconds"] += disagreement
            records[recording] = dict(
                composition=composition,
                performance=performance,
                audio_samples=info.frames,
                duration=duration,
                sample_rate=info.samplerate,
                channels=info.channels,
                audio_sha256=hashlib.sha256(data).hexdigest(),
                annotation_sha256=hashlib.sha256(z.read(annotations[recording])).hexdigest(),
                events=len(rows),
                first_annotation_start=float(rows[0]["start"]),
                final_annotation_end=cursor,
                gaps_seconds=gaps,
                overlaps_seconds=overlap,
                annotation_beyond_audio_seconds=beyond,
            )
        if len(composition_versions) != 24 or any(
            v != {"HU33", "SC06"} for v in composition_versions.values()
        ):
            raise ValueError("Expected 24 paired compositions")
        if len({record["audio_sha256"] for record in records.values()}) != 48:
            raise ValueError("Duplicate SWD audio files")
        source_files = {
            name: hashlib.sha256(z.read(name)).hexdigest()
            for name in (
                "README.txt",
                "03_ExtraMaterial/license_HU33.txt",
                "03_ExtraMaterial/license_SC06.txt",
            )
        }

    summary = dict(
        release=RELEASE,
        version="2.1",
        archive=ARCHIVE,
        archive_bytes=archive.stat().st_size,
        archive_md5=MD5,
        archive_sha256=archive_sha,
        audio_recordings=48,
        matched_annotation_files=48,
        annotation_files_without_bundled_audio=168,
        compositions=24,
        performances=["HU33", "SC06"],
        totals=totals,
        quality_seconds=qualities,
        parse_failures=failures,
        license_and_readme_sha256=source_files,
        status="Paired source inventory only; no split, features, training admission or baseline score.",
        decisions=[
            "Group both performances of a composition together before any split; there are 24 composition groups, not 48 independent songs.",
            "Use normalized extended labels as the conservative candidate; shorthand and extended pitch sets differ, so never silently substitute the majmin reduction or shorthand.",
            "Real unannotated margins are X, not N; timing checks and event-grid admission remain required.",
            "Audio is 22050-Hz mono. Any 44100-Hz TE-DS resampling must be declared and cannot restore absent bandwidth.",
            "The bundled HU33 song 01 includes an artificial repeat documented in README; use the bundled matching annotation without reconstructing the original recording.",
            "Archive stays ignored locally. Record CC-BY-3.0 attribution and the stated SC06 restriction on redistribution of modified audio before any release.",
        ],
    )
    output.mkdir(parents=True)
    for name, value in (
        ("summary", summary),
        ("recordings", records),
        ("symbols", list(symbols.values())),
    ):
        (output / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/swd"))
    parser.add_argument("--output", type=Path, default=Path("reports/baselines/swd-inventory"))
    parser.add_argument("--admit", action="store_true")
    args = parser.parse_args()
    if args.admit:
        admit(args.raw, args.output)
    else:
        inventory(args.raw, args.output)
