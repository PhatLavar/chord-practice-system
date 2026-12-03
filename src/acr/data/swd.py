"""Inventory the pinned SWD audio/chord pairs without creating a training split."""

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

import mir_eval
import soundfile as sf

from acr.data.guitarset.labels import map_symbol, spelling

ARCHIVE = "Schubert_Winterreise_Dataset_v2-1.zip"
MD5 = "591c377c6d3db522fd159b8b70180978"
RELEASE = "https://zenodo.org/records/10839767"
BASS_DEGREES = ("1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7")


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
    args = parser.parse_args()
    inventory(args.raw, args.output)
