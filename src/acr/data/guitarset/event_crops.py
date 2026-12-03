"""Sample-aligned event crops and admission audit for GuitarSet TE-DS conditions."""

from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import soundfile as sf

from acr.data.event_tokens import decode_events, encode_events
from acr.data.guitarset.cqt import INVENTORY, digest, selected_records
from acr.data.guitarset.labels import map_symbol

SAMPLE_RATE = 44100
CROP_SAMPLES = 1128960  # 25.6 seconds, matching the pinned template.
FOLDS = Path("splits/guitarset-player-v1.csv")


def canonical_intervals(events, duration):
    """Fill real annotation gaps with X; snap only seams within one audio sample."""
    if not math.isfinite(duration) or duration <= 0 or not events:
        raise ValueError("Expected positive audio duration and nonempty annotations")

    tolerance = 1 / SAMPLE_RATE + 1e-10
    intervals, corrections = [], []
    cursor = 0.0
    for event in events:
        start = float(event["time"])
        length = float(event["duration"])
        end = start + length
        if not math.isfinite(start + length) or start < 0 or length <= 0:
            raise ValueError("Invalid annotation interval")
        if start < cursor - tolerance or end > duration + tolerance or start >= duration:
            raise ValueError("Annotation overlaps or exceeds the audio")

        if abs(start - cursor) <= tolerance:
            if start != cursor:
                corrections.append(dict(kind="seam", seconds=start - cursor))
            start = cursor
        elif start > cursor:
            intervals.append(dict(start=cursor, end=start, label=-100, quality="gap"))

        mapped = map_symbol(event["value"])
        clipped_end = min(end, duration)
        if clipped_end <= start:
            raise ValueError("Empty interval after sample-boundary alignment")
        if clipped_end != end:
            corrections.append(dict(kind="audio_end", seconds=clipped_end - end))
        intervals.append(
            dict(start=start, end=clipped_end, label=mapped["complete"], quality=mapped["quality"])
        )
        cursor = clipped_end

    if duration - cursor <= tolerance:
        if duration != cursor:
            corrections.append(dict(kind="audio_end", seconds=duration - cursor))
        intervals[-1]["end"] = duration
    else:
        intervals.append(dict(start=cursor, end=duration, label=-100, quality="gap"))
    return intervals, corrections


def crop_events(intervals, start, end):
    """Clip a complete timeline and merge adjacent equal output IDs, including X."""
    if not 0 <= start < end:
        raise ValueError("Expected a positive crop")

    result = []
    cursor = start
    for interval in intervals:
        left, right = max(start, interval["start"]), min(end, interval["end"])
        if right <= left:
            continue
        if abs(left - cursor) > 1e-9:
            raise ValueError("Crop input is not a complete ordered timeline")
        label = interval["label"]
        if not result or label != result[-1][1]:
            result.append((left - start, label))
        cursor = right
    if not result or abs(cursor - end) > 1e-9:
        raise ValueError("Crop input does not cover the requested end")
    return result


def quantization_disagreement(events, quantized, duration):
    """Mapped-label disagreement duration introduced only by rounding boundaries."""
    ends = [start for start, _ in events[1:]] + [duration]
    original = [(start, end, label) for (start, label), end in zip(events, ends)]
    left = right = 0
    disagreement = 0.0
    while left < len(original) and right < len(quantized):
        a, b, label = original[left]
        c, d, other = quantized[right]
        if label != other:
            disagreement += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            left += 1
        if d <= b:
            right += 1
    return disagreement


def inspect_crop(intervals, start, end):
    events = crop_events(intervals, start, end)
    result = dict(
        start=start, duration=end - start, events=len(events), token_count=2 + 3 * len(events)
    )
    for size in (288, 289):
        reasons = []
        if size == 288 and any(label < 0 for _, label in events):
            reasons.append("unknown_target")

        # Check the grid independently of unsupported labels in the 288 condition.
        try:
            tokens = encode_events(events, end - start, vocabulary_size=289)
        except ValueError:
            reasons.append("time_grid_collision_or_endpoint")
            tokens = None
        if result["token_count"] > 512:
            reasons.append("decoder_length")
        result[f"accepted_{size}"] = not reasons
        result[f"reasons_{size}"] = reasons
        if not reasons:
            actual = encode_events(events, end - start, vocabulary_size=size)
            decoded = decode_events(actual, end - start, vocabulary_size=size)
            assert [label for _, _, label in decoded] == [label for _, label in events]
            result[f"tokens_{size}_sha256"] = hashlib.sha256(
                json.dumps(actual, separators=(",", ":")).encode()
            ).hexdigest()
            if size == 289:
                result["maximum_onset_shift_seconds"] = max(
                    abs(start - quantized_start)
                    for (start, _), (quantized_start, _, _) in zip(events, decoded)
                )

    result["quantization_disagreement_seconds"] = (
        quantization_disagreement(
            events, decode_events(tokens, end - start, vocabulary_size=289), end - start
        )
        if tokens is not None
        else None
    )
    return result


def archive_members(archive, suffix, remove=""):
    result = {}
    for name in archive.namelist():
        if not name.endswith(suffix) or name.startswith("__MACOSX"):
            continue
        recording = Path(name).stem.removesuffix(remove) if remove else Path(name).stem
        if recording in result:
            raise ValueError("Duplicate archive recording: " + recording)
        result[recording] = name
    return result


def audit(raw):
    """Read pinned archives directly; no existing feature cache or test recording is read."""
    expected = json.loads(INVENTORY.read_text(encoding="utf-8"))["source_sha256"]
    for name, checksum in expected.items():
        if digest(raw / name) != checksum:
            raise ValueError("Unpinned GuitarSet archive: " + name)
    roles = selected_records(0, folds_path=FOLDS)
    if Counter(roles.values()) != {"train": 240, "validation": 60} or any(
        recording[:2] not in ({"00", "01", "02", "03"} if part == "train" else {"05"})
        for recording, part in roles.items()
    ):
        raise ValueError("Expected the frozen player-development split")

    counts = {part: Counter() for part in ("train", "validation")}
    quality_seconds = {part: Counter() for part in counts}
    retained_quality_seconds = {part: Counter() for part in counts}
    rows, recordings, seen_audio = [], {}, {}
    with (
        zipfile.ZipFile(raw / "annotation.zip") as annotations,
        zipfile.ZipFile(raw / "audio_mono-mic.zip") as audio,
    ):
        labels = archive_members(annotations, ".jams")
        waves = archive_members(audio, ".wav", "_mic")
        for recording, partition in sorted(roles.items()):
            document = json.loads(annotations.read(labels[recording]))
            layers = [
                layer
                for layer in document["annotations"]
                if layer["namespace"] == "chord"
                and "Chord sheet-informed" in layer["annotation_metadata"]["annotation_rules"]
            ]
            if len(layers) != 1:
                raise ValueError("Ambiguous performed chord layer")

            raw_audio = audio.read(waves[recording])
            checksum = hashlib.sha256(raw_audio).hexdigest()
            if checksum in seen_audio and seen_audio[checksum] != partition:
                raise ValueError("Duplicate audio across partitions")
            seen_audio[checksum] = partition
            info = sf.info(io.BytesIO(raw_audio))
            if info.samplerate != SAMPLE_RATE or info.channels != 1:
                raise ValueError("Expected admitted 44.1-kHz mono microphone audio")
            duration = info.frames / SAMPLE_RATE
            intervals, corrections = canonical_intervals(layers[0]["data"], duration)
            recordings[recording] = dict(
                partition=partition,
                samples=info.frames,
                duration=duration,
                audio_sha256=checksum,
                sample_boundary_corrections=corrections,
            )
            totals = counts[partition]
            totals["recordings"] += 1
            totals["audio_seconds"] += duration
            totals["sample_boundary_corrections"] += len(corrections)
            for interval in intervals:
                seconds = interval["end"] - interval["start"]
                quality_seconds[partition][interval["quality"]] += seconds
                totals[
                    "supported_seconds" if interval["label"] >= 0 else "unknown_seconds"
                ] += seconds
                if interval["quality"] == "gap":
                    totals["gap_seconds"] += seconds

            for index, begin in enumerate(range(0, info.frames, CROP_SAMPLES)):
                start = begin / SAMPLE_RATE
                end = min(begin + CROP_SAMPLES, info.frames) / SAMPLE_RATE
                row = dict(recording=recording, partition=partition, crop=index)
                row.update(inspect_crop(intervals, start, end))
                rows.append(row)
                totals["crops"] += 1
                totals["max_tokens"] = max(totals["max_tokens"], row["token_count"])
                if end - start < 25.6 - 1e-9:
                    totals["tails"] += 1
                for size in (288, 289):
                    if row[f"accepted_{size}"]:
                        totals[f"accepted_{size}_crops"] += 1
                        totals[f"accepted_{size}_seconds"] += end - start
                    for reason in row[f"reasons_{size}"]:
                        totals[f"rejected_{size}_{reason}"] += 1
                if row["accepted_289"]:
                    totals["accepted_289_quantization_disagreement_seconds"] += row[
                        "quantization_disagreement_seconds"
                    ]
                    for interval in intervals:
                        retained_quality_seconds[partition][interval["quality"]] += max(
                            0.0, min(end, interval["end"]) - max(start, interval["start"])
                        )

    for totals in counts.values():
        for size in (288, 289):
            totals[f"accepted_{size}_duration_fraction"] = (
                totals[f"accepted_{size}_seconds"] / totals["audio_seconds"]
            )
    summary = dict(
        protocol="ted-guitarset-crop-admission-v1",
        source_sha256=expected,
        folds_sha256=digest(FOLDS),
        counts=counts,
        quality_seconds=quality_seconds,
        retained_289_quality_seconds=retained_quality_seconds,
        recordings=recordings,
        outer_test_recordings_read=0,
        policy="Nonoverlapping 25.6-second sample-aligned crops including every tail. Merge adjacent equal mapped labels. At most one-sample seam corrections are recorded; real gaps map to X, never N. No crop is removed from free-running validation based on labels. Template-288 and explicit unknown-289 encode/decode are both checked. Candidate training rejects unresolved grid/length failures.",
    )
    return summary, rows
