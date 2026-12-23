"""AUX-AUDIT-v1 checks A2-A6 for AAM (Zenodo 5794629 v1.1.0 labels/MIDI + tinyAAM audio)."""

from collections import Counter
import hashlib
import statistics

import numpy as np

from acr.data.auxaudit import aam
from acr.data.auxaudit.labels import (
    account,
    chord_set,
    content_class,
    content_summary,
    hidden_extension,
)
from acr.data.auxaudit.midi import coverage_grid, grid_classes, parse
from acr.data.auxaudit.reference import leakage
from acr.data.auxaudit.signal import boundary_hits, inventory, mono, onsets
from acr.experiments.auxaudit.common import sample, stem, where
from acr.vocabulary import encode

RESOLUTION = 0.01


def a4_rows(segments, notes, fraction):
    """A4 rows of one song: (gating, melody included, any-overlap diagnostic)."""
    gating, with_melody, diagnostic = [], [], []
    end = max([s[3] for s in segments] + [n[1] for n in notes])
    accompaniment = coverage_grid(notes, end, RESOLUTION, lambda n: n[4] in ("drums", "melody"))
    everything = coverage_grid(notes, end, RESOLUTION, lambda n: n[4] == "drums")
    for raw, harte, start, stop in segments:
        if encode(harte) <= 0:
            continue
        label = chord_set(harte)
        for grid, store in ((accompaniment, gating), (everything, with_melody)):
            sounding = grid_classes(grid, start, stop, fraction, RESOLUTION)
            store.append(
                (
                    harte,
                    stop - start,
                    content_class(label, sounding),
                    hidden_extension(harte, sounding),
                )
            )
        anywhere = grid_classes(accompaniment, start, stop, 0, RESOLUTION)
        diagnostic.append((harte, stop - start, content_class(label, anywhere), False))
    return gating, with_melody, diagnostic


def a4_status(summary, thresholds):
    """v1 A4 rule on the gating summary: (status, mask)."""
    if summary["exact_plus_superset_fraction"] < thresholds["A4_min_exact_plus_superset"]:
        return "fail", None
    if summary["hidden_extension_rate"] >= thresholds["A4_hidden_extension_mask_rate"]:
        return "mask", "root+triad-only loss (hidden extensions)"
    return "pass", None


class AAM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = cfg["datasets"]["aam"]
        self.t = cfg["thresholds"]
        keys = [f["key"] for f in self.spec["files"]]

        def unpacked(key):
            return where(cfg, "unpacked", "aam", archive_stem=stem(key))

        self.annotation_dirs = [unpacked(k) for k in keys if "annotations" in k]
        self.midi_dirs = [unpacked(k) for k in keys if k.endswith("-midis.zip")]
        self.info = unpacked("info.zip")
        self.tiny = unpacked("tinyAAM.zip")
        self.table = self.spec["conversion_table"]
        self.songs = aam.song_ids(self.annotation_dirs)
        self.midis = aam.midi_files(self.midi_dirs)
        self.roles = aam.roles((self.info / "instruments.txt").read_text(encoding="utf-8"))
        self.segments, self.beat_stats = {}, {}
        for sid, (beats_path, segments_path) in self.songs.items():
            end = aam.song_end(segments_path.read_text(encoding="utf-8"))
            beats, stats = aam.clean_beats(aam.beats(beats_path.read_text(encoding="utf-8")), end)
            self.beat_stats[sid] = stats
            self.segments[sid] = [
                (raw, aam.to_harte(raw, self.table), start, stop)
                for raw, start, stop in aam.chord_segments(beats, end)
            ]
        self.compatibility = self._tiny_compatibility()
        self.audio = self._tiny_audio() if self.compatibility["compatible"] else {}

    # S2 / D4: tinyAAM must be the same generator output as v1.1.0 for the shared song IDs.
    def _tiny_compatibility(self):
        main = {}
        for folder in self.annotation_dirs + self.midi_dirs:
            for path in folder.iterdir():
                main[path.name] = path
        compared, differing, missing = 0, [], []
        for folder in ("annotations", "midis"):
            for path in sorted((self.tiny / folder).iterdir()):
                if path.name not in main:
                    missing.append(path.name)
                    continue
                compared += 1
                if path.read_bytes() != main[path.name].read_bytes():
                    differing.append(path.name)
        ids = sorted({p.name.split("_")[0] for p in (self.tiny / "annotations").iterdir()})
        return dict(
            compatible=compared > 0 and not differing and not missing,
            tiny_song_ids=ids,
            files_compared=compared,
            byte_differences=differing,
            missing_in_main=missing,
            rule="every tinyAAM annotation/MIDI file byte-identical to the v1.1.0 file of the same name",
        )

    def _tiny_audio(self):
        audio = {}
        for folder in ("audio-mixes-mp3", "audio-multitracks-mp3"):
            for path in sorted((self.tiny / folder).glob("*.mp3")):
                audio[f"{folder}/{path.name}"] = path
        return audio

    def notes(self, sid):
        result = []
        for instrument, path in sorted(self.midis.get(sid, {}).items()):
            role = self.roles.get(instrument, "unknown")
            for note in parse(path.read_bytes()):
                result.append((*note[:3], instrument, role))
        return result

    # A2
    def a2(self):
        rows, bad = [], 0
        for name, path in sorted(self.audio.items()):
            sid, _, part = path.stem.partition("_")
            if part == "mix":
                paired = sid in self.songs
            else:
                paired = part in self.midis.get(sid, {})
            info = inventory(path.read_bytes())
            rows.append(dict(file=name, song=sid, paired=paired, **info))
            bad += (not info["decode_ok"]) or (not paired)
        label_only = sorted(set(self.songs) - {r["song"] for r in rows})
        midi_without_labels = sorted(set(self.midis) - set(self.songs))
        labels_without_midi = sorted(set(self.songs) - set(self.midis))
        fraction = bad / len(rows) if rows else None
        failed = fraction is not None and fraction > self.t["A2_max_bad_audio_fraction"]
        return dict(
            status="fail" if failed else "pass",
            audio_files=len(rows),
            bad_audio_files=bad,
            bad_fraction=fraction,
            audio_used=self.compatibility["compatible"],
            tiny_compatibility=self.compatibility,
            denominator=self.spec["a2_denominator"],
            songs_with_labels=len(self.songs),
            songs_label_only_without_downloaded_audio=len(label_only),
            midi_without_labels=midi_without_labels,
            labels_without_midi=labels_without_midi,
            total_audio_seconds=sum(r.get("duration", 0) for r in rows),
            rows=rows,
        )

    # A3
    def a3(self):
        flat = [s for segments in self.segments.values() for s in segments]
        result = account(flat)
        hours = result["encodable_hours"]
        totals = {
            key: sum(stats[key] for stats in self.beat_stats.values())
            for key in next(iter(self.beat_stats.values()))
        }
        return dict(
            status="fail" if hours < self.t["A3_min_encodable_hours"] else "pass",
            declared_table=self.table,
            table_note=self.spec["conversion_note"],
            beat_reading_rule=self.spec["beat_reading_rule"],
            beat_overrun=dict(
                songs_affected=sum(s["overrun_rows"] > 0 for s in self.beat_stats.values()),
                songs_with_rows_after_end=sum(
                    s["rows_after_end_dropped"] > 0 for s in self.beat_stats.values()
                ),
                **totals,
            ),
            songs=len(self.segments),
            segments=len(flat),
            **result,
        )

    # A4
    def a4(self):
        fraction = self.t["A4_sounding_fraction"]
        gating, with_melody, diagnostic = [], [], []
        per_song = []
        for sid, segments in sorted(self.segments.items()):
            # v1 as it ran: `<id>_Demo.mid` mixdowns count as an "unknown" role here.
            # aux-audit-v1.2.2 (aam_content.py) corrects this without changing v1.
            rows = a4_rows(segments, self.notes(sid), fraction)
            for store, part in zip((gating, with_melody, diagnostic), rows):
                store.extend(part)
            per_song.append(sid)
        summary = content_summary(gating)
        status, mask = a4_status(summary, self.t)
        return dict(
            status=status,
            mask=mask,
            rule=self.spec["a4"],
            grid_resolution_seconds=RESOLUTION,
            songs=len(per_song),
            gating_melody_and_drums_excluded=summary,
            reported_melody_included=content_summary(with_melody),
            diagnostic_any_overlap_not_gating=content_summary(diagnostic),
        )

    # A5
    def a5(self, probes):
        tolerance = self.t["A5_tolerance_seconds"]
        midi_hits, midi_offsets = [], []
        for sid, segments in sorted(self.segments.items()):
            starts = np.array(sorted({n[0] for n in self.notes(sid)}))
            boundaries = [s[2] for s in segments[1:]]
            for boundary, distance, hit in boundary_hits(boundaries, starts, tolerance):
                midi_hits.append(hit)
                if distance is not None:
                    midi_offsets.append(distance)
        midi_fraction = float(np.mean(midi_hits)) if midi_hits else None
        audio = []
        for sid in probes:
            samples, rate = mono((self.tiny / "audio-mixes-mp3" / f"{sid}_mix.mp3").read_bytes())
            detected = onsets(samples, rate)
            boundaries = [s[2] for s in self.segments[sid][1:]]
            hits = boundary_hits(boundaries, detected, tolerance)
            signed = (
                [float(detected[np.argmin(np.abs(detected - b))] - b) for b in boundaries]
                if len(detected)
                else []
            )
            audio.append(
                dict(
                    song=sid,
                    boundaries=len(boundaries),
                    hits=sum(h for _, _, h in hits),
                    median_signed_offset_s=statistics.median(signed) if signed else None,
                )
            )
        audio_total = sum(a["boundaries"] for a in audio)
        audio_fraction = sum(a["hits"] for a in audio) / audio_total if audio_total else None
        minimum = self.t["A5_min_boundary_hit_fraction"]
        failed = [
            name
            for name, value in (("midi", midi_fraction), ("audio", audio_fraction))
            if value is not None and value < minimum
        ]
        return dict(
            status="fail" if failed else "pass",
            failed_comparisons=failed,
            rule=self.spec["a5"],
            tolerance_seconds=tolerance,
            midi=dict(
                boundaries=len(midi_hits),
                hit_fraction=midi_fraction,
                median_distance_s=statistics.median(midi_offsets) if midi_offsets else None,
            ),
            audio=dict(
                used=bool(probes),
                probe_songs=probes,
                boundaries=audio_total,
                hit_fraction=audio_fraction,
                per_song=audio,
            ),
            clip_mask="not applicable (song-level labels, not clip labels)",
        )

    # A6
    def a6(self, references):
        hashes = {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.audio.items()
        }
        leak = leakage(hashes, references)
        sequences = Counter()
        timed = Counter()
        for sid, segments in self.segments.items():
            sequences[tuple(s[0] for s in segments)] += 1
            timed[tuple((s[0], round(s[2], 3), round(s[3], 3)) for s in segments)] += 1
        tiny = set(self.compatibility["tiny_song_ids"])
        groups = [
            dict(unit=sid, group=sid, in_tinyaam=sid in tiny, audio_downloaded=sid in tiny)
            for sid in sorted(self.segments)
        ]
        return dict(
            status="fail" if leak["reference_matches"] else "pass",
            group_key=self.spec["a6_group_key"],
            audio_files_hashed=len(hashes),
            **leak,
            tinyaam_main_overlap=sorted(tiny & set(self.segments)),
            tinyaam_byte_identical=self.compatibility["compatible"],
            label_sequence_duplicate_groups=sum(c > 1 for c in sequences.values()),
            label_sequence_duplicate_songs=sum(c for c in sequences.values() if c > 1),
            timed_label_sequence_duplicate_songs=sum(c for c in timed.values() if c > 1),
            other_leakage="synthetic songs; Billboard overlap n/a by construction per paper (NOT verified)",
            groups=groups,
        )

    def probe_candidates(self):
        if not self.compatibility["compatible"]:
            return []
        return [sid for sid in self.compatibility["tiny_song_ids"] if sid in self.segments]

    def probe_file(self, sid):
        return self.tiny / "audio-mixes-mp3" / f"{sid}_mix.mp3"

    listening_audio = probe_file

    def listening_candidates(self):
        result = []
        for sid in self.probe_candidates():
            for index, (raw, harte, start, stop) in enumerate(self.segments[sid]):
                if encode(harte) > 0:
                    result.append((f"{sid}#{index:03d}", sid, raw, harte, start, stop))
        return result
