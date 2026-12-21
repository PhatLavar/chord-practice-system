"""AUX-AUDIT-v1 checks A2-A6 for jazznet (chords + progressions-small, metadata small.csv)."""

from collections import Counter, defaultdict
import csv
import hashlib
import statistics

import numpy as np

from acr.data.auxaudit import jazznet as jn
from acr.data.auxaudit.labels import (
    TONES,
    account,
    chord_set,
    content_class,
    content_summary,
    hidden_extension,
    root_pitch,
)
from acr.data.auxaudit.midi import parse, sounding_classes
from acr.data.auxaudit.reference import leakage
from acr.data.auxaudit.signal import boundary_hits, clip_mask, inventory, mono, onsets
from acr.experiments.auxaudit.common import sample, stem, where
from acr.vocabulary import encode

CHORD_SPAN = 2.0  # S3: 60 bpm, 4/4, 2 chords per measure


class Jazznet:
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = cfg["datasets"]["jazznet"]
        self.t = cfg["thresholds"]
        self.table = self.spec["conversion_table"]["chord"]

        def unpacked(key):
            return where(cfg, "unpacked", "jazznet", archive_stem=stem(key))

        with (unpacked("metadata.tar.gz") / "small.csv").open(encoding="utf-8") as stream:
            rows = [r for r in csv.DictReader(stream) if r["type"] in ("chord", "progression")]
        self.meta = {r["name"]: r for r in rows}
        self.audio = {}
        for key in ("chords.tar.gz", "progressions-small.tar.gz"):
            for path in sorted(unpacked(key).rglob("*.wav")):
                if path.stem in self.audio:
                    raise ValueError("Duplicate jazznet audio stem: " + path.stem)
                self.audio[path.stem] = path
        self.midi = {p.stem: p for p in sorted(unpacked("midi.tar.gz").rglob("*.mid"))}
        self.info = {}

    def kind(self, name):
        return self.meta[name]["type"] if name in self.meta else None

    def harte(self, name):
        root, _, mode, inversion = jn.parse_name(name)
        return jn.chord_harte(root, mode, inversion, self.table)

    def duration(self, name):
        return self.info[name]["duration"]

    # A2
    def a2(self):
        rows, bad = [], 0
        for name, path in sorted(self.audio.items()):
            info = inventory(path.read_bytes())
            paired = name in self.meta and name in self.midi
            self.info[name] = info
            rows.append(
                dict(
                    file=path.name,
                    type=self.kind(name),
                    paired_metadata=name in self.meta,
                    paired_midi=name in self.midi,
                    **info,
                )
            )
            bad += (not info["decode_ok"]) or (not paired)
        metadata_without_audio = sorted(set(self.meta) - set(self.audio))
        mismatched = []
        for name, row in self.meta.items():
            root, octave, mode, inversion = jn.parse_name(name)
            if (str(octave), mode, str(inversion)) != (
                row["octave"],
                row["mode"],
                row["inversion"],
            ):
                mismatched.append(name)
        fraction = bad / len(rows) if rows else 1.0
        return dict(
            status="fail" if fraction > self.t["A2_max_bad_audio_fraction"] else "pass",
            audio_files=len(rows),
            bad_audio_files=bad,
            bad_fraction=fraction,
            by_type=dict(Counter(r["type"] for r in rows)),
            sample_rates=dict(Counter(r.get("sample_rate") for r in rows)),
            channels=dict(Counter(r.get("channels") for r in rows)),
            metadata_rows=len(self.meta),
            metadata_without_audio=len(metadata_without_audio),
            metadata_without_audio_examples=metadata_without_audio[:20],
            name_vs_metadata_mismatches=mismatched[:20],
            total_audio_seconds=sum(r.get("duration", 0) for r in rows),
            rows=rows,
        )

    def segments(self):
        """(raw, harte, start, end) per label unit; progression chords are undeclared (OOV)."""
        result = []
        for name in sorted(self.audio):
            if name not in self.meta or not self.info.get(name, {}).get("decode_ok"):
                continue
            row, duration = self.meta[name], self.duration(name)
            if row["type"] == "chord":
                result.append((row["mode"], self.harte(name), 0.0, duration))
                continue
            chords = len(row["mode"].removesuffix("-maj").removesuffix("-min").split("-"))
            for k in range(chords):
                start, stop = k * CHORD_SPAN, min((k + 1) * CHORD_SPAN, duration)
                if stop > start:
                    result.append((f"{row['mode']}[{k}]", "OOV:progression", start, stop))
            if duration > chords * CHORD_SPAN:
                result.append(("progression-tail", "X", chords * CHORD_SPAN, duration))
        return result

    # A3
    def a3(self):
        result = account(self.segments())
        hours = result["encodable_hours"]
        # raw_seconds for progression positions is long; keep per-mode totals instead.
        raw = defaultdict(float)
        for symbol, seconds in result.pop("raw_seconds").items():
            raw[symbol.split("[")[0]] += seconds
        conversion = {k.split("[")[0]: v for k, v in result.pop("conversion").items()}
        return dict(
            status="fail" if hours < self.t["A3_min_encodable_hours"] else "pass",
            declared_table=self.spec["conversion_table"],
            table_note=self.spec["conversion_note"],
            raw_seconds_by_mode=dict(sorted(raw.items())),
            conversion_by_mode=dict(sorted(conversion.items())),
            label_extent_note="clip seconds before the A5 onset/-40 dB mask; A5 reports the masked extent",
            **result,
        )

    # A4
    def a4(self):
        fraction = self.t["A4_sounding_fraction"]
        gating, other_modes, census = [], defaultdict(Counter), defaultdict(Counter)
        missing_midi = 0
        for name, row in sorted(self.meta.items()):
            if name not in self.midi:
                missing_midi += 1
                continue
            notes = parse(self.midi[name].read_bytes())
            if row["type"] == "chord":
                end = max(n[1] for n in notes)
                sounding = sounding_classes(notes, 0.0, end, fraction)
                harte = self.harte(name)
                label = chord_set(harte)
                if label is None:
                    other_modes[row["mode"]][len(sounding)] += 1
                    continue
                gating.append(
                    (
                        harte,
                        end,
                        content_class(label, sounding),
                        hidden_extension(harte, sounding),
                    )
                )
            else:
                chords = len(row["mode"].removesuffix("-maj").removesuffix("-min").split("-"))
                root = jn.parse_name(name)[0]
                for k in range(chords):
                    sounding = sounding_classes(
                        notes, k * CHORD_SPAN, (k + 1) * CHORD_SPAN, fraction
                    )
                    census[row["mode"]][f"{k}:{template(sounding, root)}"] += 1
        summary = content_summary(gating)
        status, mask = "pass", None
        if summary["labelled_seconds"] == 0:
            status = "fail"
        elif summary["exact_plus_superset_fraction"] < self.t["A4_min_exact_plus_superset"]:
            status = "fail"
        elif (summary["hidden_extension_rate"] or 0) >= self.t["A4_hidden_extension_mask_rate"]:
            status, mask = "mask", "root+triad-only loss (hidden extensions)"
        return dict(
            status=status,
            mask=mask,
            rule=self.spec["a4"],
            seconds_basis="MIDI chord span (clip label units)",
            chord_clips_checked=len(gating),
            gating_chord_clips=summary,
            midi_missing=missing_midi,
            undeclared_interval_modes_pitch_class_counts={
                k: dict(v) for k, v in sorted(other_modes.items())
            },
            diagnostic_progression_census_not_gating={
                mode: dict(sorted(v.items())) for mode, v in sorted(census.items())
            },
            census_note="per position: the (root interval above the key, quality) whose 14-quality "
            "template equals the sounding pitch-class set, else 'none'; labels stay undeclared",
        )

    # A5
    def a5(self, probes):
        tolerance = self.t["A5_tolerance_seconds"]
        threshold = self.t["A5_silence_db"]
        probe_rows, hits = [], []
        for name in probes:
            samples, rate = mono(self.audio[name].read_bytes())
            detected = onsets(samples, rate)
            row = self.meta[name]
            if row["type"] == "chord":
                boundaries = [0.0]
            else:
                chords = len(row["mode"].removesuffix("-maj").removesuffix("-min").split("-"))
                boundaries = [k * CHORD_SPAN for k in range(chords)]
            result = boundary_hits(boundaries, detected, tolerance)
            hits.extend(h for _, _, h in result)
            probe_rows.append(
                dict(
                    clip=name,
                    type=row["type"],
                    boundaries=len(boundaries),
                    hits=sum(h for _, _, h in result),
                    distances=[d for _, d, _ in result],
                    detected_onsets=len(detected),
                )
            )
        # Clip-label mask (onset -> last frame >= -40 dB) on every labelled chord clip.
        labelled = x_seconds = 0.0
        silent_clips = 0
        for name, row in sorted(self.meta.items()):
            if row["type"] != "chord" or encode(self.harte(name)) <= 0 or name not in self.audio:
                continue
            samples, rate = mono(self.audio[name].read_bytes())
            detected = onsets(samples, rate)
            onset = float(detected[0]) if len(detected) else 0.0
            _, kept, x, first, _ = clip_mask(samples, rate, threshold, onset)
            labelled += kept
            x_seconds += x
            silent_clips += first is None
        lengths = Counter()
        for name, row in self.meta.items():
            if row["type"] == "progression" and self.info.get(name, {}).get("decode_ok"):
                chords = len(row["mode"].removesuffix("-maj").removesuffix("-min").split("-"))
                lengths[round(self.duration(name) - chords * CHORD_SPAN, 2)] += 1
        fraction = float(np.mean(hits)) if hits else None
        failed = fraction is None or fraction < self.t["A5_min_boundary_hit_fraction"]
        return dict(
            status="fail" if failed else "pass",
            rule=self.spec["a5"],
            tolerance_seconds=tolerance,
            probe_boundaries=len(hits),
            probe_hit_fraction=fraction,
            probes=probe_rows,
            chord_clip_mask=dict(
                threshold_db=threshold,
                labelled_hours_after_mask=labelled / 3600,
                x_hours=x_seconds / 3600,
                clips_without_loud_frames=silent_clips,
            ),
            progression_length_minus_n_times_2s_histogram={
                str(k): v for k, v in sorted(lengths.items())
            },
        )

    # A6
    def a6(self, references):
        hashes = {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.audio.items()
        }
        leak = leakage(hashes, references)
        groups = []
        for name in sorted(self.audio):
            if name not in self.meta:
                continue
            root, octave, mode, inversion = jn.parse_name(name)
            row = self.meta[name]
            groups.append(
                dict(
                    unit=name,
                    group=f"{row['type']}|{mode}|{inversion}",
                    root=root,
                    octave=octave,
                    metadata_split=row["split"],
                )
            )
        sizes = Counter(g["group"] for g in groups)
        return dict(
            status="fail" if leak["reference_matches"] else "pass",
            group_key=self.spec["a6_group_key"],
            audio_files_hashed=len(hashes),
            **leak,
            groups_count=len(sizes),
            group_size_median=statistics.median(sizes.values()) if sizes else None,
            metadata_split_note="jazznet's own train/validation/test split column is recorded "
            "per unit; it is not used by this audit",
            other_leakage="synthetic (TiMidity piano); no GuitarSet/SWD content by construction",
            groups=groups,
        )

    def probe_candidates(self):
        return sorted(n for n in self.audio if n in self.meta)

    def probe_sample(self, seed):
        chords = [
            n
            for n in self.probe_candidates()
            if self.meta[n]["type"] == "chord" and encode(self.harte(n)) > 0
        ]
        progressions = [n for n in self.probe_candidates() if self.meta[n]["type"] == "progression"]
        return sample(chords, 5, seed) + sample(progressions, 5, seed)

    def probe_file(self, name):
        return self.audio[name]

    listening_audio = probe_file

    def listening_candidates(self):
        result = []
        for name in sorted(self.audio):
            row = self.meta.get(name)
            if row and row["type"] == "chord" and self.info.get(name, {}).get("decode_ok"):
                harte = self.harte(name)
                if encode(harte) > 0:
                    result.append((name, name, row["mode"], harte, 0.0, self.duration(name)))
        return result


def template(sounding, key_root):
    """'<interval above key>:<quality>' whose chord tones equal `sounding`, else 'none'."""
    key = root_pitch(key_root)
    for root in range(12):
        for quality, tones in TONES.items():
            if frozenset((root + t) % 12 for t in tones) == sounding:
                return f"{(root - key) % 12}:{quality}"
    return "none" if sounding else "silent"
