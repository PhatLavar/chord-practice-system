"""AUX-AUDIT-v1 checks A2-A6 for Guitar-TECHS chords (P1_chords, P2_chords)."""

from collections import Counter
import hashlib
import statistics

import numpy as np

from acr.data.auxaudit import guitar_techs as gt
from acr.data.auxaudit.labels import (
    account,
    chord_set,
    content_class,
    content_summary,
    hidden_extension,
)
from acr.data.auxaudit.midi import parse, sounding_classes
from acr.data.auxaudit.reference import leakage
from acr.data.auxaudit.signal import (
    HOP,
    boundary_hits,
    inventory,
    level_db,
    mono,
    onsets,
)
from acr.experiments.auxaudit.common import sample, stem, where
from acr.vocabulary import encode

JUNK = ("__MACOSX/", ".DS_Store")
LAG_WINDOW = 1.0
LAG_HOP = 128


class GuitarTechs:
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = cfg["datasets"]["guitar-techs"]
        self.t = cfg["thresholds"]
        self.table = self.spec["conversion_table"]
        self.span = self.spec["chord_span_seconds"]
        self.lead = self.spec["window_lead_seconds"]
        self.audio, self.midi, self.junk = {}, {}, []
        for item in self.spec["files"]:
            root = where(cfg, "unpacked", "guitar-techs", archive_stem=stem(item["key"]))
            player = item["key"].split("_")[0]
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                relative = path.relative_to(root).as_posix()
                if relative.startswith(JUNK[0]) or path.name == JUNK[1]:
                    self.junk.append(f"{player}:{relative}")
                    continue
                position, quality = gt.parse_stem(path.stem)
                performance = f"{player}|{position}|{quality}"
                if path.suffix == ".mid":
                    self.midi[performance] = path
                else:
                    capture = path.stem.split("_")[0]
                    self.audio[(performance, capture)] = path
        self.info, self.chords = {}, {}

    def labels(self, performance):
        """Chord list per performance: (k, start, end, harte, sounding, raw)."""
        if performance in self.chords:
            return self.chords[performance]
        quality_name = performance.split("|")[2]
        quality = self.table.get(quality_name)
        notes = parse(self.midi[performance].read_bytes())
        windows = gt.chord_windows(notes, self.span, self.lead)
        fraction = self.t["A4_sounding_fraction"]
        soundings = [
            sounding_classes(group, start, end, fraction) for start, end, group in windows.values()
        ]
        roots, anchor = gt.anchored_roots(quality, soundings) if quality else (None, None)
        rows = []
        for index, (k, (start, end, group)) in enumerate(windows.items()):
            if roots is None:
                label = "X" if quality else "OOV:" + quality_name
            else:
                label = gt.harte(roots[index], quality, min(n[2] for n in group))
            rows.append((k, start, end, label, soundings[index], quality_name, anchor))
        self.chords[performance] = rows
        return rows

    # A2
    def a2(self):
        rows, bad = [], 0
        for (performance, capture), path in sorted(self.audio.items()):
            info = inventory(path.read_bytes())
            paired = performance in self.midi
            self.info[(performance, capture)] = info
            rows.append(
                dict(
                    file=path.name, performance=performance, capture=capture, paired=paired, **info
                )
            )
            bad += (not info["decode_ok"]) or (not paired)
        performances = {p for p, _ in self.audio}
        fraction = bad / len(rows) if rows else 1.0
        return dict(
            status="fail" if fraction > self.t["A2_max_bad_audio_fraction"] else "pass",
            audio_files=len(rows),
            bad_audio_files=bad,
            bad_fraction=fraction,
            performances=len(performances),
            captures_per_performance=dict(
                Counter(sum((p, c) in self.audio for c in gt.CAPTURES) for p in performances)
            ),
            midi_without_audio=sorted(set(self.midi) - performances),
            junk_entries_excluded=len(self.junk),
            junk_examples=self.junk[:10],
            formats=dict(
                Counter(
                    f"{r['capture']}:{r.get('sample_rate')}Hz/{r.get('channels')}ch/{r.get('dtype')}"
                    for r in rows
                )
            ),
            total_audio_seconds=sum(r.get("duration", 0) for r in rows),
            rows=rows,
        )

    # A3
    def a3(self):
        segments, files_without_anchor = [], []
        for performance in sorted(self.midi):
            chords = self.labels(performance)
            if chords and chords[0][6] is None:
                files_without_anchor.append(performance)
            previous_end = 0.0
            for k, start, end, label, _, raw, _ in chords:
                if start > previous_end:
                    segments.append(("gap", "X", previous_end, start))
                segments.append((raw, label, start, end))
                previous_end = max(previous_end, end)
        result = account(segments)
        hours = result["encodable_hours"]
        return dict(
            status="fail" if hours < self.t["A3_min_encodable_hours"] else "pass",
            declared_table=self.table,
            table_note=self.spec["conversion_note"],
            label_rule=self.spec["label_rule"],
            performances=len(self.midi),
            chords=sum(len(self.labels(p)) for p in self.midi),
            files_without_root_anchor=files_without_anchor,
            seconds_basis="per performance (one MIDI timeline); each performance has up to 4 "
            "captures of the same labels",
            raw_seconds=result.pop("raw_seconds"),
            conversion_examples=dict(list(result.pop("conversion").items())[:20]),
            **result,
        )

    # A4
    def a4(self):
        gating, roots_fit, per_quality = [], Counter(), Counter()
        for performance in sorted(self.midi):
            for k, start, end, label, sounding, raw, anchor in self.labels(performance):
                quality = self.table.get(raw)
                if quality:
                    roots_fit[len(gt.fitting_roots(quality, sounding)) > 0] += 1
                if encode(label) <= 0:
                    continue
                kind = content_class(chord_set(label), sounding)
                per_quality[f"{raw}:{kind}"] += 1
                gating.append((label, end - start, kind, hidden_extension(label, sounding)))
        summary = content_summary(gating)
        status, mask = "pass", None
        if (
            not gating
            or summary["exact_plus_superset_fraction"] < self.t["A4_min_exact_plus_superset"]
        ):
            status = "fail"
        elif (summary["hidden_extension_rate"] or 0) >= self.t["A4_hidden_extension_mask_rate"]:
            status, mask = "mask", "root+triad-only loss (hidden extensions)"
        return dict(
            status=status,
            mask=mask,
            rule=self.spec["a4"],
            gating=summary,
            chords_where_named_quality_fits_some_root=dict(
                fits=roots_fit[True], does_not_fit=roots_fit[False]
            ),
            class_counts_by_named_quality=dict(sorted(per_quality.items())),
        )

    # A5
    def a5(self, probes):
        tolerance = self.t["A5_tolerance_seconds"]
        lag_tolerance = self.t["A5_capture_lag_tolerance_seconds"]
        hits, rows = [], []
        for performance, _ in probes:
            chords = self.labels(performance)
            boundaries = [c[1] for c in chords]
            di_path = self.audio.get((performance, "directinput"))
            samples, rate = mono(di_path.read_bytes())
            detected = onsets(samples, rate)
            result = boundary_hits(boundaries, detected, tolerance)
            hits.extend(h for _, _, h in result)
            reference = envelope(samples, rate)
            lags = {}
            for capture in gt.CAPTURES[1:]:
                path = self.audio.get((performance, capture))
                if path is None:
                    continue
                other, other_rate = mono(path.read_bytes())
                if other_rate != rate:
                    raise ValueError("Capture sample rates differ within a performance")
                lag = best_lag(reference, envelope(other, other_rate), rate)
                lags[capture] = dict(
                    lag_seconds=lag,
                    within_tolerance=abs(lag) <= lag_tolerance,
                    recorded_offset=None if abs(lag) <= lag_tolerance else lag,
                )
            rows.append(
                dict(
                    performance=performance,
                    boundaries=len(boundaries),
                    hits=sum(h for _, _, h in result),
                    median_distance_s=(
                        statistics.median([d for _, d, _ in result if d is not None])
                        if result
                        else None
                    ),
                    capture_lag_vs_directinput=lags,
                )
            )
        # -40 dB mask inside the chord extents, on every DI recording.
        labelled = masked = 0.0
        threshold = self.t["A5_silence_db"]
        for performance in sorted(self.midi):
            path = self.audio.get((performance, "directinput"))
            if path is None:
                continue
            samples, rate = mono(path.read_bytes())
            db = level_db(samples)
            frame = HOP / rate
            for _, start, end, label, *_ in self.labels(performance):
                if encode(label) <= 0:
                    continue
                lo, hi = int(start / frame), int(np.ceil(end / frame))
                loud = db[lo:hi] >= threshold
                labelled += loud.sum() * frame
                masked += (~loud).sum() * frame
        lengths = [c[2] - c[1] for p in self.midi for c in self.labels(p) if encode(c[3]) > 0]
        fraction = float(np.mean(hits)) if hits else None
        failed = fraction is None or fraction < self.t["A5_min_boundary_hit_fraction"]
        return dict(
            status="fail" if failed else "pass",
            rule=self.spec["a5"],
            tolerance_seconds=tolerance,
            probe_boundaries=len(hits),
            probe_hit_fraction=fraction,
            probes=rows,
            captures_outside_lag_tolerance=sum(
                not v["within_tolerance"]
                for r in rows
                for v in r["capture_lag_vs_directinput"].values()
            ),
            directinput_mask=dict(
                threshold_db=threshold,
                labelled_hours_after_mask=labelled / 3600,
                x_hours_inside_chord_extents=masked / 3600,
            ),
            chord_extent_seconds=dict(
                count=len(lengths),
                median=statistics.median(lengths) if lengths else None,
                min=min(lengths) if lengths else None,
                max=max(lengths) if lengths else None,
            ),
        )

    # A6
    def a6(self, references):
        hashes = {
            f"{p}|{c}": hashlib.sha256(path.read_bytes()).hexdigest()
            for (p, c), path in self.audio.items()
        }
        leak = leakage(hashes, references)
        groups = [dict(unit=f"{p}|{c}", group=p, capture=c) for (p, c) in sorted(self.audio)]
        return dict(
            status="fail" if leak["reference_matches"] else "pass",
            group_key=self.spec["a6_group_key"],
            audio_files_hashed=len(hashes),
            **leak,
            groups_count=len({g["group"] for g in groups}),
            other_leakage="player identity vs GuitarSet players unknown (no hash can show it)",
            groups=groups,
        )

    def probe_candidates(self):
        return sorted({p for p, _ in self.audio if (p, "directinput") in self.audio})

    def probe_sample(self, seed):
        performances = sample(self.probe_candidates(), 10, seed)
        rng = np.random.default_rng(seed)
        result = []
        for performance in performances:
            captures = [c for c in gt.CAPTURES if (performance, c) in self.audio]
            result.append((performance, captures[int(rng.integers(len(captures)))]))
        return result

    def probe_file(self, probe):
        return self.audio[tuple(probe)]

    def listening_audio(self, unit):
        performance, capture = unit
        return self.audio[(performance, capture)]

    def listening_candidates(self):
        result = []
        for performance in sorted(self.midi):
            if (performance, "micamp") not in self.audio:
                continue
            for k, start, end, label, _, raw, _ in self.labels(performance):
                if encode(label) > 0:
                    result.append(
                        (f"{performance}#{k:02d}", (performance, "micamp"), raw, label, start, end)
                    )
        return result


def envelope(samples, rate):
    import librosa

    return librosa.onset.onset_strength(y=samples, sr=rate, hop_length=LAG_HOP)


def best_lag(reference, other, rate):
    """Lag (s) of `other` behind `reference` maximizing onset-envelope cross-correlation."""
    limit = int(LAG_WINDOW * rate / LAG_HOP)
    n = min(len(reference), len(other))
    a = reference[:n] - reference[:n].mean()
    b = other[:n] - other[:n].mean()
    best, value = 0, -np.inf
    for shift in range(-limit, limit + 1):
        if shift >= 0:
            score = float(np.dot(a[: n - shift], b[shift:]))
        else:
            score = float(np.dot(a[-shift:], b[: n + shift]))
        if score > value:
            best, value = shift, score
    return best * LAG_HOP / rate
