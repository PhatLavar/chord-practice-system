"""AUX-AUDIT-v1.1 Guitar-TECHS: G1-G3 labels (A3'), A4' fit + G3 gate, A5' = v1 A5 with C1."""

from collections import Counter
import statistics

import numpy as np

from acr.data.auxaudit import blocks
from acr.data.auxaudit import guitar_techs as gt
from acr.data.auxaudit.labels import account, chord_set, content_class, content_summary
from acr.data.auxaudit.labels import hidden_extension
from acr.data.auxaudit.midi import parse, sounding_classes
from acr.data.auxaudit.signal import HOP, boundary_hits, level_db, mono, onsets
from acr.data.auxaudit.timing import split_initial
from acr.experiments.auxaudit.guitar_techs import GuitarTechs, best_lag, envelope
from acr.vocabulary import encode


class GuitarTechsV11(GuitarTechs):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.new = cfg["new_thresholds"]
        self.analysis = {}

    def analyse(self, performance):
        """G1 candidates, G2 roots, G3 share and final labels for one performance (cached)."""
        if performance in self.analysis:
            return self.analysis[performance]
        raw = performance.split("|")[2]
        quality = self.table.get(raw)
        notes = parse(self.midi[performance].read_bytes())
        windows = gt.chord_windows(notes, self.span, self.lead)
        ks = list(windows)
        fraction = self.t["A4_sounding_fraction"]
        extents = [(start, end) for start, end, _ in windows.values()]
        soundings = [
            sounding_classes(group, start, end, fraction) for start, end, group in windows.values()
        ]
        basses = [min(n[2] for n in group) for _, _, group in windows.values()]
        seconds = [end - start for start, end in extents]
        result = dict(raw=raw, quality=quality, windows=ks, extents=extents, soundings=soundings)
        if quality is None:
            result.update(labels=["OOV:" + raw] * len(ks), share=None, g3_x=False)
            self.analysis[performance] = result
            return result
        found = [blocks.g1_candidates(quality, s) for s in soundings]
        candidate_lists = [roots for roots, _ in found]
        size = blocks.block_size(quality)
        positions = blocks.positions_by_order(ks, size)
        starts = blocks.block_starts(candidate_lists, positions)
        resolved = blocks.g2_roots(quality, candidate_lists, positions, starts)
        roots = [root for root, _ in resolved]
        matched, resolved_seconds = blocks.pattern_share(roots, positions, starts, seconds)
        share = matched / resolved_seconds if resolved_seconds else None
        g3_x = share is not None and share < self.new["G3_min_pattern_share"]
        labels = []
        for root, bass in zip(roots, basses):
            if root is None or g3_x:
                labels.append("X")
            else:
                labels.append(gt.harte(root, quality, bass))
        diagnostics = {}
        for name, alternative in (
            ("window_index", blocks.positions_by_window(ks, size)),
            ("pause_delimited", blocks.positions_by_pause(ks)),
        ):
            alt_starts = blocks.block_starts(candidate_lists, alternative)
            alt_roots = [
                r for r, _ in blocks.g2_roots(quality, candidate_lists, alternative, alt_starts)
            ]
            m, r = blocks.pattern_share(alt_roots, alternative, alt_starts, seconds)
            diagnostics[name] = dict(matched_seconds=m, resolved_seconds=r)
        pause_blocks = Counter(b for b, _ in blocks.positions_by_pause(ks))
        constant, counted = blocks.bass_constancy(roots, positions, basses)
        result.update(
            kinds=[kind for _, kind in found],
            g2_rules=[rule for _, rule in resolved],
            roots=roots,
            seconds=seconds,
            block_size=size,
            matched_seconds=matched,
            resolved_seconds=resolved_seconds,
            share=share,
            g3_x=g3_x,
            labels=labels,
            diagnostics=diagnostics,
            pause_block_sizes=[pause_blocks[b] for b in sorted(pause_blocks)],
            bass_constant=constant,
            bass_counted=counted,
        )
        self.analysis[performance] = result
        return result

    def labels(self, performance):
        """v1 row shape: (k, start, end, harte, sounding, raw, analysis)."""
        if performance in self.chords:
            return self.chords[performance]
        a = self.analyse(performance)
        rows = [
            (k, start, end, label, sounding, a["raw"], a)
            for k, (start, end), label, sounding in zip(
                a["windows"], a["extents"], a["labels"], a["soundings"]
            )
        ]
        self.chords[performance] = rows
        return rows

    # A3'
    def a3(self):
        segments = []
        for performance in sorted(self.midi):
            previous_end = 0.0
            for k, start, end, label, _, raw, _ in self.labels(performance):
                if start > previous_end:
                    segments.append(("gap", "X", previous_end, start))
                segments.append((raw, label, start, end))
                previous_end = max(previous_end, end)
        result = account(segments)
        hours = result["encodable_hours"]
        rules = Counter()
        for performance in self.midi:
            rules.update(self.analyse(performance).get("g2_rules", []))
        return dict(
            status="fail" if hours < self.t["A3_min_encodable_hours"] else "pass",
            rules=dict(
                G1=self.cfg["amendments"]["G1"],
                G2=self.cfg["amendments"]["G2"],
                G3=self.cfg["amendments"]["G3"],
            ),
            declared_table=self.table,
            performances=len(self.midi),
            chords=sum(len(self.labels(p)) for p in self.midi),
            g2_rule_counts=dict(sorted(rules.items())),
            g3_x_performances=sorted(p for p in self.midi if self.analyse(p)["g3_x"]),
            seconds_basis="per performance (one MIDI timeline); each performance has up to 4 "
            "captures of the same labels",
            raw_seconds=result.pop("raw_seconds"),
            conversion_examples=dict(list(result.pop("conversion").items())[:20]),
            **result,
        )

    # A4'
    def a4(self):
        named = fit = 0.0
        kinds = Counter()
        gating = []
        matched = resolved = 0.0
        per_performance = []
        expected = observed = 0
        counts_by_class = Counter()
        diagnostics = Counter()
        bass_constant = bass_counted = 0
        for performance in sorted(self.midi):
            a = self.analyse(performance)
            if a["quality"] is None:
                continue
            for seconds, kind in zip(a["seconds"], a["kinds"]):
                named += seconds
                kinds[kind] += seconds
                if kind != "none":
                    fit += seconds
            for label, (start, end), sounding in zip(a["labels"], a["extents"], a["soundings"]):
                if encode(label) <= 0:
                    continue
                kind = content_class(chord_set(label), sounding)
                gating.append((label, end - start, kind, hidden_extension(label, sounding)))
            triad = a["quality"] in blocks.TRIADS
            file_expected = 39 if triad else 48
            expected += file_expected
            observed += len(a["windows"])
            group = "triad" if triad else "seventh"
            counts_by_class[f"{group}:expected"] += file_expected
            counts_by_class[f"{group}:observed"] += len(a["windows"])
            if a["share"] is not None:
                matched += a["matched_seconds"]
                resolved += a["resolved_seconds"]
            for name, value in a["diagnostics"].items():
                diagnostics[name + ":matched"] += value["matched_seconds"]
                diagnostics[name + ":resolved"] += value["resolved_seconds"]
            bass_constant += a["bass_constant"]
            bass_counted += a["bass_counted"]
            per_performance.append(
                dict(
                    performance=performance,
                    quality=a["quality"],
                    chords=len(a["windows"]),
                    expected_chords=file_expected,
                    block_size=a["block_size"],
                    pause_delimited_block_sizes=a["pause_block_sizes"],
                    resolved_seconds=a["resolved_seconds"],
                    g3_share=a["share"],
                    g3_all_x=a["g3_x"],
                    g3_share_window_index=_share(a["diagnostics"]["window_index"]),
                    g3_share_pause_delimited=_share(a["diagnostics"]["pause_delimited"]),
                    bass_constancy=(
                        a["bass_constant"] / a["bass_counted"] if a["bass_counted"] else None
                    ),
                )
            )
        fit_fraction = fit / named if named else None
        pooled = matched / resolved if resolved else None
        summary = content_summary(gating)
        failures = []
        if fit_fraction is None or fit_fraction < self.t["A4_min_exact_plus_superset"]:
            failures.append("A4' fit seconds below 80% of named-quality seconds")
        if pooled is None or pooled < self.new["G3_min_pattern_share"]:
            failures.append("G3 pooled root-pattern share below 80%")
        status, mask = "pass", None
        if failures:
            status = "fail"
        elif (summary["hidden_extension_rate"] or 0) >= self.t["A4_hidden_extension_mask_rate"]:
            status, mask = "mask", "root+triad-only loss (hidden extensions)"
        return dict(
            status=status,
            mask=mask,
            failures=failures,
            rule=self.cfg["amendments"]["G1"],
            named_quality_seconds=named,
            fit_seconds=fit,
            a4_fit_fraction=fit_fraction,
            seconds_by_candidate_kind=dict(kinds),
            resolved_label_fraction_diagnostic=(
                summary["labelled_seconds"] / named if named else None
            ),
            final_labels=summary,
            g3=dict(
                rule=self.cfg["amendments"]["G3"],
                pooled_share=pooled,
                matched_seconds=matched,
                resolved_seconds=resolved,
                performances_all_x=sum(p["g3_all_x"] for p in per_performance),
                performances_with_share=sum(p["g3_share"] is not None for p in per_performance),
                pooled_share_window_index_diagnostic=_ratio(diagnostics, "window_index"),
                pooled_share_pause_delimited_diagnostic=_ratio(diagnostics, "pause_delimited"),
                bass_constancy_within_blocks=(
                    bass_constant / bass_counted if bass_counted else None
                ),
                chords_observed=observed,
                chords_expected=expected,
                chord_counts_by_class=dict(sorted(counts_by_class.items())),
                per_performance=per_performance,
            ),
        )

    # A5' = v1 A5 with C1 (clip-initial boundaries excluded and reported)
    def a5(self, probes):
        tolerance = self.t["A5_tolerance_seconds"]
        lag_tolerance = self.t["A5_capture_lag_tolerance_seconds"]
        hits, rows, initial_total = [], [], 0
        for performance, _ in probes:
            chords = self.labels(performance)
            samples, rate = mono(self.audio[(performance, "directinput")].read_bytes())
            kept, initial = split_initial([c[1] for c in chords], rate)
            initial_total += len(initial)
            detected = onsets(samples, rate)
            result = boundary_hits(kept, detected, tolerance)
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
            distances = [d for _, d, _ in result if d is not None]
            rows.append(
                dict(
                    performance=performance,
                    boundaries=len(kept),
                    hits=sum(h for _, _, h in result),
                    clip_initial_excluded=len(initial),
                    median_distance_s=statistics.median(distances) if distances else None,
                    capture_lag_vs_directinput=lags,
                )
            )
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
        fraction = float(np.mean(hits)) if hits else None
        failed = fraction is None or fraction < self.t["A5_min_boundary_hit_fraction"]
        return dict(
            status="fail" if failed else "pass",
            rule=self.cfg["amendments"]["GT_A5"],
            tolerance_seconds=tolerance,
            probe_boundaries=len(hits),
            probe_hit_fraction=fraction,
            clip_initial_boundaries_excluded=initial_total,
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
        )


def _share(value):
    if not value["resolved_seconds"]:
        return None
    return value["matched_seconds"] / value["resolved_seconds"]


def _ratio(counter, name):
    resolved = counter[name + ":resolved"]
    return counter[name + ":matched"] / resolved if resolved else None
