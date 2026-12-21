"""AUX-AUDIT-v1.1 jazznet: A3' (J1 labels), A4' (v1 chord gate + J2 report), A5' (C1, J3, J4)."""

from collections import Counter, defaultdict
import statistics

import librosa
import numpy as np

from acr.common.io import read_json
from acr.data.auxaudit import jazznet as jn
from acr.data.auxaudit import progression as pg
from acr.data.auxaudit.labels import account
from acr.data.auxaudit.midi import parse
from acr.data.auxaudit.signal import HOP, boundary_hits, level_db, mono, onsets
from acr.data.auxaudit.timing import first_chord_class, span_max_db, split_initial
from acr.experiments.auxaudit.common import sample, where
from acr.experiments.auxaudit.jazznet import Jazznet
from acr.vocabulary import encode

J4_CLIPS = ("C-6-I-i#-ii-V-188", "F-4-I-i#-ii-V-102", "F-4-ii-V-I-maj-18")
CLUSTER_GAP = 0.05
CHORD_SPAN = 2.0


class JazznetV11(Jazznet):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.new = cfg["new_thresholds"]
        self.labelled = {}

    def notes(self, name):
        return parse(self.midi[name].read_bytes())

    def progression(self, name):
        """J1 + J2 result for one progression clip (cached)."""
        if name not in self.labelled:
            key = jn.parse_name(name)[0]
            self.labelled[name] = pg.label_clip(
                self.notes(name),
                key,
                self.meta[name]["mode"],
                self.t["A4_sounding_fraction"],
                CLUSTER_GAP,
            )
        return self.labelled[name]

    def progression_names(self):
        return sorted(
            n
            for n, row in self.meta.items()
            if row["type"] == "progression" and n in self.audio and n in self.midi
        )

    def segments(self):
        """(raw, harte, start, end): chord clips as in v1; progressions per J1/J2, rest X."""
        result = []
        for name in sorted(self.audio):
            if name not in self.meta or not self.info.get(name, {}).get("decode_ok"):
                continue
            row, duration = self.meta[name], self.duration(name)
            if row["type"] == "chord":
                result.append((row["mode"], self.harte(name), 0.0, duration))
                continue
            clip = self.progression(name)
            if not clip["count_ok"]:
                result.append((row["mode"] + "[count-mismatch]", "X", 0.0, duration))
                continue
            cursor = 0.0
            for k, span in enumerate(clip["spans"]):
                start, stop = min(span["start"], duration), min(span["end"], duration)
                if start > cursor:
                    result.append(("progression-gap", "X", cursor, start))
                if stop > start:
                    result.append((f"{row['mode']}[{k}]", span["label"], start, stop))
                cursor = max(cursor, stop)
            if duration > cursor:
                result.append(("progression-tail", "X", cursor, duration))
        return result

    # A3'
    def a3(self):
        names = self.progression_names()
        mismatched = [n for n in names if not self.progression(n)["count_ok"]]
        mismatch_fraction = len(mismatched) / len(names) if names else 1.0
        rules, drift = Counter(), []
        for name in names:
            clip = self.progression(name)
            for k, span in enumerate(clip["spans"]):
                rules[span["rule"]] += 1
                drift.append(abs(span["start"] - CHORD_SPAN * k))
        result = account(self.segments())
        hours = result["encodable_hours"]
        raw = defaultdict(float)
        for symbol, seconds in result.pop("raw_seconds").items():
            raw[symbol.split("[")[0]] += seconds
        result.pop("conversion")
        failures = []
        if hours < self.t["A3_min_encodable_hours"]:
            failures.append("encodable hours below the v1 minimum")
        if mismatch_fraction > self.new["J1_max_count_mismatch_fraction"]:
            failures.append("J1 cluster-count mismatch above 2% of progression clips")
        return dict(
            status="fail" if failures else "pass",
            failures=failures,
            rules=dict(J1=self.cfg["amendments"]["J1"], J2=self.cfg["amendments"]["J2"]),
            chord_clip_table=self.spec["conversion_table"]["chord"],
            progression_clips=len(names),
            j1_count_mismatch_clips=len(mismatched),
            j1_count_mismatch_fraction=mismatch_fraction,
            j1_count_mismatch_examples=mismatched[:20],
            j1_max_abs_start_minus_2k_seconds=max(drift) if drift else None,
            j1_median_abs_start_minus_2k_seconds=statistics.median(drift) if drift else None,
            j2_rule_counts=dict(sorted(rules.items())),
            raw_seconds_by_mode=dict(sorted(raw.items())),
            label_extent_note="seconds before the -40 dB masks; A5' reports the masked extent",
            **result,
        )

    # A4'
    def a4(self):
        result = super().a4()  # v1 gate on chord clips (unchanged)
        agreement, by_numeral = Counter(), defaultdict(Counter)
        groups = defaultdict(Counter)
        resolved = total = 0
        for name in self.progression_names():
            clip = self.progression(name)
            row = self.meta[name]
            if not clip["count_ok"]:
                groups[(row["mode"], row["inversion"])][("count-mismatch",)] += 1
                continue
            sequence = []
            for span in clip["spans"]:
                total += 1
                if span["root"] is None:
                    sequence.append("X")
                    continue
                resolved += 1
                offset = pg.numeral_root(span["numeral"])
                agree = offset is not None and span["relative"] == offset
                agreement[agree] += 1
                by_numeral[span["numeral"]][agree] += 1
                bass = span["label"].split("/")[1] if "/" in span["label"] else ""
                sequence.append(f"{span['relative']}:{span['quality']}/{bass}")
            groups[(row["mode"], row["inversion"])][tuple(sequence)] += 1
        modal = sum(c.most_common(1)[0][1] for c in groups.values())
        clips = sum(sum(c.values()) for c in groups.values())
        result["progressions_j2_not_gated"] = dict(
            note="A4 is not gated for progressions (labels come from the same MIDI)",
            chords=total,
            resolved_chords=resolved,
            resolved_fraction=resolved / total if total else None,
            numeral_root_agreement=agreement[True] / resolved if resolved else None,
            numeral_root_agreement_by_numeral={
                k: dict(agree=v[True], disagree=v[False]) for k, v in sorted(by_numeral.items())
            },
            relative_sequence_groups=len(groups),
            relative_sequence_consistency=modal / clips if clips else None,
            consistency_rule="share of clips whose relative sequence (root above key, quality, "
            "bass degree; X kept) equals the modal sequence of their (pattern, inversion) group",
        )
        return result

    def score(self, name, tolerance):
        """C1-split boundary hits of one clip (derived boundaries = J1 cluster starts)."""
        samples, rate = mono(self.audio[name].read_bytes())
        detected = onsets(samples, rate)
        boundaries = [s[0] for s in pg.chord_spans(self.notes(name), CLUSTER_GAP)]
        kept, initial = split_initial(boundaries, rate)
        result = boundary_hits(kept, detected, tolerance)
        return dict(
            clip=name,
            type=self.meta[name]["type"],
            boundaries=len(kept),
            hits=sum(h for _, _, h in result),
            distances=[d for _, d, _ in result],
            clip_initial_excluded=len(initial),
            clip_initial_nearest_onset=[
                None if not len(detected) else float(np.min(np.abs(detected - b))) for b in initial
            ],
            detected_onsets=len(detected),
        )

    def j4_clip(self, name, tolerance, threshold):
        samples, rate = mono(self.audio[name].read_bytes())
        db = level_db(samples)
        notes = self.notes(name)
        spans = pg.chord_spans(notes, CLUSTER_GAP)
        first_start, first_end = spans[0][0], (spans[1][0] if len(spans) > 1 else spans[0][1])
        detected = onsets(samples, rate)
        envelope = librosa.onset.onset_strength(y=samples, sr=rate, hop_length=HOP)
        in_first = [n for n in notes if n[0] < CHORD_SPAN]
        first_frames = float(db[:10].max()) if len(db) else None
        near = bool(len(detected)) and float(np.min(np.abs(detected - first_start))) <= tolerance
        first_db = span_max_db(db, rate, first_start, first_end)
        frames = np.arange(len(db)) * HOP / rate
        return dict(
            clip=name,
            rms_db_0_2=dict(
                max=float(db[frames < 2].max()),
                mean=float(db[frames < 2].mean()),
            ),
            rms_db_2_4=dict(
                max=float(db[(frames >= 2) & (frames < 4)].max()),
                mean=float(db[(frames >= 2) & (frames < 4)].mean()),
            ),
            midi_notes_0_2=[[round(n[0], 6), round(n[1], 6), n[2]] for n in in_first],
            onset_envelope_first_10_frames=[round(float(v), 4) for v in envelope[:10]],
            detected_onsets=[round(float(t), 6) for t in detected],
            first_cluster_start=first_start,
            first_10_frames_max_db=first_frames,
            first_span_max_db=first_db,
            onset_within_tolerance_of_first_cluster=near,
            j4_class=first_chord_class(
                first_start,
                HOP / rate,
                bool(spans[0][2]),
                first_frames,
                first_db,
                threshold,
                near,
            ),
        )

    # A5'
    def a5(self, probes):
        tolerance = self.t["A5_tolerance_seconds"]
        threshold = self.t["A5_silence_db"]
        excluded = set(probes)
        pool = [n for n in self.progression_names() if n not in excluded]
        fresh = sample(pool, 10, self.cfg["probe_seed_j3"])
        gate_rows = [self.score(n, tolerance) for n in fresh]
        v1_rows = [self.score(n, tolerance) for n in probes]
        boundaries = sum(r["boundaries"] for r in gate_rows)
        hits = sum(r["hits"] for r in gate_rows)
        fraction = hits / boundaries if boundaries else None
        v1_b = sum(r["boundaries"] for r in v1_rows)
        j4 = [self.j4_clip(n, tolerance, threshold) for n in J4_CLIPS]
        unexplained = [r["clip"] for r in j4 if r["j4_class"] == "U"]
        # Census (R) and the energy mask over every progression clip.
        render_silent, labelled, masked = [], 0.0, 0.0
        drift = []
        for name in self.progression_names():
            samples, rate = mono(self.audio[name].read_bytes())
            db = level_db(samples)
            spans = pg.chord_spans(self.notes(name), CLUSTER_GAP)
            end = spans[1][0] if len(spans) > 1 else spans[0][1]
            first_db = span_max_db(db, rate, spans[0][0], end)
            if spans[0][2] and first_db is not None and first_db < threshold:
                render_silent.append(name)
            drift.extend(abs(s[0] - CHORD_SPAN * k) for k, s in enumerate(spans))
            clip = self.progression(name)
            if not clip["count_ok"]:
                continue
            frame = HOP / rate
            starts = np.arange(len(db)) * frame
            for span in clip["spans"]:
                if encode(span["label"]) <= 0:
                    continue
                inside = (starts >= span["start"] - 1e-9) & (starts < span["end"] - 1e-9)
                loud = db[inside] >= threshold
                labelled += loud.sum() * frame
                masked += (~loud).sum() * frame
        clips = len(self.progression_names())
        r_rate = len(render_silent) / clips if clips else 1.0
        failures = []
        if fraction is None or fraction < self.t["A5_min_boundary_hit_fraction"]:
            failures.append("J3 probe boundary hit fraction below 90%")
        if len(unexplained) > self.new["J4_max_unexplained"]:
            failures.append("J4 unexplained clip(s): " + ", ".join(unexplained))
        if r_rate > self.new["J4_max_render_silent_fraction"]:
            failures.append("J4 render-silent rate above 2%")
        v1_timing = read_json(where(self.cfg, "v1_reports", "jazznet") / "timing.json")
        return dict(
            status="fail" if failures else "pass",
            failures=failures,
            rules=dict(
                C1=self.cfg["amendments"]["C1"],
                J3=self.cfg["amendments"]["J3"],
                J4=self.cfg["amendments"]["J4"],
            ),
            tolerance_seconds=tolerance,
            j3_probe_seed=self.cfg["probe_seed_j3"],
            j3_candidates=len(pool),
            probe_boundaries=boundaries,
            probe_hit_fraction=fraction,
            probes=gate_rows,
            clip_initial_boundaries_excluded=sum(r["clip_initial_excluded"] for r in gate_rows),
            v1_probes_rescored_not_gated=dict(
                boundaries=v1_b,
                hit_fraction=sum(r["hits"] for r in v1_rows) / v1_b if v1_b else None,
                clip_initial_excluded=sum(r["clip_initial_excluded"] for r in v1_rows),
                probes=v1_rows,
            ),
            j4_clips=j4,
            j4_unexplained=unexplained,
            j4_census=dict(
                progression_clips=clips,
                render_silent_clips=len(render_silent),
                render_silent_fraction=r_rate,
                render_silent_examples=render_silent[:20],
            ),
            j1_max_abs_start_minus_2k_seconds=max(drift) if drift else None,
            progression_energy_mask=dict(
                threshold_db=threshold,
                labelled_hours_after_mask=labelled / 3600,
                x_hours_inside_labelled_spans=masked / 3600,
            ),
            chord_clip_mask_carried_over_from_v1=v1_timing["chord_clip_mask"],
        )

    def listening_candidates(self):
        """v1 chord clips plus the labelled progression chords (v1.1 labels)."""
        result = super().listening_candidates()
        for name in self.progression_names():
            if not self.info.get(name, {}).get("decode_ok"):
                continue
            clip = self.progression(name)
            if not clip["count_ok"]:
                continue
            mode = self.meta[name]["mode"]
            for k, span in enumerate(clip["spans"]):
                if encode(span["label"]) > 0:
                    stop = min(span["end"], self.duration(name))
                    result.append(
                        (f"{name}#{k}", name, f"{mode}[{k}]", span["label"], span["start"], stop)
                    )
        return sorted(result)
