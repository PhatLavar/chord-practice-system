"""AUX-AUDIT-v1.2 audio pitch check: crop chroma and transposition scores (protocol section 2).

Everything here is fixed by the locked protocol; there is no tunable parameter and no
calibration. `S_k` is the share of a crop's chroma that falls on the label's pitch classes
moved up by k semitones; a label wins only when it beats every shift that names another set.
"""

import warnings

import librosa
import numpy as np
import soxr

from acr.data.auxaudit.signal import HOP, level_db, onsets

EDGE_SECONDS = 0.05
SILENCE_DB = -40.0
FMIN = 27.5  # A0
OCTAVES = 8  # up to G#8
BINS_PER_OCTAVE = 36
MIDI_RANGE = (21, 116)  # A0..G#8, the semitones covered by FMIN and OCTAVES
TIE = 1e-9
SHIFTS = range(12)


def crop_frames(start, end, rate, samples):
    """Hop-frame range [lo, hi) of a labelled span: 50 ms off each end, snapped inward."""
    lo = int(np.ceil((start + EDGE_SECONDS) * rate / HOP - 1e-6))
    hi = int(np.floor((end - EDGE_SECONDS) * rate / HOP + 1e-6))
    return max(lo, 0), min(hi, samples // HOP)


def keep_mask(samples, rate, after_first_onset):
    """v1 A5 mask: frames >= -40 dB re file maximum, optionally from the first onset on."""
    db = level_db(samples)
    keep = db >= SILENCE_DB
    if after_first_onset:
        detected = onsets(samples, rate)
        onset = float(detected[0]) if len(detected) else 0.0
        keep &= np.arange(len(db)) * HOP / rate >= onset - 1e-9
    return keep


def crop_chroma(samples, rate):
    """[12, frames] magnitude CQT chroma of one crop (tuning fixed at A440)."""
    with warnings.catch_warnings():
        # Crops shorter than the lowest filters are zero-padded by librosa; it warns each time.
        warnings.filterwarnings("ignore", message="n_fft=.* is too large")
        return librosa.feature.chroma_cqt(
            y=samples,
            sr=rate,
            hop_length=HOP,
            fmin=FMIN,
            norm=None,
            tuning=0.0,
            n_octaves=OCTAVES,
            bins_per_octave=BINS_PER_OCTAVE,
        )


def span_vectors(samples, rate, spans, after_first_onset):
    """Per span: (L1-normalised 12-vector or None, kept frames). Mono samples, native rate."""
    keep = keep_mask(samples, rate, after_first_onset)
    result = []
    for start, end in spans:
        lo, hi = crop_frames(start, end, rate, len(samples))
        kept = keep[lo:hi] if hi > lo else np.zeros(0, dtype=bool)
        if not kept.any():
            result.append((None, 0))
            continue
        # The centred transform returns one extra frame at the crop end; frame i covers
        # [i, i + 1) hops as in the v1 mask, so that extra frame is not used.
        chroma = crop_chroma(samples[lo * HOP : hi * HOP], rate)[:, : hi - lo]
        vector = chroma[:, kept].mean(axis=1).astype(np.float64)
        total = vector.sum()
        if total > 0:
            result.append((vector / total, int(kept.sum())))
        else:
            result.append((None, 0))
    return result


def pitch_shift(samples, semitones):
    """Transpose by resampling: play at 2^(k/12) speed. Label times divide by the same ratio."""
    ratio = 2.0 ** (semitones / 12)
    return soxr.resample(samples, ratio, 1.0, quality="HQ"), ratio


def moved(label, k):
    """Label pitch-class set moved up by k semitones."""
    return frozenset((pc + k) % 12 for pc in label)


def scores(vector, label):
    """[S_0..S_11]; all zero when the segment has no kept frame."""
    if vector is None:
        return np.zeros(12)
    return np.array([sum(vector[pc] for pc in sorted(moved(label, k))) for k in SHIFTS])


def judge(vector, label):
    """Win test of one segment: S_0 strictly above every S_k that names a different set."""
    if vector is None:
        return dict(win=False, best_shift=None, s0=None, best_other=None, reason="no kept frame")
    values = scores(vector, label)
    others = [k for k in SHIFTS if moved(label, k) != label]
    best = max(values[k] for k in others)
    shift = next(k for k in others if values[k] >= best - TIE)
    margin = values[0] - best
    if margin > TIE:
        reason = ""
    elif margin >= -TIE:
        reason = "tie with another shift"
    else:
        reason = "another shift scores higher"
    return dict(
        win=not reason,
        best_shift=shift,
        s0=float(values[0]),
        best_other=float(best),
        reason=reason,
    )


def same_sequence(labels, a, b):
    """True when moving every label by a or by b gives the same set sequence."""
    return all(moved(label, a) == moved(label, b) for label in labels)


def summed(vectors, labels):
    return np.sum([scores(v, label) for v, label in zip(vectors, labels)], axis=0)


def flagged(vectors, labels):
    """P2 rule: some k with a different set sequence has a larger summed S_k than k = 0."""
    total = summed(vectors, labels)
    return any(total[k] > total[0] + TIE for k in SHIFTS if k and not same_sequence(labels, k, 0))


def best_shift(vectors, labels):
    """Smallest k with the largest summed S_k; None when no segment has a kept frame."""
    if all(v is None for v in vectors):
        return None
    total = summed(vectors, labels)
    return next(k for k in SHIFTS if total[k] >= total.max() - TIE)


def moved_by(before, after, k, labels):
    """K1: the best shift moved by exactly k, up to the symmetry of the set sequence."""
    if before is None or after is None:
        return False
    return same_sequence(labels, after, before + k)
