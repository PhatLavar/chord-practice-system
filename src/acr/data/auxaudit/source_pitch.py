"""AUX-AUDIT-v2.3 sections 1 and 2: does a source note sound at its listed pitch?

Every constant is fixed by the locked protocol. Offsets are cents from the listed pitch at A440.
Nothing here reads a label comparison, a win or a score.
"""

import hashlib

import numpy as np

from acr.data.auxaudit.note_tuning import HIGHEST_FRACTION, LOWEST_HZ, frequency, spectrum

OFFSETS = np.arange(-450, 451, 5)
HARMONICS = range(1, 5)
SMOOTH_CENTS = 30.0  # standard deviation, cut at 3
OTHER_HARMONICS = np.arange(1, 9)
SHARED_CENTS = 90.0
SHARED_BINS = 4.0  # / T Hz
WINDOW_CENTS = 50
MAX_CLIPS = 24
MIN_CLIPS = 5
TIE_PREFIX = "20261226:"
FAR_CENTS = 70  # N1
FAR_DB = 3.0
CENTRE_CENTS = 30
BORDER_CENTS = 50  # N2
SECOND_CENTS = 100
SECOND_DB = 3.0
AUDIBLE_DB = 10.0  # N4
REMOVING = ("N1", "N3")
_REACH = int(3 * SMOOTH_CENTS)
_KERNEL = np.exp(-0.5 * (np.arange(-_REACH, _REACH + 1) / SMOOTH_CENTS) ** 2)
_KERNEL /= _KERNEL.sum()
_GRID = np.arange(OFFSETS[0] - _REACH, OFFSETS[-1] + _REACH + 1)
_WINDOW = np.abs(OFFSETS) <= WINDOW_CENTS


# Clip choice


def choose_clips(partners, limit=MAX_CLIPS):
    """At most `limit` clips of one source note. `partners`: {clip: names of its other notes}.

    Each step takes the clip whose most-used partner has been used least so far in this choice;
    ties go to the smallest SHA-256 of the prefix and the clip name.
    """
    order = {c: hashlib.sha256((TIE_PREFIX + c).encode()).hexdigest() for c in partners}
    used, left, chosen = {}, set(partners), []
    while left and len(chosen) < limit:
        clip = min(left, key=lambda c: (max(used.get(p, 0) for p in partners[c]), order[c]))
        left.remove(clip)
        chosen.append(clip)
        for p in partners[clip]:
            used[p] = used.get(p, 0) + 1
    return chosen


# One note in one clip


def open_offsets(note, listed, seconds, rate):
    """{harmonic: bool per offset}: offsets that no harmonic of another listed note comes near."""
    others = [frequency(m) * OTHER_HARMONICS for m in set(listed) if m != note]
    others = np.concatenate(others) if others else np.empty(0)
    result = {}
    for h in HARMONICS:
        nominal = h * frequency(note)
        if not LOWEST_HZ <= nominal <= HIGHEST_FRACTION * rate:
            continue
        f = nominal * 2.0 ** (OFFSETS[:, None] / 1200)
        near = np.abs(1200 * np.log2(others / f)) <= SHARED_CENTS
        near |= np.abs(others - f) <= SHARED_BINS / seconds
        inside = f[:, 0] * 2.0 ** (_REACH / 1200) <= rate / 2
        result[h] = inside & ~near.any(axis=1)
    return result


def is_usable(opened):
    return any(bool(mask[_WINDOW].all()) for mask in opened.values())


def level(freqs, power, nominal):
    """Smoothed power in dB at every tested offset from `nominal` Hz."""
    values = np.interp(nominal * 2.0 ** (_GRID / 1200), freqs, power)
    smooth = np.convolve(values, _KERNEL, mode="valid")[:: int(OFFSETS[1] - OFFSETS[0])]
    return 10 * np.log10(np.maximum(smooth, 1e-30))


def profiles(samples, rate, start, end, notes, listed):
    """[(profile over OFFSETS with NaN where nothing is open, audible dB) or None if not usable]
    for each MIDI note of `notes` on [start, end)."""
    part = np.asarray(samples[int(round(start * rate)) : int(round(end * rate))], dtype=np.float64)
    freqs, magnitude = spectrum(part, rate)
    power, result = magnitude**2, []
    for note in notes:
        opened = open_offsets(note, listed, len(part) / rate, rate)
        if not is_usable(opened):
            result.append(None)
            continue
        total, count, audible = np.zeros(len(OFFSETS)), np.zeros(len(OFFSETS)), []
        for h, mask in opened.items():
            if not mask.any():
                continue
            values = level(freqs, power, h * frequency(note))
            top = values[_WINDOW].max()
            total[mask] += values[mask] - top
            count[mask] += 1
            audible.append(top - np.median(values[mask]))
        profile = np.full(len(OFFSETS), np.nan)
        profile[count > 0] = total[count > 0] / count[count > 0]
        result.append((profile, float(np.mean(audible))))
    return result


# One note over its clips


def judge(measured):
    """Verdict of one source note from the `profiles` entries of its chosen clips.

    `code` is the first match of N3, N1, N2, N4 ('' = OK); `conditions` lists every one that holds
    on its own.
    """
    usable = [m for m in measured if m is not None]
    audible = float(np.median([a for _, a in usable])) if usable else None
    result = dict(usable_clips=len(usable), x_star=None, margin_db=None, second_db=None)
    result.update(audible_db=audible)
    quiet = audible is not None and audible < AUDIBLE_DB
    if len(usable) < MIN_CLIPS:
        return dict(result, code="N3", conditions=["N3"] + ["N4"] * quiet)
    table = np.stack([p for p, _ in usable])
    enough = np.flatnonzero(np.isfinite(table).sum(axis=0) >= MIN_CLIPS)
    x, d = OFFSETS[enough], np.nanmedian(table[:, enough], axis=0)
    order = np.argsort(np.abs(x), kind="stable")  # a tie goes to the offset nearest zero
    best = order[int(np.argmax(d[order]))]
    star = int(x[best])
    margin = float(d[best] - d[np.abs(x) <= CENTRE_CENTS].max())
    far = np.abs(x) >= SECOND_CENTS
    second = float(d[far].max() - d[best]) if far.any() else None
    moved = abs(star) >= FAR_CENTS and margin >= FAR_DB
    border = abs(star) > BORDER_CENTS or (second is not None and second >= -SECOND_DB)
    conditions = [c for c, holds in (("N1", moved), ("N2", border), ("N4", quiet)) if holds]
    result.update(x_star=star, margin_db=margin, second_db=second)
    return dict(result, code=conditions[0] if conditions else "", conditions=conditions)
