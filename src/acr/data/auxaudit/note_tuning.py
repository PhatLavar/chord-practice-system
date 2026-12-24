"""AUX-AUDIT-v2.2 section 1: tuning of a clip measured on the partials of its listed notes.

Every constant is fixed by the locked protocol. Offsets are plain cents from A440; +55 is read as
+55, never as -45.
"""

import numpy as np

MIN_FFT = 2**17
HARMONICS = range(1, 7)
LOWEST_HZ = 100.0
HIGHEST_FRACTION = 0.45  # of the sample rate
SHARED_CENTS = 90.0
SHARED_BINS = 4.0  # / T Hz
COARSE_CENTS = np.arange(-80, 81)
SMOOTH_CENTS = 15.0  # standard deviation
FINE_CENTS = 40.0
FLOOR_CENTS = 400.0
STAND_OUT_DB = 10.0
CONVERGED_CENTS = 1.0
MAX_PASSES = 5
MIN_NOTES = 2
MAX_OFFSET_CENTS = 75.0
_REACH = int(3 * SMOOTH_CENTS)
_KERNEL = np.exp(-0.5 * (np.arange(-_REACH, _REACH + 1) / SMOOTH_CENTS) ** 2)
_KERNEL /= _KERNEL.sum()


def frequency(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def usable_partials(notes, seconds, rate):
    """{note: [frequencies]} of partials that no other listed note comes near.

    A note one or more octaves above another listed note is not measured (all its partials are
    also partials of the lower note); a unison counts once.
    """
    notes = sorted(set(notes))
    partials = {
        n: [
            h * frequency(n)
            for h in HARMONICS
            if LOWEST_HZ <= h * frequency(n) <= HIGHEST_FRACTION * rate
        ]
        for n in notes
    }
    result = {}
    for n in notes:
        others = np.array([f for m in notes if m != n for f in partials[m]])
        octave_above = any(m < n and (n - m) % 12 == 0 for m in notes)
        kept = []
        for f in partials[n]:
            near = np.abs(others - f) <= SHARED_BINS / seconds
            near |= np.abs(1200 * np.log2(others / f)) <= SHARED_CENTS
            if not octave_above and not near.any():
                kept.append(f)
        result[n] = kept
    return result


def spectrum(part, rate):
    """(frequencies, magnitudes) of one Hann-windowed, zero-padded FFT."""
    size = max(MIN_FFT, 2 ** int(np.ceil(np.log2(len(part)))))
    window = np.hanning(len(part) + 1)[:-1]
    return np.fft.rfftfreq(size, 1 / rate), np.abs(np.fft.rfft(part * window, size))


def coarse_offset(freqs, magnitude, partials):
    """The whole-cent offset with the largest summed, smoothed square-root magnitude."""
    grid = np.arange(COARSE_CENTS[0] - _REACH, COARSE_CENTS[-1] + _REACH + 1)
    total = np.zeros(len(COARSE_CENTS))
    for f in partials:
        values = np.sqrt(np.interp(f * 2.0 ** (grid / 1200), freqs, magnitude))
        total += np.convolve(values, _KERNEL, mode="valid")
    return float(COARSE_CENTS[int(np.argmax(total))])


def _window(freqs, centre, cents):
    lo, hi = centre * 2.0 ** (np.array([-cents, cents]) / 1200)
    return slice(np.searchsorted(freqs, lo), np.searchsorted(freqs, hi, side="right"))


def partial_offset(freqs, magnitude, partial, offset):
    """Power-weighted centre within +-40 cents of `offset`, or None below the 10 dB limit."""
    centre = partial * 2.0 ** (offset / 1200)
    near = _window(freqs, centre, FINE_CENTS)
    floor = np.median(magnitude[_window(freqs, centre, FLOOR_CENTS)])
    values = magnitude[near]
    if not len(values) or values.max() <= 0 or values.max() < floor * 10 ** (STAND_OUT_DB / 20):
        return None
    power = values**2
    return float((power * 1200 * np.log2(freqs[near] / partial)).sum() / power.sum())


def estimate(samples, rate, notes, start, end):
    """dict(cents or None, notes_measured, reason) for the listed MIDI notes on [start, end)."""
    part = np.asarray(samples[int(round(start * rate)) : int(round(end * rate))], dtype=np.float64)
    if not len(part) or not np.any(part):
        return dict(cents=None, notes_measured=0, reason="silent span")
    usable = usable_partials(notes, len(part) / rate, rate)
    freqs, magnitude = spectrum(part, rate)
    offset = coarse_offset(freqs, magnitude, [f for group in usable.values() for f in group])
    for _ in range(MAX_PASSES):
        per_note = []
        for group in usable.values():
            found = [partial_offset(freqs, magnitude, f, offset) for f in group]
            found = [value for value in found if value is not None]
            if found:
                per_note.append(np.median(found))
        if len(per_note) < MIN_NOTES:
            return dict(cents=None, notes_measured=len(per_note), reason="under 2 notes measured")
        previous, offset = offset, float(np.median(per_note))
        if abs(offset - previous) < CONVERGED_CENTS:
            break
    if abs(offset) > MAX_OFFSET_CENTS:
        return dict(cents=None, notes_measured=len(per_note), reason="offset beyond 75 cents")
    return dict(cents=offset, notes_measured=len(per_note), reason="")
