"""AUX-AUDIT-v2.2 V2: synthetic string mixes with a known tuning offset.

The protocol fixes the ranges below; the shape of the decay, the noise reference and the harmonic
limit are implementer readings (see the config).
"""

import numpy as np

from acr.data.auxaudit.note_tuning import frequency

RATE = 22050
VIBRATO_HZ = (5.0, 6.5)
VIBRATO_CENTS = (0.0, 35.0)
NOTE_OFFSET_CENTS = 15.0
LEVEL_DB = 20.0
DECAY_DB = (0.0, 20.0)  # fall of each note over the clip
NOISE_DB = -40.0
COMMON_OFFSET_CENTS = 60.0


def mix(notes, seconds, rng):
    """(float32 samples, true median offset in cents)."""
    t = np.arange(int(round(seconds * RATE))) / RATE
    common = rng.uniform(-COMMON_OFFSET_CENTS, COMMON_OFFSET_CENTS)
    offsets = common + rng.uniform(-NOTE_OFFSET_CENTS, NOTE_OFFSET_CENTS, len(notes))
    total = np.zeros(len(t))
    for note, offset in zip(notes, offsets, strict=True):
        speed, depth = rng.uniform(*VIBRATO_HZ), rng.uniform(*VIBRATO_CENTS)
        cents = offset + depth * np.sin(2 * np.pi * (speed * t + rng.uniform()))
        instant = frequency(note) * 2.0 ** (cents / 1200)
        phase = 2 * np.pi * np.cumsum(instant) / RATE
        level = rng.uniform(-LEVEL_DB, 0.0) - rng.uniform(*DECAY_DB) * t / seconds
        tone = np.zeros(len(t))
        for h in range(1, int(0.5 * RATE / instant.max()) + 1):
            tone += np.sin(h * phase + 2 * np.pi * rng.uniform()) / h
        total += 10.0 ** (level / 20) * tone
    rms = np.sqrt(np.mean(total**2))
    total += rng.normal(0.0, rms * 10.0 ** (NOISE_DB / 20), len(t))
    return (0.5 * total / np.abs(total).max()).astype(np.float32), float(np.median(offsets))
