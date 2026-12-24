"""AUX-AUDIT-v2.3 stage N: synthetic source notes that are drawn once and reused in every clip.

The ranges are those of `string_mix`; only the reuse, the moved notes and the fixed common offset
are new.
"""

import numpy as np

from acr.data.auxaudit import string_mix as mix
from acr.data.auxaudit.note_tuning import frequency


def draw_moves(names, seed, per_distance, distances, extra, extra_distances):
    """{name: (cents, judged)}: `per_distance` notes per distance, half up and half down, then
    `extra` more notes split evenly over `extra_distances` (reported, not judged)."""
    plan = [(c, True) for c in distances for _ in range(per_distance)]
    plan += [(c, False) for c in extra_distances for _ in range(extra // len(extra_distances))]
    if len(names) < len(plan):
        raise ValueError(f"STOP: only {len(names)} notes can be moved")
    chosen = np.random.default_rng([seed, 0]).permutation(sorted(names))[: len(plan)]
    signs = [1 if i % 2 == 0 else -1 for i in range(len(plan))]
    return {
        str(name): (int(sign * cents), judged)
        for name, sign, (cents, judged) in zip(chosen, signs, plan, strict=True)
    }


def draw_note(midi, moved, common, rng):
    """One source note: everything that stays the same in all its clips."""
    offset = common + moved + rng.uniform(-mix.NOTE_OFFSET_CENTS, mix.NOTE_OFFSET_CENTS)
    speed, depth = rng.uniform(*mix.VIBRATO_HZ), rng.uniform(*mix.VIBRATO_CENTS)
    highest = frequency(midi) * 2.0 ** ((offset + depth) / 1200)
    return dict(
        midi=midi,
        offset=offset,
        speed=speed,
        depth=depth,
        vibrato_phase=rng.uniform(),
        level=rng.uniform(-mix.LEVEL_DB, 0.0),
        decay=rng.uniform(*mix.DECAY_DB),
        phases=rng.uniform(size=int(0.5 * mix.RATE / highest)),
    )


def render(notes, seconds, rng):
    """float32 sound of the drawn notes together, with fresh noise from `rng`."""
    t = np.arange(int(round(seconds * mix.RATE))) / mix.RATE
    total = np.zeros(len(t))
    for n in notes:
        cents = n["offset"] + n["depth"] * np.sin(2 * np.pi * (n["speed"] * t + n["vibrato_phase"]))
        phase = 2 * np.pi * np.cumsum(frequency(n["midi"]) * 2.0 ** (cents / 1200)) / mix.RATE
        tone = np.zeros(len(t))
        for h, start in enumerate(n["phases"], 1):
            tone += np.sin(h * phase + 2 * np.pi * start) / h
        total += 10.0 ** ((n["level"] - n["decay"] * t / seconds) / 20) * tone
    rms = np.sqrt(np.mean(total**2))
    total += rng.normal(0.0, rms * 10.0 ** (mix.NOISE_DB / 20), len(t))
    return (0.5 * total / np.abs(total).max()).astype(np.float32)
