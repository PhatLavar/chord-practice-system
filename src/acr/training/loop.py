"""Fixed-update training-loop helpers shared by student runs.

Moved unchanged from the closed B2 mixture runner (`acr.experiments.baselines.mixture` at tag
`legacy/pre-refactor-2026-12-11`): source-proportion sampling, the absolute learning-rate
schedule, side-effect-free observation and completed-stage inventory checks.
"""

from contextlib import contextmanager
import random

import numpy as np
import torch

from acr.training import btc


def learning_rate(initial, update, base_budget):
    """Absolute update schedule: a doubled arm shares the entire B-update prefix."""
    factor = 0.25 if update > 3 * base_budget / 4 else (0.5 if update > base_budget / 2 else 1.0)
    return initial * factor


class SourceSampler:
    def __init__(self, sizes, allowed, seed, proportions=None):
        self.sizes, self.allowed = sizes, allowed
        if not allowed or any(sizes[c] < 1 for c in allowed):
            raise ValueError("Missing source training examples")
        self.weights = {c: 1 for c in allowed} if proportions is None else proportions
        if set(self.weights) != set(allowed) or any(
            type(v) is not int or v < 1 for v in self.weights.values()
        ):
            raise ValueError("Expected positive integer source proportions")
        self.rng = {c: np.random.default_rng(seed + i) for i, c in enumerate(sizes)}

    def draw(self, size):
        total = sum(self.weights.values())
        if size % total:
            raise ValueError("Mixed global batch must divide equally into source-proportion cycles")
        # Interleaving keeps partial microbatches from becoming source-specific by accident.
        indices = {
            c: iter(self.rng[c].integers(self.sizes[c], size=size * self.weights[c] // total))
            for c in self.allowed
        }
        return [
            (c, int(next(indices[c])))
            for _ in range(size // total)
            for c in self.allowed
            for _ in range(self.weights[c])
        ]


@contextmanager
def observation(model, device):
    """Keep selection/recognition observation from consuming training RNG or state."""
    mode, before = model.training, btc.state_hash(model)
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if device == "cuda" else None,
    )
    try:
        yield
        if btc.state_hash(model) != before:
            raise ValueError("Observation changed model state")
    finally:
        model.train(mode)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])


def complete(output, expected, kind):
    record = btc.validate_complete(output, expected, kind)
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    if actual != set(record["artifact_sha256"]) | {"run.json"}:
        raise ValueError("Mixture stage inventory changed")
    return record
