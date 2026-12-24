"""One update on weighted streams: sum of weight x CE, each averaged over its own frames."""

import torch
from torch.nn import functional as F

from acr.models.btc import project_to_btc


def optimizer_step(model, optimizer, streams, microbatch):
    """streams: (weight, x, y). One stream of weight 1 equals `btc.optimizer_step`."""
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    result = []
    for weight, x, y in streams:
        labels = project_to_btc(y)
        count = int((labels != -100).sum())
        if not count:
            raise ValueError("A stream has no supervised frame")
        total = 0.0
        for start in range(0, len(x), microbatch):
            logits = model(x[start : start + microbatch].to(device))
            loss = F.cross_entropy(
                logits,
                labels[start : start + microbatch].to(device),
                ignore_index=-100,
                reduction="sum",
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite BTC loss")
            (weight * (loss / count)).backward()
            total += float(loss.detach())
        result.append(dict(loss=total / count, scored_frames=count, windows=len(x)))
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Nonfinite BTC gradient")
    optimizer.step()
    return result
