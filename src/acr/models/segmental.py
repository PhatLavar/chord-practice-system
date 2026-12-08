"""Encoder-only chord recognition with explicit boundaries and optional span pooling."""

import numpy as np
import torch
from torch import nn

from acr.models.ted import load_author

CONDITIONS = ("frame_flat", "span_flat", "span_factor")


def label_spans(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Expected a nonempty label sequence")
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def predicted_spans(logits, length, threshold=0.5):
    """Fixed radius-one local peaks; earliest frame wins an equal-valued plateau."""
    if not 1 <= length <= len(logits) or not 0 < threshold < 1:
        raise ValueError("Invalid observed length or boundary threshold")
    values = logits[:length].detach().sigmoid().cpu().numpy().copy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite boundary predictions")
    values[0] = -np.inf  # Crop start is a mandatory edge, not a predicted change.
    cuts = [0]
    for i in range(1, length):
        right = values[i + 1] if i + 1 < length else -np.inf
        if values[i] > threshold and values[i] > values[i - 1] and values[i] >= right:
            cuts.append(i)
    return list(zip(cuts, cuts[1:] + [length]))


class Encoder(nn.Module):
    """Reuse the pinned author's encoder computations without retaining its decoder."""

    def __init__(self, cfg):
        super().__init__()
        author = load_author(cfg["upstream"], vocabulary_size=289)
        native = author.ChordTransformer(**cfg["model"])
        for name in ("ln_src_enc", "enc_emb", "position_emb_enc", "ln_enc_1", "encoder"):
            self.add_module(name, getattr(native, name))
        self._embed = type(native).enc_embedding
        self._encode = type(native)._encoding

    def forward(self, x):
        return self._encode(self, self._embed(self, spec_seq=x))


class FactorReadout(nn.Module):
    """Joint scores normalized over only 170 legal project symbols, including N/X."""

    def __init__(self, width):
        super().__init__()
        self.root = nn.Linear(width, 13)
        self.quality = nn.Linear(width, 16)
        self.register_buffer(
            "root_ids", torch.tensor([12] + [r for r in range(12) for _ in range(14)] + [12])
        )
        self.register_buffer("quality_ids", torch.tensor([14] + list(range(14)) * 12 + [15]))

    def forward(self, x):
        return self.root(x)[..., self.root_ids] + self.quality(x)[..., self.quality_ids]


class Segmental(nn.Module):
    def __init__(self, encoder, width, condition):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError("Unknown segmental condition")
        self.condition = condition
        self.encoder = encoder
        self.boundary = nn.Linear(width, 1)
        self.head = FactorReadout(width) if condition == "span_factor" else nn.Linear(width, 170)

    def forward(self, x):
        memory = self.encoder(x)
        return memory, self.boundary(memory).squeeze(-1)

    def chord_logits(self, memory, spans):
        if not spans or spans[0][0] != 0 or any(a >= b for a, b in spans):
            raise ValueError("Expected positive, contiguous spans from zero")
        if any(a[1] != b[0] for a, b in zip(spans, spans[1:])) or spans[-1][1] > len(memory):
            raise ValueError("Spans leave gaps or exceed the observed feature range")
        if self.condition == "frame_flat":
            return self.head(memory[: spans[-1][1]])
        pooled = torch.stack([memory[a:b].mean(0) for a, b in spans])
        logits = self.head(pooled)
        lengths = torch.tensor([b - a for a, b in spans], device=memory.device)
        return logits.repeat_interleave(lengths, dim=0)
