"""Duration-weighted human CE plus ordinary hard frame/event component transfer."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from acr.models.btc import BTC_QUALITIES, project_to_btc
from acr.vocabulary import COMPONENTS, TRIADS

CONDITIONS = ("human", "F", "E", "FE")
PLAN = Path("configs/student/s1-hard-transfer.json")


def load_plan(path=PLAN):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = dict(
        protocol="s1-frozen-frame-event-hard-transfer-v1",
        seed=20261119,
        conditions=list(CONDITIONS),
        updates=2000,
        check_every=100,
        global_batch=16,
        microbatch=16,
        learning_rate=1e-4,
        auxiliary_weight=0.1,
        components=["root", "triad"],
        source_proportions=dict(guitarset=1, swd=1, billboard=2),
        max_tokens=512,
        student=dict(
            num_layers=4, hidden_size=64, total_key_depth=64, total_value_depth=64, filter_size=64
        ),
        screen=dict(
            billboard_gain_points=1.0,
            maximum_transfer_drop_points=1.0,
            maximum_boundary_f1_drop_points=0.0,
        ),
    )
    if any(plan.get(k) != value for k, value in expected.items()):
        raise ValueError("Expected fixed S1 four-arm hard-transfer protocol")
    return plan


def component_log_probs(logits):
    if logits.ndim != 3 or logits.shape[1] != 170:
        raise ValueError("Expected BTC logits Bx170xT")
    normalizer = logits.logsumexp(1)
    root = [list(range(r * 14, (r + 1) * 14)) for r in range(12)]
    triad = [
        [
            r * 14 + q
            for r in range(12)
            for q, quality in enumerate(BTC_QUALITIES)
            if COMPONENTS[quality][0] == name
        ]
        for name in TRIADS
    ]
    return [
        torch.stack([logits[:, ids].logsumexp(1) - normalizer for ids in groups], dim=-1)
        for groups in (root, triad)
    ]


def losses(logits, human, weights, teachers):
    """Return unnormalized sums and masses; caller supplies global denominators."""
    labels = project_to_btc(human)
    if weights.shape != human.shape or len(teachers) != 2 or (weights < 0).any():
        raise ValueError("Expected observed nonnegative duration weights and F/E targets")
    human_sum = (
        F.cross_entropy(logits, labels, ignore_index=-100, reduction="none") * weights
    ).sum()
    sums, mass = [], []
    log_probs = component_log_probs(logits)
    for target in teachers:
        if target.shape != (*human.shape, 2):
            raise ValueError("Expected BxTx2 component targets")
        total = logits.sum() * 0
        counts = []
        for j, values in enumerate(log_probs):
            y = target[:, :, j]
            valid = y >= 0
            if ((y != -100) & ((y < 0) | (y >= values.shape[-1]))).any():
                raise ValueError("Invalid component class")
            nll = -values.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            total = total + (nll * weights * valid).sum() / 2
            counts.append(float((weights * valid).sum().detach()))
        sums.append(total)
        mass.append(counts)
    return human_sum, sums, mass


def optimizer_step(model, optimizer, batch, condition, device, microbatch, coefficient=0.1):
    if condition not in CONDITIONS or len(batch) != 5:
        raise ValueError("Expected S1 human/F/E/FE global batch")
    x, human, weights, f, e = batch
    if len(x) == 0 or microbatch < 1:
        raise ValueError("Expected nonempty batch")
    observed = float(weights.sum())
    human_mass = float((weights * (human >= 0)).sum())
    if observed <= 0:
        raise ValueError("Batch has no observed time")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    human_total = auxiliary_total = 0.0
    availability = torch.zeros((2, 2))
    for start in range(0, len(x), microbatch):
        parts = [v[start : start + microbatch].to(device) for v in batch]
        logits = model(parts[0])
        hs, auxiliary, counts = losses(logits, parts[1], parts[2], parts[3:])
        teacher_sum = (
            logits.sum() * 0
            if condition == "human"
            else (
                auxiliary[0]
                if condition == "F"
                else auxiliary[1] if condition == "E" else (auxiliary[0] + auxiliary[1]) / 2
            )
        )
        loss = hs / max(human_mass, 1e-12) + coefficient * teacher_sum / observed
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite student objective")
        loss.backward()
        human_total += float(hs.detach())
        auxiliary_total += float(teacher_sum.detach())
        availability += torch.tensor(counts)
    optimizer.step()
    return dict(
        human_loss=human_total / max(human_mass, 1e-12),
        auxiliary_loss=auxiliary_total / observed,
        observed_seconds=observed,
        human_seconds=human_mass,
        teacher_component_seconds=availability.tolist(),
    )
