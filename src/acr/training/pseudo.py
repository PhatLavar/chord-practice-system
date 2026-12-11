"""S2a objective: S1 human CE plus an alpha-weighted hard pseudo-label CE stream."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from acr.models.btc import project_to_btc

ARMS = ("a", "b", "c", "d")
PSEUDO_ARMS = ("b", "c", "d")
PLAN = Path("configs/student/s2a-pseudo-labels.json")


def load_plan(path=PLAN):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = dict(
        protocol="s2a-segment-structured-pseudo-labels-v1",
        seeds=[20261119, 20261120, 20261121],
        hmm_controls=["a", "d"],
        updates=2000,
        check_every=100,
        global_batch=16,
        microbatch=16,
        learning_rate=1e-4,
        source_proportions=dict(guitarset=1, swd=1, billboard=2),
        student=dict(
            num_layers=4, hidden_size=64, total_key_depth=64, total_value_depth=64, filter_size=64
        ),
    )
    pseudo = dict(
        partition="train_hidden",
        representatives=146,
        frame_stride=2,
        window_frames=108,
        windows_per_update=8,
        rng_seed_offset=1,
        alpha=0.3,
    )
    if (
        any(plan.get(k) != v for k, v in expected.items())
        or sorted(plan["arms"]) != list(ARMS)
        or any(plan["pseudo"].get(k) != v for k, v in pseudo.items())
        or plan["viterbi"]["lambda"] != 3.034423828125
        or plan["smoothing"]["count_tolerance"] != 0.01
    ):
        raise ValueError("Expected the locked S2a pseudo-label protocol")
    return plan


def weighted_ce(logits, targets, weights):
    """Unnormalized duration-weighted CE over BTC targets (-100 ignored) and its mass."""
    if logits.ndim != 3 or logits.shape[1] != 170 or targets.shape != weights.shape:
        raise ValueError("Expected Bx170xT logits and BxT targets/weights")
    if (weights < 0).any() or ((targets != -100) & ((targets < 0) | (targets > 169))).any():
        raise ValueError("Invalid weights or BTC targets")
    valid = targets != -100
    loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
    return (loss * weights).sum(), float((weights * valid).sum())


def optimizer_step(model, optimizer, human, pseudo, arm, device, microbatch, alpha):
    """One update. Arm a: L_h (the S1 human objective); b-d: (1-alpha) L_h + alpha L_p.

    human = (x, project labels, weights); pseudo = (x, BTC targets with X=-100, weights).
    Each stream is normalized by its own global labeled seconds.
    """
    if arm not in ARMS or len(human) != 3 or (arm == "a") != (pseudo is None):
        raise ValueError("Expected a human batch, plus a pseudo batch only for arms b-d")
    if microbatch < 1 or not len(human[0]):
        raise ValueError("Expected a nonempty batch")
    labels = project_to_btc(human[1])
    human_mass = float((human[2] * (labels != -100)).sum())
    if human_mass <= 0:
        raise ValueError("Human batch has no labeled time")
    human_weight = 1.0 if arm == "a" else 1.0 - alpha
    model.train()
    optimizer.zero_grad(set_to_none=True)
    human_total = pseudo_total = 0.0
    for start in range(0, len(human[0]), microbatch):
        x, y, w = (v[start : start + microbatch].to(device) for v in (human[0], labels, human[2]))
        total, _ = weighted_ce(model(x), y, w)
        loss = human_weight * total / human_mass
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite human objective")
        loss.backward()
        human_total += float(total.detach())
    pseudo_mass = 0.0
    if pseudo is not None:
        pseudo_mass = float((pseudo[2] * (pseudo[1] != -100)).sum())
        for start in range(0, len(pseudo[0]), microbatch):
            x, y, w = (v[start : start + microbatch].to(device) for v in pseudo)
            total, _ = weighted_ce(model(x), y, w)
            loss = alpha * total / max(pseudo_mass, 1e-12)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite pseudo objective")
            loss.backward()
            pseudo_total += float(total.detach())
    optimizer.step()
    return dict(
        human_loss=human_total / human_mass,
        pseudo_loss=pseudo_total / pseudo_mass if pseudo_mass > 0 else None,
        human_seconds=human_mass,
        pseudo_seconds=pseudo_mass,
    )
