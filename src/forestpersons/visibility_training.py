"""Visibility-aware positive classification weighting for FCOS training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from forestpersons.training_sampling import VALID_VISIBILITIES


@dataclass(frozen=True)
class VisibilityLossPlan:
    enabled: bool
    weights: dict[int, float]
    missing_weight: float
    source: dict[str, object]


def load_visibility_loss_plan(path: Path | None) -> VisibilityLossPlan:
    if path is None:
        return VisibilityLossPlan(False, {}, 1.0, {"enabled": False})
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = {int(key): float(value) for key, value in payload["visibility_weights"].items()}
    if set(weights).difference(VALID_VISIBILITIES):
        raise ValueError("Visibility loss weights may only target 20/40/70/100")
    missing = float(payload.get("missing_visibility_weight", 1.0))
    values = torch.tensor([*weights.values(), missing], dtype=torch.float64)
    if not torch.isfinite(values).all() or bool((values <= 0).any()):
        raise ValueError("Visibility loss weights must be finite and positive")
    return VisibilityLossPlan(True, weights, missing, payload)


def normalized_positive_weights(
    targets: torch.Tensor,
    owner_visibility: torch.Tensor,
    plan: VisibilityLossPlan,
    positive_normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if targets.shape != owner_visibility.shape:
        raise ValueError("Target and owner-visibility shapes differ")
    weights = torch.ones_like(targets, dtype=torch.float32)
    positive = targets > 0.5
    if not plan.enabled or not bool(positive.any()):
        count = int(positive.sum().detach().cpu())
        return weights, {
            "raw_positive_mean": 1.0,
            "effective_positive_mean": 1.0,
            "raw_positive_sum": float(count),
            "effective_positive_sum": float(count),
            "positive_count": count,
            "normalizer": 1.0,
        }
    raw = torch.full_like(targets, plan.missing_weight, dtype=torch.float32)
    for visibility, value in plan.weights.items():
        raw = torch.where(owner_visibility == visibility, float(value), raw)
    raw_mean = raw[positive].mean()
    normalizer = float(raw_mean) if positive_normalizer is None else float(positive_normalizer)
    if not torch.isfinite(torch.tensor(normalizer)) or normalizer <= 0:
        raise ValueError("positive_normalizer must be finite and positive")
    weights[positive] = raw[positive] / normalizer
    return weights, {
        "raw_positive_mean": float(raw_mean.detach().cpu()),
        "effective_positive_mean": float(weights[positive].mean().detach().cpu()),
        "raw_positive_sum": float(raw[positive].sum().detach().cpu()),
        "effective_positive_sum": float(weights[positive].sum().detach().cpu()),
        "positive_count": int(positive.sum().detach().cpu()),
        "normalizer": normalizer,
    }


def visibility_weighted_sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    owner_visibility: torch.Tensor,
    plan: VisibilityLossPlan,
    *,
    alpha: float,
    gamma: float,
    positive_normalizer: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    elementwise = alpha_t * (1.0 - p_t).pow(gamma) * bce
    weights, stats = normalized_positive_weights(
        targets, owner_visibility, plan, positive_normalizer
    )
    return (elementwise * weights).mean(), elementwise.mean(), stats
