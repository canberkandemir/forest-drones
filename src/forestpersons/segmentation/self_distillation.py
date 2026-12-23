"""Non-contrastive cross-representation self-distillation (Stage 11.6: Thermal -> AOS).

Implements pixel-exact Thermal Single-View Teacher -> AOS Integral Student pyramid feature
and soft-probability distillation across the four FAPM output scales ``(F_4, F_8, F_16, F_32)``
of ``DinoUNetInspired``, together with strict 6-fold scene-disjoint LOSO leakage guards.

Scope boundary:
  - Stage 11.6 is strictly **non-contrastive** (cosine + channel-standardized L2 feature KD
    and optional soft-probability BCE KD).
  - Contrastive distillation losses (InfoNCE / CRD) belong exclusively to Stage 11.7.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


POSITIVE_AOS_SCENES: tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5", "O6")
EMPTY_AOS_SCENES: tuple[str, ...] = ("F8", "F10")
PROTECTED_AOS_TEST_SCENES: tuple[str, ...] = (
    "F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F9", "F11",
)

CANONICAL_AOS_DISTILL_MODES: tuple[str, ...] = (
    "U_glv_N16_R35_mm",
    "U_glv_N32_R20_mm",
    "U_glv_N32_R35_mm",
    "U_glv_N32_R55_mm",
    "U_glv_N64_R35_mm",
    "U_glv_N96_R55_mm",
    "P_glv_N16_R35_mm",
    "P_glv_N32_R35_mm",
    "P_glv_N64_R35_mm",
    "P_glv_N96_R55_mm",
)


@dataclass(frozen=True)
class DistillationSpec:
    """Immutable specification for one Stage 11.6 distillation arm."""

    arm_id: str
    display_name: str
    lambda_feat: float
    lambda_prob: float
    feature_scales: tuple[str, ...] = ("F4", "F8", "F16", "F32")
    teacher_mode: str = "R0_single_view"
    distill_modes: tuple[str, ...] = CANONICAL_AOS_DISTILL_MODES
    contrastive: bool = False


def verify_fold_disjointness(
    train_scenes: Iterable[str],
    held_out_scene: str,
    *,
    empty_scenes: Iterable[str] = EMPTY_AOS_SCENES,
    protected_scenes: Iterable[str] = PROTECTED_AOS_TEST_SCENES,
) -> tuple[str, ...]:
    """Hard guard preventing held-out, empty-forest, or protected TEST leakage into training."""

    tr = tuple(sorted({str(s) for s in train_scenes}))
    ho = str(held_out_scene)
    emp = set(str(s) for s in empty_scenes)
    prot = set(str(s) for s in protected_scenes)

    if not tr:
        raise ValueError("Distillation training scene list must be non-empty")
    if ho in tr:
        raise ValueError(f"Scene leakage: held-out scene {ho!r} found inside train_scenes={tr}")
    bad_emp = sorted(set(tr) & emp)
    if bad_emp:
        raise ValueError(f"Empty-forest leakage: {bad_emp} must not enter distillation training")
    bad_prot = sorted(set(tr) & prot)
    if bad_prot:
        raise ValueError(f"Protected TEST scene leakage: {bad_prot} blocked")
    if ho in prot:
        raise ValueError(f"Protected TEST scene {ho!r} cannot be used as LOSO evaluation fold")
    return tr


def channel_standardize(feat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-sample, per-channel spatial standardization ``(B, C, H, W)`` for scale-invariant L2 KD."""

    mean = feat.mean(dim=(-2, -1), keepdim=True)
    std = feat.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(eps)
    return (feat - mean) / std


class MultiScaleFeatureDistillationLoss(nn.Module):
    """Non-contrastive cosine + channel-standardized L2 feature KD across pyramid scales.

    Teacher feature maps and teacher probabilities are **always** detached so gradients
    flow strictly into the student's trainable adapter/decoder modules.
    """

    def __init__(
        self,
        *,
        lambda_feat: float = 0.5,
        lambda_prob: float = 0.0,
        scale_weights: Sequence[float] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.lambda_feat = float(lambda_feat)
        self.lambda_prob = float(lambda_prob)
        self.scale_weights = tuple(float(w) for w in scale_weights) if scale_weights is not None else None
        self.eps = float(eps)

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        *,
        student_logits: torch.Tensor | None = None,
        teacher_probs: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if len(student_feats) != len(teacher_feats) or not student_feats:
            raise ValueError(
                f"Expected matching non-empty feature lists, got {len(student_feats)} vs {len(teacher_feats)}"
            )
        n_scales = len(student_feats)
        if self.scale_weights is None:
            weights = [1.0 / n_scales] * n_scales
        else:
            if len(self.scale_weights) != n_scales:
                raise ValueError("scale_weights length must match number of feature scales")
            ws = sum(self.scale_weights)
            weights = [w / max(ws, 1e-12) for w in self.scale_weights]

        ref_dev = student_feats[0].device
        ref_dtype = student_feats[0].dtype
        cos_total = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        l2_total = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        per_scale_cos: list[float] = []

        for w, sf, tf in zip(weights, student_feats, teacher_feats):
            tf_det = tf.detach()
            if sf.shape != tf_det.shape:
                raise ValueError(f"Feature shape mismatch: student={tuple(sf.shape)} teacher={tuple(tf_det.shape)}")
            # Cosine similarity along channel dimension at every spatial pixel (B, H, W)
            sf_n = F.normalize(sf.float(), p=2, dim=1, eps=self.eps)
            tf_n = F.normalize(tf_det.float(), p=2, dim=1, eps=self.eps)
            cos_sim = (sf_n * tf_n).sum(dim=1)  # (B, H, W)
            cos_loss = (1.0 - cos_sim).mean()
            l2_loss = F.mse_loss(
                channel_standardize(sf.float(), self.eps),
                channel_standardize(tf_det.float(), self.eps),
            )
            cos_total = cos_total + w * cos_loss.to(ref_dtype)
            l2_total = l2_total + w * l2_loss.to(ref_dtype)
            per_scale_cos.append(float(cos_sim.mean().detach().cpu().item()))

        prob_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        if self.lambda_prob > 0.0:
            if student_logits is None or teacher_probs is None:
                raise ValueError("student_logits and teacher_probs are required when lambda_prob > 0")
            prob_loss = F.binary_cross_entropy_with_logits(
                student_logits.float(),
                teacher_probs.detach().float().clamp(0.0, 1.0),
            ).to(ref_dtype)

        feat_loss = cos_total + l2_total
        total = self.lambda_feat * feat_loss + self.lambda_prob * prob_loss
        return {
            "loss": total,
            "feat_loss": feat_loss,
            "cos_loss": cos_total,
            "l2_loss": l2_total,
            "prob_loss": prob_loss,
            "per_scale_cos": per_scale_cos,
        }


@torch.no_grad()
def compute_feature_alignment_metrics(
    student_feats: Sequence[torch.Tensor],
    teacher_feats: Sequence[torch.Tensor],
    *,
    scale_names: Sequence[str] = ("F4", "F8", "F16", "F32"),
    eps: float = 1e-6,
) -> dict[str, dict[str, float]]:
    """Compute per-scale spatial cosine similarity & standardized L2 distance."""

    if len(student_feats) != len(teacher_feats) or len(student_feats) != len(scale_names):
        raise ValueError("student_feats, teacher_feats, and scale_names must have equal length")
    metrics: dict[str, dict[str, float]] = {}
    for name, sf, tf in zip(scale_names, student_feats, teacher_feats):
        sf_f = sf.detach().float()
        tf_f = tf.detach().float()
        cos_sim = (F.normalize(sf_f, p=2, dim=1, eps=eps) * F.normalize(tf_f, p=2, dim=1, eps=eps)).sum(dim=1)
        std_l2 = F.mse_loss(channel_standardize(sf_f, eps), channel_standardize(tf_f, eps)).sqrt()
        metrics[str(name)] = {
            "cos_sim_mean": round(float(cos_sim.mean().cpu().item()), 5),
            "cos_sim_std": round(float(cos_sim.std(unbiased=False).cpu().item()), 5),
            "std_l2_rmse": round(float(std_l2.cpu().item()), 5),
        }
    return metrics
