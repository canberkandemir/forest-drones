"""Spatial/patch-level contrastive distillation loss (Stage 11.7: Thermal -> AOS).

Extends Stage 11.6 non-contrastive pyramid KD with a collision-guarded FP32 InfoNCE
objective across the four FAPM output scales ``(F_4, F_8, F_16, F_32)`` of
``DinoUNetInspired`` while leaving the inference architecture (2,924,281 trainable
parameters) completely unchanged.

Design highlights:
  - Positive pair: pixel-aligned ``(student_aos[b, y, x], sg[teacher_th[b, y, x]])``
    locations across sharp LWIR single-view (``R0_single_view``) vs. MR-18C AOS
    thermal integral reconstructions (0.0 px coordinate misalignment).
  - Salience-balanced CPU anchor sampling (zero GT labels used): up to 50% of
    spatial anchors come from teacher-salient pixels (``p_T >= salience_thr``),
    preventing background sky/forest dominance without dynamic-shape MPS ops.
  - Collision-guarded negative mask: excludes (a) self, (b) same-image spatial
    neighbors within Chebyshev radius ``neighbor_radius``, and (c) teacher-space
    false-negative collisions where ``cos(t_i, t_j) > fn_cos_threshold`` (with
    cross-image fallback if any row has zero valid negatives).
  - Teacher features and probabilities are **always** detached.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from forestpersons.segmentation.self_distillation import (
    CANONICAL_AOS_DISTILL_MODES,
    EMPTY_AOS_SCENES,
    POSITIVE_AOS_SCENES,
    PROTECTED_AOS_TEST_SCENES,
    MultiScaleFeatureDistillationLoss,
    compute_feature_alignment_metrics,
    verify_fold_disjointness,
)

__all__ = [
    "CANONICAL_AOS_DISTILL_MODES",
    "EMPTY_AOS_SCENES",
    "POSITIVE_AOS_SCENES",
    "PROTECTED_AOS_TEST_SCENES",
    "ContrastiveDistillationSpec",
    "SpatialContrastiveDistillationLoss",
    "compute_feature_alignment_metrics",
    "sample_salience_balanced_anchor_indices",
    "verify_fold_disjointness",
]


@dataclass(frozen=True)
class ContrastiveDistillationSpec:
    """Immutable specification for one Stage 11.7 distillation arm."""

    arm_id: str
    display_name: str
    lambda_feat: float
    lambda_ctr: float
    temperature: float = 0.10
    fn_cos_threshold: float = 0.85
    neighbor_radius: int = 1
    anchors_per_scale: tuple[int, ...] = (128, 128, 128, 80)
    salience_thr: float = 0.15
    feature_scales: tuple[str, ...] = ("F4", "F8", "F16", "F32")
    teacher_mode: str = "R0_single_view"
    distill_modes: tuple[str, ...] = CANONICAL_AOS_DISTILL_MODES


def sample_salience_balanced_anchor_indices(
    teacher_prob_hw: np.ndarray,
    n_anchors: int,
    *,
    salience_thr: float = 0.15,
    salient_frac: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministically sample flat spatial anchor indices ``(B, M)`` on CPU.

    Uses only unlabeled frozen-teacher probabilities (zero GT labels). For each
    image, draws up to ``int(round(M * salient_frac))`` anchors from teacher-salient
    pixels (``p_T >= salience_thr``) and fills the remainder uniformly from
    background pixels (``p_T < salience_thr``). When fewer than ``M`` pixels exist
    total, returns ``np.arange(H * W)`` tiled identically across batch items.
    """

    probs = np.asarray(teacher_prob_hw, dtype=np.float32)
    if probs.ndim == 4 and probs.shape[1] == 1:
        probs = probs[:, 0]
    if probs.ndim != 3:
        raise ValueError(f"Expected (B, H, W) or (B, 1, H, W) teacher probs, got {probs.shape}")

    bsz, h, w = probs.shape
    total_px = h * w
    m = min(int(n_anchors), total_px)
    if m <= 0:
        raise ValueError(f"n_anchors must be positive, got {n_anchors}")
    if m == total_px:
        return np.broadcast_to(np.arange(total_px, dtype=np.int64)[None, :], (bsz, total_px)).copy()

    gen = rng if rng is not None else np.random.default_rng(0)
    target_sal = max(0, min(m, int(round(m * float(salient_frac)))))
    out = np.empty((bsz, m), dtype=np.int64)

    for b in range(bsz):
        flat = probs[b].reshape(-1)
        sal_idx = np.flatnonzero(flat >= float(salience_thr))
        bg_idx = np.flatnonzero(flat < float(salience_thr))

        n_sal = min(target_sal, len(sal_idx))
        n_bg = min(m - n_sal, len(bg_idx))
        # Top up from whichever pool still has spare indices if one pool is small
        if n_sal + n_bg < m:
            rem = m - (n_sal + n_bg)
            if len(sal_idx) > n_sal:
                n_sal += min(rem, len(sal_idx) - n_sal)
            elif len(bg_idx) > n_bg:
                n_bg += min(rem, len(bg_idx) - n_bg)

        chosen_parts: list[np.ndarray] = []
        if n_sal > 0:
            chosen_parts.append(gen.choice(sal_idx, size=n_sal, replace=False))
        if n_bg > 0:
            chosen_parts.append(gen.choice(bg_idx, size=n_bg, replace=False))
        chosen = np.concatenate(chosen_parts, axis=0)
        gen.shuffle(chosen)
        out[b] = chosen.astype(np.int64, copy=False)
    return out


class SpatialContrastiveDistillationLoss(nn.Module):
    """Collision-guarded multi-scale spatial InfoNCE KD (+ optional FAPM feature KD).

    For each feature scale ``(F4, F8, F16, F32)``, extracts L2-normalized student
    anchors ``S in R^{N x C}`` and detached teacher anchors ``T in R^{N x C}`` at
    matched pixel-aligned spatial indices (``N = B * M_k``). Computes asymmetric
    InfoNCE (student queries -> detached teacher keys) with negatives restricted by
    a collision-guarded mask that excludes:
      1. Self ``j == i`` (placed as the positive logit at index ``i``).
      2. Same-image spatial neighbors within Chebyshev radius ``neighbor_radius``.
      3. Teacher-space false-negative collisions ``cos(t_i, t_j) > fn_cos_threshold``.
    If any query row ends up with zero valid negatives, all cross-image keys
    (``batch_j != batch_i``) are unmasked for that row as a numerical safety guard.
    """

    def __init__(
        self,
        *,
        lambda_ctr: float = 0.10,
        lambda_feat: float = 0.0,
        temperature: float = 0.10,
        fn_cos_threshold: float = 0.85,
        neighbor_radius: int = 1,
        anchors_per_scale: Sequence[int] = (128, 128, 128, 80),
        salience_thr: float = 0.15,
        scale_weights: Sequence[float] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.lambda_ctr = float(lambda_ctr)
        self.lambda_feat = float(lambda_feat)
        self.temperature = max(float(temperature), 1e-3)
        self.fn_cos_threshold = float(fn_cos_threshold)
        self.neighbor_radius = max(0, int(neighbor_radius))
        self.anchors_per_scale = tuple(int(m) for m in anchors_per_scale)
        self.salience_thr = float(salience_thr)
        self.scale_weights = tuple(float(w) for w in scale_weights) if scale_weights is not None else None
        self.eps = float(eps)
        self._feat_kd = (
            MultiScaleFeatureDistillationLoss(lambda_feat=self.lambda_feat, lambda_prob=0.0, scale_weights=scale_weights, eps=eps)
            if self.lambda_feat > 0.0
            else None
        )

    def _gather_flat(
        self,
        feat: torch.Tensor,
        flat_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Gather ``(B, C, H, W)`` at ``flat_idx (B, M)`` -> L2-normalized ``(B*M, C)``."""

        bsz, ch, h, w = feat.shape
        m = flat_idx.shape[1]
        flat = feat.reshape(bsz, ch, h * w)
        gather_idx = flat_idx.unsqueeze(1).expand(bsz, ch, m)
        gathered = torch.gather(flat, dim=2, index=gather_idx)  # (B, C, M)
        gathered = gathered.permute(0, 2, 1).reshape(bsz * m, ch)
        return F.normalize(gathered.float(), p=2, dim=1, eps=self.eps)

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        *,
        teacher_probs: torch.Tensor | None = None,
        anchor_indices_by_scale: Sequence[torch.Tensor | np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if len(student_feats) != len(teacher_feats) or not student_feats:
            raise ValueError(
                f"Expected matching non-empty feature lists, got {len(student_feats)} vs {len(teacher_feats)}"
            )
        n_scales = len(student_feats)
        if len(self.anchors_per_scale) != n_scales:
            raise ValueError(
                f"anchors_per_scale length ({len(self.anchors_per_scale)}) must match feature scales ({n_scales})"
            )
        if self.scale_weights is None:
            weights = [1.0 / n_scales] * n_scales
        else:
            if len(self.scale_weights) != n_scales:
                raise ValueError("scale_weights length must match number of feature scales")
            ws = sum(self.scale_weights)
            weights = [w / max(ws, 1e-12) for w in self.scale_weights]

        ref_dev = student_feats[0].device
        ref_dtype = student_feats[0].dtype

        # Optional non-contrastive FAPM feature KD term (Arm 2b)
        if self._feat_kd is not None:
            fkd = self._feat_kd(student_feats, teacher_feats)
            feat_total = fkd["loss"]
            feat_loss = fkd["feat_loss"]
            cos_loss = fkd["cos_loss"]
            l2_loss = fkd["l2_loss"]
        else:
            feat_total = torch.zeros((), device=ref_dev, dtype=ref_dtype)
            feat_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
            cos_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
            l2_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)

        ctr_total = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        per_scale_ctr: list[float] = []
        pos_sims: list[float] = []
        neg_sims: list[float] = []
        valid_neg_fracs: list[float] = []

        t_probs_np: np.ndarray | None = None
        if anchor_indices_by_scale is None and teacher_probs is not None:
            t_probs_np = teacher_probs.detach().float().cpu().numpy()

        for s_idx, (w, sf, tf, n_anc) in enumerate(zip(weights, student_feats, teacher_feats, self.anchors_per_scale)):
            tf_det = tf.detach()
            if sf.shape != tf_det.shape:
                raise ValueError(f"Feature shape mismatch: student={tuple(sf.shape)} teacher={tuple(tf_det.shape)}")
            bsz, _, h, w_sp = sf.shape
            m = min(int(n_anc), h * w_sp)

            if anchor_indices_by_scale is not None:
                idx_raw = anchor_indices_by_scale[s_idx]
                if isinstance(idx_raw, torch.Tensor):
                    idx_t = idx_raw.to(device=ref_dev, dtype=torch.long)
                else:
                    idx_t = torch.from_numpy(np.asarray(idx_raw, dtype=np.int64)).to(device=ref_dev)
            elif t_probs_np is not None:
                resized = torch.nn.functional.interpolate(
                    torch.from_numpy(t_probs_np if t_probs_np.ndim == 4 else t_probs_np[:, None]),
                    size=(h, w_sp),
                    mode="area",
                ).squeeze(1).numpy()
                idx_np = sample_salience_balanced_anchor_indices(
                    resized, m, salience_thr=self.salience_thr, salient_frac=0.5, rng=rng,
                )
                idx_t = torch.from_numpy(idx_np).to(device=ref_dev, dtype=torch.long)
            else:
                gen = rng if rng is not None else np.random.default_rng(s_idx)
                idx_np = np.stack([gen.choice(h * w_sp, size=m, replace=False) for _ in range(bsz)], axis=0)
                idx_t = torch.from_numpy(idx_np.astype(np.int64)).to(device=ref_dev, dtype=torch.long)

            s_norm = self._gather_flat(sf, idx_t)  # (N, C)
            t_norm = self._gather_flat(tf_det, idx_t)  # (N, C), detached
            n_tot = s_norm.shape[0]

            # Raw similarity matrices in FP32
            logits = torch.matmul(s_norm, t_norm.t()) / self.temperature  # (N, N)
            with torch.no_grad():
                t_sim = torch.matmul(t_norm, t_norm.t())  # (N, N)
                eye = torch.eye(n_tot, device=ref_dev, dtype=torch.bool)
                b_ids = torch.arange(bsz, device=ref_dev).repeat_interleave(m)
                same_img = b_ids.unsqueeze(1) == b_ids.unsqueeze(0)
                cross_img = ~same_img

                idx_flat = idx_t.reshape(-1)
                ys = torch.div(idx_flat, w_sp, rounding_mode="floor")
                xs = idx_flat % w_sp
                cheb = torch.maximum((ys.unsqueeze(1) - ys.unsqueeze(0)).abs(), (xs.unsqueeze(1) - xs.unsqueeze(0)).abs())
                neighbor_mask = same_img & (cheb <= self.neighbor_radius)
                fn_mask = t_sim > self.fn_cos_threshold

                valid_neg = (~eye) & (~neighbor_mask) & (~fn_mask)
                # Safety fallback: unmask cross-image negatives if any row has 0 valid negatives
                empty_rows = valid_neg.sum(dim=1) == 0
                if bool(empty_rows.any().item()):
                    fallback = cross_img if bool(cross_img.any().item()) else (~eye)
                    valid_neg = torch.where(empty_rows.unsqueeze(1), fallback, valid_neg)

                denom_mask = eye | valid_neg
                valid_neg_fracs.append(float(valid_neg.float().sum().item() / max(1, n_tot * max(1, n_tot - 1))))

            # Numerically stable FP32 InfoNCE using logsumexp
            pos_logits = logits.diagonal()  # (N,)
            masked_logits = logits.masked_fill(~denom_mask, -1.0e9)
            log_denom = torch.logsumexp(masked_logits, dim=1)
            scale_ctr = (log_denom - pos_logits).mean()

            ctr_total = ctr_total + w * scale_ctr.to(ref_dtype)
            per_scale_ctr.append(float(scale_ctr.detach().cpu().item()))
            with torch.no_grad():
                pos_sims.append(float((s_norm * t_norm).sum(dim=1).mean().cpu().item()))
                neg_raw = torch.matmul(s_norm, t_norm.t())
                if bool(valid_neg.any().item()):
                    neg_sims.append(float(neg_raw[valid_neg].mean().cpu().item()))
                else:
                    neg_sims.append(0.0)

        total = feat_total + self.lambda_ctr * ctr_total
        return {
            "loss": total,
            "ctr_loss": ctr_total,
            "feat_loss": feat_loss,
            "cos_loss": cos_loss,
            "l2_loss": l2_loss,
            "pos_sim_mean": float(np.mean(pos_sims)),
            "neg_sim_mean": float(np.mean(neg_sims)),
            "valid_neg_frac": float(np.mean(valid_neg_fracs)),
            "per_scale_ctr": per_scale_ctr,
        }
