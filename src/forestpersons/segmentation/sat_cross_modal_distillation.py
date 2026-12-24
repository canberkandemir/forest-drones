"""Satellite-pretrained cross-modal Teacher->Student distillation (Stage 11.12D).

Implements training-only explicit cross-dimensional projection (ViT-S 384-d student
adapter/FAPM -> ViT-L 1024-d teacher semantic & FAPM spaces) and foreground-aware
feature + collision-guarded contrastive distillation across the four pyramid scales.

Key design invariants:
  - ``DinoUNetInspired`` inference architecture (2,924,281 trainable params for ViT-S)
    is **never** modified. ``CrossDimDistillationBridge`` is training-only and discarded
    at inference (zero added latency or parameters).
  - Teacher semantic grids, FAPM features, and soft probabilities are **always** detached.
  - Foreground attention weights use ONLY frozen-teacher probabilities (zero GT labels).
  - Setting ``alpha_fg = 0.0`` reduces identically to uniform spatial weighting.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from forestpersons.segmentation.contrastive_distillation import (
    SpatialContrastiveDistillationLoss,
    sample_salience_balanced_anchor_indices,
)
from forestpersons.segmentation.self_distillation import (
    CANONICAL_AOS_DISTILL_MODES,
    EMPTY_AOS_SCENES,
    POSITIVE_AOS_SCENES,
    PROTECTED_AOS_TEST_SCENES,
    channel_standardize,
    compute_feature_alignment_metrics,
    verify_fold_disjointness,
)

__all__ = [
    "CANONICAL_AOS_DISTILL_MODES",
    "EMPTY_AOS_SCENES",
    "POSITIVE_AOS_SCENES",
    "PROTECTED_AOS_TEST_SCENES",
    "CrossDimDistillationBridge",
    "ForegroundAwareCrossDimDistillationLoss",
    "compute_feature_alignment_metrics",
    "encode_with_adapter_features_from_semantic_grids",
    "verify_fold_disjointness",
]


def encode_with_adapter_features_from_semantic_grids(
    model: nn.Module,
    inputs: torch.Tensor,
    semantic_grids: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Read-only helper returning ``(fused_4scales_128ch, fapm_4scales)`` without editing ``dino_unet.py``.

    Matches ``model.encode_from_semantic_grids(inputs, semantic_grids)`` bit-identically.
    """

    if inputs.ndim != 4 or inputs.shape[1] != 3:
        raise ValueError(f"Expected RGB NCHW input, got {tuple(inputs.shape)}")
    if len(semantic_grids) != len(model.layer_indices):  # type: ignore[arg-type]
        raise ValueError("Semantic grid count mismatch")
    spatial = model.spatial_prior(inputs)  # type: ignore[operator]
    semantic = [
        projection(grid.float())
        for projection, grid in zip(model.semantic_projections, semantic_grids)  # type: ignore[arg-type]
    ]
    fused = [
        fusion(sp, sem)
        for fusion, sp, sem in zip(model.fusions, spatial, semantic)  # type: ignore[arg-type]
    ]
    fapm_out = model.fapm(fused)  # type: ignore[operator]
    return fused, fapm_out


class CrossDimDistillationBridge(nn.Module):
    """Training-only explicit projection bridge between student and teacher feature spaces.

    For ViT-S (384-d) student -> ViT-L (1024-d) teacher:
      - ``pyramid_projs``: 4 x ``Conv2d(c, c, 1, bias=True)`` for ``c in (32, 64, 128, 256)``
        (87,520 params, near-identity initialized).
      - ``semantic_projs``: 4 x ``Conv2d(128, 1024, 1, bias=False) + GroupNorm(32, 1024)``
        (532,480 params) mapping trainable student fused adapter features (128-ch, resized
        to teacher 16x20 patch grid) into frozen ViT-L 1024-d semantic token space.
      - Total training-only bridge params: **620,000** (0 inference overhead).
    """

    def __init__(
        self,
        *,
        pyramid_channels: Sequence[int] = (32, 64, 128, 256),
        adapter_dim: int = 128,
        teacher_embed_dim: int = 1024,
        use_semantic_bridge: bool = True,
    ) -> None:
        super().__init__()
        self.pyramid_channels = tuple(int(c) for c in pyramid_channels)
        self.adapter_dim = int(adapter_dim)
        self.teacher_embed_dim = int(teacher_embed_dim)
        self.use_semantic_bridge = bool(use_semantic_bridge)

        self.pyramid_projs = nn.ModuleList()
        for c in self.pyramid_channels:
            conv = nn.Conv2d(c, c, kernel_size=1, bias=True)
            nn.init.eye_(conv.weight.view(c, c))
            nn.init.zeros_(conv.bias)
            self.pyramid_projs.append(conv)

        if self.use_semantic_bridge:
            gn_groups = 32 if self.teacher_embed_dim % 32 == 0 else (8 if self.teacher_embed_dim % 8 == 0 else 1)
            self.semantic_projs = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(self.adapter_dim, self.teacher_embed_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(gn_groups, self.teacher_embed_dim),
                )
                for _ in self.pyramid_channels
            )
        else:
            self.semantic_projs = nn.ModuleList()

    def project_pyramid(self, student_fapm: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if len(student_fapm) != len(self.pyramid_projs):
            raise ValueError(f"Expected {len(self.pyramid_projs)} pyramid scales, got {len(student_fapm)}")
        return [proj(feat) for proj, feat in zip(self.pyramid_projs, student_fapm)]

    def project_semantic(
        self,
        student_fused: Sequence[torch.Tensor],
        target_hw: tuple[int, int],
    ) -> list[torch.Tensor]:
        if not self.use_semantic_bridge:
            return []
        if len(student_fused) != len(self.semantic_projs):
            raise ValueError(f"Expected {len(self.semantic_projs)} adapter scales, got {len(student_fused)}")
        outs: list[torch.Tensor] = []
        for proj, feat in zip(self.semantic_projs, student_fused):
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
            outs.append(proj(feat))
        return outs

    def param_breakdown(self) -> dict[str, int]:
        pyr = sum(p.numel() for p in self.pyramid_projs.parameters())
        sem = sum(p.numel() for p in self.semantic_projs.parameters())
        return {
            "pyramid_proj_params": int(pyr),
            "semantic_proj_params": int(sem),
            "total_bridge_params": int(pyr + sem),
            "inference_overhead_params": 0,
        }


def _foreground_weight_map(
    teacher_probs: torch.Tensor | None,
    spatial_hw: tuple[int, int],
    *,
    alpha_fg: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return normalized foreground weight map ``(B, H, W)`` with mean 1.0 per image."""

    if teacher_probs is None or alpha_fg <= 0.0:
        return torch.ones((1, spatial_hw[0], spatial_hw[1]), device=device, dtype=dtype)
    p = teacher_probs.detach().float().clamp(0.0, 1.0)
    if p.ndim == 3:
        p = p.unsqueeze(1)
    if p.shape[-2:] != spatial_hw:
        p = F.interpolate(p, size=spatial_hw, mode="bilinear", align_corners=False)
    w = 1.0 + float(alpha_fg) * p[:, 0]  # (B, H, W)
    w = w / w.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return w.to(device=device, dtype=dtype)


class ForegroundAwareCrossDimDistillationLoss(nn.Module):
    """Combined foreground-aware FAPM KD + semantic 128->1024 KD + collision-guarded InfoNCE."""

    def __init__(
        self,
        *,
        lambda_feat: float = 0.50,
        lambda_sem: float = 0.20,
        lambda_ctr: float = 0.0,
        lambda_sem_ctr: float = 0.0,
        alpha_fg: float = 4.0,
        temperature: float = 0.10,
        fn_cos_threshold: float = 0.85,
        neighbor_radius: int = 1,
        anchors_per_scale: Sequence[int] = (128, 128, 128, 80),
        sem_anchors_per_scale: Sequence[int] = (80, 80, 80, 80),
        salience_thr: float = 0.15,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.lambda_feat = float(lambda_feat)
        self.lambda_sem = float(lambda_sem)
        self.lambda_ctr = float(lambda_ctr)
        self.lambda_sem_ctr = float(lambda_sem_ctr)
        self.alpha_fg = float(alpha_fg)
        self.eps = float(eps)

        self._pyr_ctr = (
            SpatialContrastiveDistillationLoss(
                lambda_ctr=self.lambda_ctr,
                lambda_feat=0.0,
                temperature=temperature,
                fn_cos_threshold=fn_cos_threshold,
                neighbor_radius=neighbor_radius,
                anchors_per_scale=anchors_per_scale,
                salience_thr=salience_thr,
                eps=eps,
            )
            if self.lambda_ctr > 0.0
            else None
        )
        self._sem_ctr = (
            SpatialContrastiveDistillationLoss(
                lambda_ctr=self.lambda_sem_ctr,
                lambda_feat=0.0,
                temperature=temperature,
                fn_cos_threshold=fn_cos_threshold,
                neighbor_radius=neighbor_radius,
                anchors_per_scale=sem_anchors_per_scale,
                salience_thr=salience_thr,
                eps=eps,
            )
            if self.lambda_sem_ctr > 0.0
            else None
        )

    def forward(
        self,
        student_fapm_proj: Sequence[torch.Tensor],
        teacher_fapm: Sequence[torch.Tensor],
        *,
        student_sem_proj: Sequence[torch.Tensor] | None = None,
        teacher_sem: Sequence[torch.Tensor] | None = None,
        teacher_probs: torch.Tensor | None = None,
        rng: np.random.Generator | None = None,
        collect_scalars: bool = True,
    ) -> dict[str, Any]:
        if len(student_fapm_proj) != len(teacher_fapm) or not student_fapm_proj:
            raise ValueError("Mismatched FAPM pyramid lists")
        ref_dev = student_fapm_proj[0].device
        ref_dtype = student_fapm_proj[0].dtype
        n_scales = len(student_fapm_proj)

        feat_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        cos_loss_tot = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        l2_loss_tot = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        per_scale_cos: list[float] = []

        for sf, tf in zip(student_fapm_proj, teacher_fapm):
            tf_det = tf.detach().float()
            sf_f = sf.float()
            if sf_f.shape != tf_det.shape:
                raise ValueError(f"FAPM shape mismatch: student={tuple(sf_f.shape)} teacher={tuple(tf_det.shape)}")
            w_fg = _foreground_weight_map(teacher_probs, sf_f.shape[-2:], alpha_fg=self.alpha_fg, device=ref_dev, dtype=torch.float32)
            sf_n = F.normalize(sf_f, p=2, dim=1, eps=self.eps)
            tf_n = F.normalize(tf_det, p=2, dim=1, eps=self.eps)
            cos_map = (sf_n * tf_n).sum(dim=1)  # (B, H, W)
            c_l = ((1.0 - cos_map) * w_fg).mean()
            diff_sq = (channel_standardize(sf_f, self.eps) - channel_standardize(tf_det, self.eps)).pow(2).mean(dim=1)
            l_l = (diff_sq * w_fg).mean()
            cos_loss_tot = cos_loss_tot + (c_l / n_scales).to(ref_dtype)
            l2_loss_tot = l2_loss_tot + (l_l / n_scales).to(ref_dtype)
            if collect_scalars:
                per_scale_cos.append(float(cos_map.mean().detach().cpu().item()))

        feat_loss = cos_loss_tot + l2_loss_tot
        total = self.lambda_feat * feat_loss if self.lambda_feat > 0.0 else torch.zeros((), device=ref_dev, dtype=ref_dtype)

        # Semantic 128 -> 1024 bridge cosine loss
        sem_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        sem_cos_vals: list[float] = []
        sem_cos_mean_t = torch.zeros((), device=ref_dev, dtype=torch.float32)
        if self.lambda_sem > 0.0 and student_sem_proj and teacher_sem:
            n_sem = len(student_sem_proj)
            for ss, ts in zip(student_sem_proj, teacher_sem):
                ts_det = ts.detach().float()
                ss_f = ss.float()
                if ss_f.shape != ts_det.shape:
                    raise ValueError(f"Semantic shape mismatch: student={tuple(ss_f.shape)} teacher={tuple(ts_det.shape)}")
                w_fg = _foreground_weight_map(teacher_probs, ss_f.shape[-2:], alpha_fg=self.alpha_fg, device=ref_dev, dtype=torch.float32)
                ss_n = F.normalize(ss_f, p=2, dim=1, eps=self.eps)
                ts_n = F.normalize(ts_det, p=2, dim=1, eps=self.eps)
                cos_m = (ss_n * ts_n).sum(dim=1)
                sem_loss = sem_loss + (((1.0 - cos_m) * w_fg).mean() / n_sem).to(ref_dtype)
                cm_mean = cos_m.mean().detach()
                sem_cos_mean_t = sem_cos_mean_t + (cm_mean / n_sem)
                if collect_scalars:
                    sem_cos_vals.append(float(cm_mean.cpu().item()))
            total = total + self.lambda_sem * sem_loss

        # Collision-guarded spatial InfoNCE (FAPM pyramid)
        ctr_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        psim = nsim = vneg = 0.0
        if self._pyr_ctr is not None:
            ckd = self._pyr_ctr(student_fapm_proj, teacher_fapm, teacher_probs=teacher_probs, rng=rng)
            ctr_loss = ctr_loss + ckd["ctr_loss"]
            total = total + ckd["loss"]
            psim = float(ckd["pos_sim_mean"])
            nsim = float(ckd["neg_sim_mean"])
            vneg = float(ckd["valid_neg_frac"])

        # Optional semantic 16x20 InfoNCE
        sem_ctr_loss = torch.zeros((), device=ref_dev, dtype=ref_dtype)
        if self._sem_ctr is not None and student_sem_proj and teacher_sem:
            skd = self._sem_ctr(student_sem_proj, teacher_sem, teacher_probs=teacher_probs, rng=rng)
            sem_ctr_loss = skd["ctr_loss"]
            total = total + skd["loss"]

        return {
            "loss": total,
            "feat_loss": feat_loss,
            "cos_loss": cos_loss_tot,
            "l2_loss": l2_loss_tot,
            "sem_loss": sem_loss,
            "ctr_loss": ctr_loss,
            "sem_ctr_loss": sem_ctr_loss,
            "per_scale_cos": per_scale_cos,
            "sem_cos_mean": float(np.mean(sem_cos_vals)) if (collect_scalars and sem_cos_vals) else 0.0,
            "sem_cos_mean_t": sem_cos_mean_t,
            "pos_sim_mean": psim,
            "neg_sim_mean": nsim,
            "valid_neg_frac": vneg,
        }
