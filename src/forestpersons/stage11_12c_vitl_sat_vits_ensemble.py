"""Stage 11.12C: Satellite-Pretrained ViT-L and ViT-S Complementary Thermal Ensemble.

Controlled, zero-retraining ensemble study combining:
  - Model A (frozen winner): DINOv3 ViT-S/16 Web + DinoUNetInspired (16C.7, ImageNet norm)
  - Model B (satellite ViT-L): DINOv3 ViT-L/16 SAT-493M + DinoUNetInspired (11.2, SAT norm)
  - Model C (matched control): DINOv3 ViT-L/16 Web + DinoUNetInspired (11.3, ImageNet norm)

Hard invariants:
  - Token-boundary split guard blocks all protected TEST partitions.
  - Exact FP32 probability maps preserved and spatially verified before fusion.
  - Unmatched ViT-S detections are preserved in primary ensemble candidates.
  - Official model-specific normalization is preserved upstream (never overwritten).
  - Frozen winner is never modified or promoted automatically.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .detection import box_iou
from .mr26_adaptive_postproc import extract_components_with_stats
from .stage11_12b_convnext_vits_fusion import (
    assert_stage11_12b_split_allowed,
    blend_prob_maps_fp32,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_thermal_pair_frame,
    select_atomic_threshold_at_iou,
    sha256_file,
    verify_prob_map_spatial_alignment,
)

__all__ = [
    "assert_stage11_12c_split_allowed",
    "blend_prob_maps_fp32",
    "compute_effective_latency",
    "compute_image_level_holm_contrasts",
    "evaluate_single_frame_suite",
    "extract_dets_from_prob_dict",
    "fuse_selective_activation_frame",
    "fuse_thermal_pair_frame",
    "select_atomic_threshold_at_iou",
    "sha256_file",
    "should_activate_vitl_on_frame",
    "verify_pair_alignment_record",
    "verify_prob_map_spatial_alignment",
]


def assert_stage11_12c_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard token-boundary guard blocking protected TEST splits and AOS TEST flights."""

    assert_stage11_12b_split_allowed(split_name, scene=scene)


def verify_pair_alignment_record(
    pair_label: str,
    split_label: str,
    probs_a: np.ndarray,
    keys_a: Sequence[Any],
    probs_b: np.ndarray,
    keys_b: Sequence[Any],
    *,
    sizes_a: Sequence[tuple[int, int]] | None = None,
    sizes_b: Sequence[tuple[int, int]] | None = None,
    fg_thr: float = 0.30,
) -> dict[str, Any]:
    """Wrap spatial alignment verification with generic pair/split labels."""

    rec = verify_prob_map_spatial_alignment(
        probs_a,
        keys_a,
        probs_b,
        keys_b,
        sizes_a=sizes_a,
        sizes_b=sizes_b,
        fg_thr=fg_thr,
    )
    a_px = rec.pop("vits_only_fg_px")
    b_px = rec.pop("cnx_only_fg_px")
    return {
        "split": split_label,
        "pair": pair_label,
        **rec,
        "model_a_only_fg_px": a_px,
        "model_b_only_fg_px": b_px,
    }


def should_activate_vitl_on_frame(
    prob_vits: np.ndarray,
    dets_vits: Sequence[Mapping[str, Any]],
    *,
    high_conf_thr: float = 0.995,
    conf_floor: float = 0.50,
    empty_prob_trigger: float = 0.20,
    rescue_empty: bool = True,
) -> tuple[bool, str]:
    """Candidate-level uncertainty gate deciding whether to invoke ViT-L on a frame.

    Guarantees zero ViT-L compute on clean frames where all ViT-S candidates are
    high-confidence (``>= high_conf_thr``) and non-empty. Triggers ViT-L only on:
      1. ``empty_with_signal``: zero ViT-S candidates >= ``conf_floor``, while raw
         FP32 ViT-S peak probability >= ``empty_prob_trigger``.
      2. ``empty_no_signal``: zero ViT-S candidates when ``rescue_empty=True``.
      3. ``borderline_det``: at least one ViT-S candidate sits in
         ``[conf_floor, high_conf_thr)``.
    """

    cand_scores = [
        float(d["confidence"])
        for d in dets_vits
        if float(d["confidence"]) >= float(conf_floor)
    ]
    if not cand_scores:
        if not rescue_empty:
            return False, "clean_empty_skip"
        pmax = float(np.max(prob_vits)) if prob_vits.size else 0.0
        if pmax >= float(empty_prob_trigger):
            return True, "empty_with_signal"
        return True, "empty_no_signal"

    if any(s < float(high_conf_thr) for s in cand_scores):
        return True, "borderline_det"

    return False, "vits_high_conf_skip"


def fuse_selective_activation_frame(
    prob_vits: np.ndarray,
    prob_vitl: np.ndarray,
    dets_vits: Sequence[Mapping[str, Any]],
    dets_vitl: Sequence[Mapping[str, Any]],
    *,
    mode: str = "prob_blend",
    w_vits: float = 0.60,
    mask_thr: float = 0.30,
    min_area: int = 64,
    score_agg: str = "p90",
    orig_size: tuple[int, int] | None = None,
    conf_floor: float = 0.50,
    protect_thr: float = 0.995,
    rescue_floor: float = 0.99,
    empty_prob_trigger: float = 0.20,
    loc_w_vits: float = 0.55,
    rescue_empty: bool = True,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Selective ViT-L activation (Exp 10).

    When the ViT-S uncertainty gate returns ``False``, returns exact ViT-S detections
    untouched (zero ViT-L compute). When ``True``, executes either FP32 probability
    blending + component extraction or ViT-S-primary selective rescue while keeping
    unmatched high-confidence ViT-S boxes intact.
    """

    vs = [{"box": [float(v) for v in d["box"]], "confidence": float(d["confidence"])} for d in dets_vits]
    activated, reason = should_activate_vitl_on_frame(
        prob_vits,
        vs,
        high_conf_thr=protect_thr,
        conf_floor=conf_floor,
        empty_prob_trigger=empty_prob_trigger,
        rescue_empty=rescue_empty,
    )
    if not activated:
        return vs, False, reason

    if mode == "prob_blend":
        if orig_size is None:
            raise ValueError("orig_size is required for mode='prob_blend'")
        blended = blend_prob_maps_fp32(prob_vits, prob_vitl, mode="weighted", w_vits=w_vits)
        cands = extract_components_with_stats(
            blended, image_id="sel", source_size=orig_size, mask_threshold=float(mask_thr)
        )
        out: list[dict[str, Any]] = []
        for c in cands:
            if c.mask_area_input_px < int(min_area):
                continue
            sc = float(c.score_p90 if score_agg == "p90" else (c.score_mean if score_agg == "mean" else c.score_max))
            out.append({"box": [float(v) for v in c.box], "confidence": sc})
        # Preserve any high-confidence ViT-S detection that dropped below blend overlap
        for vd in vs:
            if vd["confidence"] >= float(protect_thr):
                if all(float(box_iou(vd["box"], o["box"])) <= 0.25 for o in out):
                    out.append(dict(vd))
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out, True, reason

    if mode == "vits_primary_rescue":
        out = fuse_thermal_pair_frame(
            vs,
            dets_vitl,
            method="selective_low_conf",
            protect_thr=protect_thr,
            rescue_floor=rescue_floor,
            loc_w_vits=loc_w_vits,
        )
        return out, True, reason

    raise ValueError(f"Unknown selective activation mode: {mode}")


def compute_effective_latency(
    ms_vits: float,
    ms_vitl: float,
    activation_rate: float,
) -> dict[str, float]:
    """Compute effective sequential latency & speedup for selective ViT-L activation."""

    mv = float(ms_vits)
    ml = float(ms_vitl)
    ar = float(np.clip(activation_rate, 0.0, 1.0))
    always_on = mv + ml
    effective = mv + ar * ml
    speedup = always_on / max(effective, 1e-9)
    overhead_pct = ((effective - mv) / max(mv, 1e-9)) * 100.0
    return {
        "ms_vits": round(mv, 3),
        "ms_vitl": round(ml, 3),
        "activation_rate": round(ar, 5),
        "always_on_ms": round(always_on, 3),
        "effective_ms": round(effective, 3),
        "speedup_vs_always_on": round(speedup, 3),
        "overhead_vs_vits_pct": round(overhead_pct, 2),
    }
