"""Stage 11.12H: SAT-Distilled ViT-S and ConvNeXt-Tiny Complementary Thermal Fusion.

Controlled, zero-retraining heterogeneous CNN-ViT fusion study uniting:
  - Model A (frozen primary winner control): DINOv3 ViT-S/16 Web + DinoUNetInspired (16C.7)
  - Model B (SAT-distilled localization specialist): Stage 11.12D Arm 3 (strict OOF O1-O6; rep O6)
  - Model C (hierarchical CNN complement): DINOv3 ConvNeXt-Tiny Web + DinoUNetConvNeXtInspired (11.5)

Hard invariants:
  - Token-boundary split guard blocks all protected TEST partitions.
  - Strict out-of-fold checkpoint assignment check ensures AOS scene ``s`` NEVER uses a
    student trained on scene ``s``.
  - Exact FP32 probability maps preserved and spatially verified before fusion.
  - Unmatched primary detections preserved across all primary fusion strategies;
    same-modality agreement (E9) is isolated strictly as a diagnostic control.
  - Heterogeneous ViT + ConvNeXt backbones share zero parameters: compute benchmarking
    explicitly reports full sequential dual-backbone cost (never zero overhead).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .detection import box_iou
from .evaluation import EvaluationGroundTruth, _match_predictions_at_iou
from .stage11_12b_convnext_vits_fusion import (
    assert_stage11_12b_split_allowed,
    blend_prob_maps_fp32,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_thermal_pair_frame,
    select_atomic_threshold_at_iou,
    sha256_file,
)
from .stage11_12c_vitl_sat_vits_ensemble import (
    compute_effective_latency,
    fuse_selective_activation_frame,
    should_activate_vitl_on_frame,
    verify_pair_alignment_record,
)
from .stage11_12f_vits_sat_distill_fusion import (
    POSITIVE_AOS_SCENES,
    select_nested_loso_params_aos,
    verify_oof_fold_assignment,
)

should_activate_convnext_on_frame = should_activate_vitl_on_frame

__all__ = [
    "POSITIVE_AOS_SCENES",
    "assert_stage11_12h_split_allowed",
    "blend_prob_maps_fp32",
    "compute_effective_latency",
    "compute_image_level_holm_contrasts",
    "compute_small_and_occluded_recall_audit",
    "evaluate_single_frame_suite",
    "extract_dets_from_prob_dict",
    "fuse_selective_activation_frame",
    "fuse_thermal_pair_frame",
    "measure_heterogeneous_dual_compute",
    "select_atomic_threshold_at_iou",
    "select_nested_loso_params_aos",
    "sha256_file",
    "should_activate_convnext_on_frame",
    "subset_aos_probs_by_keys",
    "verify_oof_fold_assignment",
    "verify_pair_alignment_record",
]


def assert_stage11_12h_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard token-boundary guard blocking protected TEST splits and AOS TEST flights."""

    assert_stage11_12b_split_allowed(split_name, scene=scene)


def subset_aos_probs_by_keys(
    probs: np.ndarray,
    keys: Sequence[str],
    target_keys: Sequence[str],
    *,
    strip_prefix: str = "src::",
) -> np.ndarray:
    """Subset a superset AOS FP32 probability cache to exact ordered ``target_keys``."""

    if probs.dtype != np.float32:
        probs = probs.astype(np.float32)
    idx_map: dict[str, int] = {}
    for i, raw_k in enumerate(keys):
        sk = str(raw_k)
        if strip_prefix and sk.startswith(strip_prefix):
            sk = sk[len(strip_prefix) :]
        idx_map[sk] = i
    missing = [str(k) for k in target_keys if str(k) not in idx_map]
    if missing:
        raise KeyError(f"Missing {len(missing)} AOS keys (first 5: {missing[:5]})")
    return np.stack([probs[idx_map[str(k)]] for k in target_keys], axis=0).astype(np.float32)


def compute_small_and_occluded_recall_audit(
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    op_preds: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    """Audit recall, TP, and missed counts across size bins and visibility strata.

    Area bins follow COCO-style thresholds in source pixel coordinates:
      - ``small``:  area < 32^2 = 1024 px^2
      - ``medium``: 1024 px^2 <= area < 96^2 = 9216 px^2
      - ``large``:  area >= 9216 px^2
    """

    from .evaluation import EvaluationPrediction

    size_bins: dict[str, list[int]] = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    vis_bins: dict[int, list[int]] = {}
    tot_tp = 0
    tot_gt = 0

    for iid in eval_ids:
        gts = list(eval_gt.get(iid, []))
        ev_p = [
            EvaluationPrediction(str(iid), [float(v) for v in d["box"]], float(d["confidence"]))
            for d in op_preds.get(iid, [])
        ]
        ev_p.sort(key=lambda p: p.confidence, reverse=True)
        hit_ids: set[int] = set()
        for _, mgt, _ in _match_predictions_at_iou(gts, ev_p, float(iou_thr)):
            if mgt is not None:
                hit_ids.add(int(mgt.annotation_id))
        for g in gts:
            tot_gt += 1
            w = max(0.0, float(g.box[2]) - float(g.box[0]))
            h = max(0.0, float(g.box[3]) - float(g.box[1]))
            area = w * h
            bn = "small" if area < 1024.0 else ("medium" if area < 9216.0 else "large")
            size_bins[bn][1] += 1
            hit = int(g.annotation_id) in hit_ids
            if hit:
                tot_tp += 1
                size_bins[bn][0] += 1
            if g.visibility_level is not None:
                vl = int(g.visibility_level)
                if vl not in vis_bins:
                    vis_bins[vl] = [0, 0]
                vis_bins[vl][1] += 1
                if hit:
                    vis_bins[vl][0] += 1

    out: dict[str, Any] = {
        "iou_thr": float(iou_thr),
        "total_gt": int(tot_gt),
        "total_tp": int(tot_tp),
        "total_missed": int(tot_gt - tot_tp),
    }
    for bn in ("small", "medium", "large"):
        tp_b, gt_b = size_bins[bn]
        out[f"n_gt_{bn}"] = int(gt_b)
        out[f"tp_{bn}"] = int(tp_b)
        out[f"missed_{bn}"] = int(gt_b - tp_b)
        out[f"R_{bn}"] = round(tp_b / gt_b, 5) if gt_b > 0 else None
    for vl in sorted(vis_bins):
        tp_v, gt_v = vis_bins[vl]
        out[f"n_gt_R{vl}"] = int(gt_v)
        out[f"tp_R{vl}"] = int(tp_v)
        out[f"missed_R{vl}"] = int(gt_v - tp_v)
        out[f"R{vl}"] = round(tp_v / gt_v, 5) if gt_v > 0 else None
    return out


def _sync_device(device: Any) -> None:
    import torch

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_heterogeneous_dual_compute(
    arm3_model: Any,
    convnext_model: Any,
    sample_tensor: Any,
    device: Any,
    *,
    n_warmup: int = 5,
    n_iters: int = 25,
) -> dict[str, Any]:
    """Benchmark heterogeneous ViT-S (Arm 3) + ConvNeXt-Tiny sequential FP32 latency.

    Because ViT-S/16 and ConvNeXt-Tiny use incompatible backbones, zero parameter
    or feature-backbone sharing is possible. Overhead is always reported explicitly.
    """

    import torch

    def _forward_full(mod: Any, x: Any) -> Any:
        out = mod(x)
        return out["logits"] if isinstance(out, dict) else out

    arm3_model.eval()
    convnext_model.eval()
    x = sample_tensor.to(device=device, dtype=torch.float32)

    def _bench(fn: Callable[[], Any]) -> float:
        with torch.inference_mode():
            for _ in range(n_warmup):
                _ = fn()
            _sync_device(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = fn()
            _sync_device(device)
        return (time.perf_counter() - t0) * 1000.0 / max(n_iters, 1)

    arm3_ms = _bench(lambda: _forward_full(arm3_model, x))
    cnx_ms = _bench(lambda: _forward_full(convnext_model, x))
    dual_ms = _bench(lambda: (_forward_full(arm3_model, x), _forward_full(convnext_model, x)))

    arm3_backbone_p = sum(p.numel() for p in arm3_model.backbone.parameters())
    arm3_dec_p = sum(p.numel() for p in arm3_model.parameters() if p.requires_grad)
    cnx_backbone_p = sum(p.numel() for p in convnext_model.backbone.parameters())
    cnx_dec_p = sum(p.numel() for p in convnext_model.parameters() if p.requires_grad)

    arm3_tot = arm3_backbone_p + arm3_dec_p
    cnx_tot = cnx_backbone_p + cnx_dec_p
    dual_tot = arm3_tot + cnx_tot

    return {
        "device": str(device),
        "input_shape": f"{x.shape[0]}x{x.shape[1]}x{x.shape[2]}x{x.shape[3]}",
        "backbone_sharing_possible": False,
        "arm3_backbone_params": int(arm3_backbone_p),
        "arm3_decoder_params": int(arm3_dec_p),
        "arm3_total_params": int(arm3_tot),
        "convnext_backbone_params": int(cnx_backbone_p),
        "convnext_decoder_params": int(cnx_dec_p),
        "convnext_total_params": int(cnx_tot),
        "dual_total_params": int(dual_tot),
        "single_arm3_ms": round(arm3_ms, 3),
        "single_convnext_ms": round(cnx_ms, 3),
        "dual_always_on_ms": round(dual_ms, 3),
        "dual_overhead_vs_arm3_pct": round(((dual_ms - arm3_ms) / max(arm3_ms, 1e-6)) * 100.0, 2),
        "dual_overhead_vs_convnext_pct": round(((dual_ms - cnx_ms) / max(cnx_ms, 1e-6)) * 100.0, 2),
    }
