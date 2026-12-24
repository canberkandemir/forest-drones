"""Stage 11.12F: Original ViT-S and SAT-Distilled ViT-S Recall-Localization Fusion.

Controlled, zero-retraining fusion study uniting:
  - Model A (frozen primary winner): DINOv3 ViT-S/16 Web + DinoUNetInspired (16C.7, min_area=64)
  - Model B (localization specialist): Stage 11.12D Arm 3 (SAT-493M -> ViT-S FG-aware feat+sem KD)

Hard invariants:
  - Strict out-of-fold provenance check ensures AOS scene ``s`` is NEVER evaluated
    using a student whose distillation training included scene ``s``.
  - Token-boundary split guard blocks all protected TEST partitions.
  - E12 recall-preserving localization refinement strictly preserves candidate count
    and exact original confidence scores; geometry shifts are bounded by area-ratio
    and center-shift guards (and downstream Recall25 preservation is always measured,
    never assumed).
  - Dual-model latency benchmarks explicitly measure both independent 2-model and
    shared-backbone dual-decoder overhead (never claiming zero overhead).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .detection import box_iou
from .mr07_multimodal_fusion import match_cross_modal_detections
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
from .stage11_12c_vitl_sat_vits_ensemble import verify_pair_alignment_record

POSITIVE_AOS_SCENES: tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5", "O6")

__all__ = [
    "POSITIVE_AOS_SCENES",
    "assert_stage11_12f_split_allowed",
    "blend_prob_maps_fp32",
    "compute_image_level_holm_contrasts",
    "evaluate_single_frame_suite",
    "extract_dets_from_prob_dict",
    "fuse_recall_preserving_loc_refine",
    "fuse_thermal_pair_frame",
    "measure_dual_model_compute_overhead",
    "select_atomic_threshold_at_iou",
    "select_nested_loso_params_aos",
    "sha256_file",
    "verify_oof_fold_assignment",
    "verify_pair_alignment_record",
]


def assert_stage11_12f_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard token-boundary guard blocking protected TEST splits and AOS TEST flights."""

    assert_stage11_12b_split_allowed(split_name, scene=scene)


def verify_oof_fold_assignment(scene_to_ckpt_fold: Mapping[str, str]) -> None:
    """Assert strict out-of-fold checkpoint assignment for all 6 positive AOS scenes."""

    missing = [s for s in POSITIVE_AOS_SCENES if s not in scene_to_ckpt_fold]
    if missing:
        raise ValueError(f"Missing OOF checkpoint assignment for AOS scenes: {missing}")
    for sc in POSITIVE_AOS_SCENES:
        fold = str(scene_to_ckpt_fold[sc])
        if fold != sc:
            raise PermissionError(
                f"OOF leakage violation: AOS scene '{sc}' assigned distilled fold '{fold}' != '{sc}'"
            )


def _box_center(box: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _box_diag(box: Sequence[float]) -> float:
    w = max(0.0, float(box[2]) - float(box[0]))
    h = max(0.0, float(box[3]) - float(box[1]))
    return math.hypot(w, h)


def _clip_box(box: list[float], img_size_wh: tuple[int, int] | None) -> list[float]:
    if img_size_wh is None:
        return box
    w, h = float(img_size_wh[0]), float(img_size_wh[1])
    x1 = float(np.clip(box[0], 0.0, w))
    y1 = float(np.clip(box[1], 0.0, h))
    x2 = float(np.clip(box[2], x1 + 1e-3, w)) if x1 < w else float(w)
    y2 = float(np.clip(box[3], y1 + 1e-3, h)) if y1 < h else float(h)
    return [x1, y1, x2, y2]


def fuse_recall_preserving_loc_refine(
    orig_dets: Sequence[Mapping[str, Any]],
    dist_dets: Sequence[Mapping[str, Any]],
    *,
    w_orig: float = 0.25,
    iou_match: float = 0.25,
    center_tol_px: float | None = 18.0,
    min_dist_conf: float = 0.50,
    min_area_ratio: float = 0.20,
    max_area_ratio: float = 2.50,
    max_shift_frac: float = 0.65,
    img_size_wh: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """E12: Recall-preserving localization refinement (principal Stage 11.12F hypothesis).

    Hard mathematical invariants:
      - Preserves EXACT original candidate count (``len(out) == len(orig_dets)``).
      - Preserves EXACT original confidence scores (never drops, adds, or rescores).
      - Refines box coordinates ONLY for matched original candidates whose paired
        distilled box satisfies confidence, area-ratio, and relative center-shift
        safety guards: ``b_ref = w_orig * b_orig + (1 - w_orig) * b_dist``.

    Note: Preserving candidate identities/scores does NOT mathematically guarantee
    identical post-refinement Recall25 (a shift can cross the IoU=0.25 boundary);
    scripts must measure actual TP25 gained/lost explicitly.
    """

    vs = [
        {"box": [float(v) for v in d["box"]], "confidence": float(d["confidence"])}
        for d in orig_dets
    ]
    vs.sort(key=lambda d: d["confidence"], reverse=True)
    ds = [
        {"box": [float(v) for v in d["box"]], "confidence": float(d["confidence"])}
        for d in dist_dets
        if float(d["confidence"]) >= float(min_dist_conf)
    ]

    stats = {
        "n_orig": len(vs),
        "n_dist_eligible": len(ds),
        "n_refined": 0,
        "n_unmatched": 0,
        "n_rejected_guard": 0,
    }
    if not vs:
        return [], stats
    if not ds:
        stats["n_unmatched"] = len(vs)
        return [dict(d, source="orig_unmatched") for d in vs], stats

    matched, un_v, _ = match_cross_modal_detections(
        vs, ds, iou_thr=float(iou_match), max_center_dist_px=center_tol_px
    )
    match_by_v = {int(i): int(j) for i, j, _, _ in matched}
    w = float(np.clip(w_orig, 0.0, 1.0))

    out: list[dict[str, Any]] = []
    for idx, orig in enumerate(vs):
        bo = orig["box"]
        sc = orig["confidence"]
        if idx not in match_by_v:
            stats["n_unmatched"] += 1
            out.append({"box": list(bo), "confidence": sc, "source": "orig_unmatched"})
            continue

        bd = ds[match_by_v[idx]]["box"]
        ao = _box_area(bo)
        ad = _box_area(bd)
        area_ratio = ad / max(ao, 1e-6)
        cx_o, cy_o = _box_center(bo)
        cx_d, cy_d = _box_center(bd)
        diag_o = max(_box_diag(bo), 1.0)
        shift_frac = math.hypot(cx_d - cx_o, cy_d - cy_o) / diag_o

        if (
            area_ratio < float(min_area_ratio)
            or area_ratio > float(max_area_ratio)
            or shift_frac > float(max_shift_frac)
        ):
            stats["n_rejected_guard"] += 1
            out.append({"box": list(bo), "confidence": sc, "source": "orig_guard_kept"})
            continue

        b_ref = [w * bo[k] + (1.0 - w) * bd[k] for k in range(4)]
        b_ref = _clip_box(b_ref, img_size_wh)
        stats["n_refined"] += 1
        out.append({"box": b_ref, "confidence": sc, "source": "e12_refined"})

    # Keep exact order & scores of sorted original detections
    assert len(out) == len(vs)
    for orig, o in zip(vs, out):
        assert o["confidence"] == orig["confidence"]
    return out, stats


def select_nested_loso_params_aos(
    held_out_scene: str,
    candidates: Sequence[Mapping[str, Any]],
    score_fn: Callable[[Mapping[str, Any], list[str]], Mapping[str, float]],
    *,
    objective: str = "e12_loc_preserve_r25",
    orig_dev_r25_fn: Callable[[list[str]], float] | None = None,
    fp_budget: float = 0.425,
    r25_tol: float = 0.005,
) -> dict[str, Any]:
    """Select fusion hyperparameters using strictly the 5 development AOS scenes.

    ``held_out_scene`` is explicitly excluded from ``dev_scenes`` so zero test-fold
    peeking can occur during nested LOSO calibration.
    """

    if held_out_scene not in POSITIVE_AOS_SCENES:
        raise ValueError(f"Unknown positive AOS scene: {held_out_scene}")
    if not candidates:
        raise ValueError("Empty candidate parameter grid")
    dev_scenes = [s for s in POSITIVE_AOS_SCENES if s != held_out_scene]
    assert held_out_scene not in dev_scenes and len(dev_scenes) == 5

    orig_dev_r25 = float(orig_dev_r25_fn(dev_scenes)) if orig_dev_r25_fn is not None else 0.0

    best_feasible: tuple[tuple[float, ...], int, dict[str, Any], dict[str, float]] | None = None
    best_fallback: tuple[tuple[float, ...], int, dict[str, Any], dict[str, float]] | None = None

    for idx, prm in enumerate(candidates):
        met = {k: float(v) for k, v in score_fn(prm, dev_scenes).items()}
        r25 = met["R25_micro"]
        r50 = met.get("R50", 0.0)
        ap50 = met.get("AP50", 0.0)
        fp25 = met["FP25"]

        if objective == "e12_loc_preserve_r25":
            feasible = (fp25 <= float(fp_budget) + 1e-9) and (r25 >= orig_dev_r25 - float(r25_tol) - 1e-9)
            key_f = (round(ap50 + r50, 6), round(r25, 6), -round(fp25, 6), -idx)
            key_fb = (1.0 if fp25 <= float(fp_budget) + 1e-9 else 0.0, round(r25, 6), round(ap50 + r50, 6), -round(fp25, 6), -idx)
        elif objective == "prob_blend_r25_ap50":
            feasible = fp25 <= float(fp_budget) + 1e-9
            key_f = (round(r25, 6), round(ap50, 6), -round(fp25, 6), -idx)
            key_fb = (round(r25, 6), round(ap50, 6), -round(fp25, 6), -idx)
        else:
            raise ValueError(f"Unknown nested LOSO objective: {objective}")

        cand_tup_fb = (key_fb, idx, dict(prm), met)
        if best_fallback is None or cand_tup_fb[0] > best_fallback[0]:
            best_fallback = cand_tup_fb
        if feasible:
            cand_tup_f = (key_f, idx, dict(prm), met)
            if best_feasible is None or cand_tup_f[0] > best_feasible[0]:
                best_feasible = cand_tup_f

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "held_out_scene": held_out_scene,
        "dev_scenes": ",".join(dev_scenes),
        "feasible": best_feasible is not None,
        "orig_dev_r25_micro": round(orig_dev_r25, 5),
        "params": chosen[2],
        "dev_metrics": {k: round(v, 5) for k, v in chosen[3].items()},
    }


def _sync_device(device: Any) -> None:
    import torch

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_dual_model_compute_overhead(
    vits_orig: Any,
    vits_dist: Any,
    sample_tensor: Any,
    device: Any,
    *,
    n_warmup: int = 5,
    n_iters: int = 25,
) -> dict[str, Any]:
    """Benchmark exact sequential two-model and shared-backbone dual-decoder overhead.

    Never reports zero overhead for dual-model fusion.
    """

    import torch
    import torch.nn.functional as F

    def _forward_full(mod: Any, x: Any) -> Any:
        out = mod(x)
        return out["logits"] if isinstance(out, dict) else out

    def _forward_shared_dual(x: Any) -> tuple[Any, Any]:
        gs = vits_orig.extract_semantic_grids(x)
        lo = vits_orig.forward_from_semantic_grids(x, gs)
        ld = vits_dist.forward_from_semantic_grids(x, gs)
        return lo, ld

    vits_orig.eval()
    vits_dist.eval()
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

    orig_ms = _bench(lambda: _forward_full(vits_orig, x))
    dist_ms = _bench(lambda: _forward_full(vits_dist, x))
    indep_ms = _bench(lambda: (_forward_full(vits_orig, x), _forward_full(vits_dist, x)))
    shared_ms = _bench(lambda: _forward_shared_dual(x))

    orig_trainable = sum(p.numel() for p in vits_orig.parameters() if p.requires_grad)
    dist_trainable = sum(p.numel() for p in vits_dist.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in vits_orig.backbone.parameters())

    return {
        "device": str(device),
        "input_shape": f"{x.shape[0]}x{x.shape[1]}x{x.shape[2]}x{x.shape[3]}",
        "backbone_params": int(backbone_params),
        "orig_decoder_params": int(orig_trainable),
        "dist_decoder_params": int(dist_trainable),
        "independent_total_params": int(2 * backbone_params + orig_trainable + dist_trainable),
        "shared_backbone_total_params": int(backbone_params + orig_trainable + dist_trainable),
        "single_orig_ms": round(orig_ms, 3),
        "single_dist_ms": round(dist_ms, 3),
        "independent_two_model_ms": round(indep_ms, 3),
        "shared_backbone_dual_decoder_ms": round(shared_ms, 3),
        "independent_overhead_pct": round(((indep_ms - orig_ms) / max(orig_ms, 1e-6)) * 100.0, 2),
        "shared_overhead_pct": round(((shared_ms - orig_ms) / max(orig_ms, 1e-6)) * 100.0, 2),
        "shared_speedup_vs_independent": round(indep_ms / max(shared_ms, 1e-6), 3),
    }
