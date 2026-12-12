"""MR-26B: MR-25 Baseline Reconciliation and Small-Target Dino U-Net SAHI Optimization.

Provides:
1. Feasibility-aware exact atomic threshold calibration (`select_atomic_threshold_with_feasibility`)
   matching MR-25's exact descending-confidence one-to-one sweep while explicitly flagging
   infeasible folds (no silent fallback to an arbitrary threshold like 0.90).
2. Exact MR-25 multi-view consensus fusion with matched small-component rescue arms A–E
   (`run_mr25_exact_with_small_rescue`) preserving MR-25's exact geometry, model-specific
   `source_conf_floor`, `single_view_rescue_conf`, `baseline_length_scale=0.65`, `assoc_iou=0.25`,
   and `center_dist_px=18.0`.
3. Segmentation-specific tiled inference & resolution normalization for DinoUNetInspired:
   - Aspect-preserving overlapping tile grid (`compute_tile_grid`, 2x2 and 3x3 at 20% overlap)
   - Method 1: Box-level tile detection mapping + WBF duplicate merge (`merge_tile_box_detections`)
   - Method 2: Overlap-aware probability-map stitching onto native image grid with 2D raised-cosine
     Hann feathering, mean, or max blending (`stitch_tile_prob_maps`) + tile-boundary seam artifact
     diagnostic (`measure_tile_boundary_artifact`)
   - Resolution-consistent minimum component area scaling (`scale_min_area_for_grid`)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction, _match_predictions_at_iou
from .mr25_multiview_fusion import fuse_projected_detections, project_multiview_detections
from .mr26_adaptive_postproc import ComponentCandidate, assert_mr26_split_allowed


# Exact MR-25 canonical fusion hyperparameters per DinoUNet checkpoint
MR25_EXACT_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "dino_unet_pseudo_mask": {
        "mr25_name": "dino_unet_pseudo_16c7",
        "mask_thr": 0.30,
        "base_min_area": 64,
        "score_agg": "p90",
        "source_thr": 0.99,
        "conf_floor": 0.50,
        "rescue_thr": 0.995,
    },
    "dino_unet_box_mask": {
        "mr25_name": "dino_unet_box_16c7",
        "mask_thr": 0.80,
        "base_min_area": 64,
        "score_agg": "mean",
        "source_thr": 0.97,
        "conf_floor": 0.50,
        "rescue_thr": 0.985,
    },
    "mr23_arm_c": {
        "mr25_name": "mr23_arm_c_pseudo",
        "mask_thr": 0.70,
        "base_min_area": 32,
        "score_agg": "mean",
        "source_thr": 0.96,
        "conf_floor": 0.45,
        "rescue_thr": 0.98,
    },
}


# ---------------------------------------------------------------------------
# 1. Feasibility-Aware Exact Atomic Threshold Calibration (Zero Silent Fallback)
# ---------------------------------------------------------------------------


def select_atomic_threshold_with_feasibility(
    *,
    cal_image_ids: Sequence[Any],
    gt_by_image: dict[Any, list[EvaluationGroundTruth]],
    preds_by_image: dict[Any, list[EvaluationPrediction]],
    fp_budget: float = 0.425,
    iou_thr: float = 0.25,
    max_det_per_image: int = 100,
) -> dict[str, Any]:
    """Exact atomic threshold sweep over all unique scores, explicitly reporting fold feasibility.

    Matches MR-25's exact descending-confidence greedy 1:1 matching pass. Distinguishes:
    - ``feasible_non_trivial=True``: at least one confidence cutoff achieves ``TP > 0`` with
      ``FP/img <= fp_budget``.
    - ``feasible_non_trivial=False``: EVERY non-empty cutoff exceeds ``fp_budget`` (e.g., top-ranked
      predictions are false positives); returns abstaining threshold ``> max_score`` (``TP=0, FP=0``)
      and flags ``infeasible_non_trivial=True`` rather than silently falling back to an arbitrary
      infeasible threshold such as ``0.90``!
    """

    total_gt = sum(len(gt_by_image.get(iid, [])) for iid in cal_image_ids)
    n_imgs = max(len(cal_image_ids), 1)
    if total_gt == 0:
        return {
            "threshold": 1.0001,
            "cal_recall": 0.0,
            "cal_fp_img": 0.0,
            "feasible_non_trivial": False,
            "num_candidates": 0,
        }

    scored: list[tuple[float, int, int]] = []
    for iid in cal_image_ids:
        img_gt = gt_by_image.get(iid, [])
        img_preds = sorted(preds_by_image.get(iid, []), key=lambda p: p.confidence, reverse=True)[:max_det_per_image]
        for pred, mgt, _ in _match_predictions_at_iou(img_gt, img_preds, iou_thr):
            is_tp = 1 if mgt is not None else 0
            scored.append((float(pred.confidence), is_tp, 1 - is_tp))
    scored.sort(key=lambda x: x[0], reverse=True)

    max_conf = scored[0][0] if scored else 0.0
    abstain_thr = max(1.0, max_conf + 1e-4)

    best_thr = abstain_thr
    best_rec = 0.0
    best_fp = 0.0
    feasible_non_trivial = False

    tp_cum = 0
    fp_cum = 0
    i = 0
    n_s = len(scored)
    while i < n_s:
        conf = scored[i][0]
        while i < n_s and scored[i][0] == conf:
            tp_cum += scored[i][1]
            fp_cum += scored[i][2]
            i += 1
        fp_img = fp_cum / float(n_imgs)
        rec = tp_cum / float(total_gt)
        if fp_img <= float(fp_budget) + 1e-12:
            if tp_cum > 0:
                feasible_non_trivial = True
            if rec > best_rec + 1e-12 or (abs(rec - best_rec) <= 1e-12 and fp_img < best_fp - 1e-12):
                best_thr = float(conf)
                best_rec = float(rec)
                best_fp = float(fp_img)
        else:
            break

    return {
        "threshold": float(best_thr),
        "cal_recall": round(float(best_rec), 4),
        "cal_fp_img": round(float(best_fp), 4),
        "feasible_non_trivial": bool(feasible_non_trivial),
        "num_candidates": len(scored),
    }


# ---------------------------------------------------------------------------
# 2. Exact MR-25 Fusion + Matched Small-Component Rescue Arms (A–E)
# ---------------------------------------------------------------------------


def run_mr25_exact_with_small_rescue(
    per_view_candidates: dict[int, Sequence[ComponentCandidate]],
    *,
    K: np.ndarray,
    extrinsics_m3x4: np.ndarray,
    ref_idx: int,
    distance_d: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    image_id: Any,
    model_key: str,
    arm: str = "A_exact_mr25",
    # Override hooks for causal reconciliation waterfall ablation ONLY:
    assoc_iou: float = 0.25,
    center_dist_px: float = 18.0,
    baseline_length_scale: float = 0.65,
    source_conf_floor_override: float | None = None,
    single_view_rescue_conf_override: float | None = None,
    min_distinct_views: int = 2,
) -> list[EvaluationPrediction]:
    """Run exact MR-25 `F_mv_consensus` with optional matched small-component rescue (Arms A–E).

    Arms:
    - ``A_exact_mr25``: Exact MR-25 baseline (`area >= base_min_area`, exact model `conf_floor` & `rescue_thr`).
    - ``B_mr25_plus_ma32``: Exact MR-25 + multi-view rescue for components `32 <= area < base_min_area`.
    - ``C_mr25_plus_ma16``: Exact MR-25 + multi-view rescue for components `16 <= area < base_min_area`.
    - ``D_mr25_plus_ma8``: Exact MR-25 + multi-view rescue for components `8 <= area < base_min_area`.
    - ``E_mr25_plus_conf_dep``: Exact MR-25 + confidence-dependent rescue (`area >= 8` kept for multi-view
      consensus when `score >= conf_floor`; high-conf small `>= 16` with `score >= rescue_thr` also allowed).
    """

    spec = MR25_EXACT_MODEL_PARAMS[model_key]
    agg = str(spec["score_agg"])
    base_ma = int(spec["base_min_area"])
    c_floor = float(spec["conf_floor"]) if source_conf_floor_override is None else float(source_conf_floor_override)
    r_thr = float(spec["rescue_thr"]) if single_view_rescue_conf_override is None else float(single_view_rescue_conf_override)

    if arm == "A_exact_mr25":
        small_ma = base_ma
        allow_solo_small = False
    elif arm == "B_mr25_plus_ma32":
        small_ma = min(32, base_ma)
        allow_solo_small = False
    elif arm == "C_mr25_plus_ma16":
        small_ma = min(16, base_ma)
        allow_solo_small = False
    elif arm == "D_mr25_plus_ma8":
        small_ma = min(8, base_ma)
        allow_solo_small = False
    elif arm == "E_mr25_plus_conf_dep":
        small_ma = min(8, base_ma)
        allow_solo_small = True
    else:
        raise ValueError(f"Unsupported MR-26B multi-view arm: {arm!r}")

    v_indices = sorted(per_view_candidates.keys())
    per_view_preds: dict[int, list[EvaluationPrediction]] = {}
    cap_below_rescue = max(c_floor, r_thr - 1e-4)

    for vi in v_indices:
        vp: list[EvaluationPrediction] = []
        for c in per_view_candidates[vi]:
            sc = float(c.score(agg))
            if sc < c_floor:
                continue
            area = c.mask_area_input_px
            if area >= base_ma:
                vp.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=sc))
            elif area >= small_ma:
                if allow_solo_small and area >= 16 and sc >= r_thr:
                    vp.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=sc))
                else:
                    # Strictly require multi-view consensus (>= min_distinct_views) for small components!
                    vp.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=min(sc, cap_below_rescue)))
        per_view_preds[vi] = vp

    proj = project_multiview_detections(
        per_view_preds,
        v_indices,
        extrinsics_m3x4,
        ref_idx,
        K,
        distance_d=float(distance_d),
        tilt_x_deg=float(tilt_x_deg),
        tilt_y_deg=float(tilt_y_deg),
        projection_mode="center_scale",
        source_conf_floor=c_floor,
    )
    fused, _ = fuse_projected_detections(
        proj,
        image_id=image_id,
        method="F_mv_consensus",
        all_view_indices=v_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_idx,
        K=K,
        distance_d=float(distance_d),
        tilt_x_deg=float(tilt_x_deg),
        tilt_y_deg=float(tilt_y_deg),
        assoc_iou=float(assoc_iou),
        center_dist_px=float(center_dist_px),
        baseline_length_scale=float(baseline_length_scale),
        min_distinct_views=int(min_distinct_views),
        single_view_rescue_conf=r_thr,
    )
    return fused


# ---------------------------------------------------------------------------
# 3. Segmentation-Specific Tiled Inference (SAHI) & Probability-Map Stitching
# ---------------------------------------------------------------------------


def scale_min_area_for_grid(
    base_min_area_at_256x320: int,
    *,
    grid_h: int,
    grid_w: int,
    ref_h: int = 256,
    ref_w: int = 320,
) -> int:
    """Scale minimum connected-component area proportionally with effective pixel-grid area."""

    ratio = float(grid_h * grid_w) / float(ref_h * ref_w)
    return max(1, int(round(float(base_min_area_at_256x320) * ratio)))


def compute_tile_grid(
    img_w: int,
    img_h: int,
    *,
    rows: int = 2,
    cols: int = 2,
    overlap_frac: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Compute aspect-preserving overlapping tile boxes ``(x1, y1, x2, y2)`` covering ``(img_w, img_h)``.

    Exact formula solves ``N * tile - (N - 1) * overlap * tile = dim`` so all tiles share identical
    aspect ratio ``img_w / img_h`` (zero stretching when resized to ``256×320`` on `640×512` POP!).
    """

    if rows < 1 or cols < 1:
        raise ValueError(f"Tile grid rows/cols must be >= 1, got {rows}x{cols}")
    if not (0.0 <= overlap_frac < 0.8):
        raise ValueError(f"Invalid overlap_frac: {overlap_frac}")

    def _spans(dim: int, n: int) -> list[tuple[int, int]]:
        if n == 1:
            return [(0, dim)]
        tile = int(math.ceil(dim / (n - (n - 1) * overlap_frac)))
        tile = min(tile, dim)
        step = float(dim - tile) / float(n - 1)
        out = []
        for i in range(n):
            a = int(round(i * step))
            b = min(dim, a + tile)
            a = max(0, b - tile)
            out.append((a, b))
        return out

    xs = _spans(int(img_w), int(cols))
    ys = _spans(int(img_h), int(rows))
    return [(x1, y1, x2, y2) for (y1, y2) in ys for (x1, x2) in xs]


def _raised_cosine_weight_2d(h: int, w: int, eps: float = 0.05) -> np.ndarray:
    """Smooth 2D Hann / raised-cosine feathering mask (peaks at tile center, tapers gently to ``eps`` at edges)."""

    wy = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(h, dtype=np.float32) + 0.5) / max(h, 1)))
    wx = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(w, dtype=np.float32) + 0.5) / max(w, 1)))
    return (eps + (1.0 - eps) * np.outer(wy, wx)).astype(np.float32)


def stitch_tile_prob_maps(
    tile_probs: Sequence[np.ndarray],
    tile_boxes: Sequence[tuple[int, int, int, int]],
    *,
    canvas_w: int,
    canvas_h: int,
    blend_mode: str = "hann",
    full_prob_map: np.ndarray | None = None,
    full_weight: float = 0.35,
) -> np.ndarray:
    """Reconstruct a single native-resolution probability map from overlapping tile probability maps.

    Supports:
    - ``blend_mode="hann"``: 2D raised-cosine overlap-aware feathering (suppresses tile-boundary seams!).
    - ``blend_mode="mean"``: uniform overlap averaging.
    - ``blend_mode="max"``: pixel-wise maximum across overlapping tiles.
    - Optional ``full_prob_map`` blended with weight ``full_weight`` for Full + Tiled inference!
    """

    if len(tile_probs) != len(tile_boxes) or not tile_probs:
        raise ValueError("tile_probs and tile_boxes must be non-empty and equal length")

    if blend_mode == "max":
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        for tp, (x1, y1, x2, y2) in zip(tile_probs, tile_boxes):
            tw, th = x2 - x1, y2 - y1
            up = np.asarray(Image.fromarray(tp.astype(np.float32), mode="F").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
            canvas[y1:y2, x1:x2] = np.maximum(canvas[y1:y2, x1:x2], up)
        if full_prob_map is not None:
            fup = np.asarray(Image.fromarray(full_prob_map.astype(np.float32), mode="F").resize((canvas_w, canvas_h), Image.Resampling.BILINEAR), dtype=np.float32)
            canvas = np.maximum(canvas, fup)
        return np.clip(canvas, 0.0, 1.0)

    acc = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    wsum = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for tp, (x1, y1, x2, y2) in zip(tile_probs, tile_boxes):
        tw, th = x2 - x1, y2 - y1
        up = np.asarray(Image.fromarray(tp.astype(np.float32), mode="F").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
        if blend_mode == "hann":
            wt = _raised_cosine_weight_2d(th, tw)
        elif blend_mode == "mean":
            wt = np.ones((th, tw), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported blend_mode: {blend_mode!r}")
        acc[y1:y2, x1:x2] += up * wt
        wsum[y1:y2, x1:x2] += wt

    if full_prob_map is not None and float(full_weight) > 0.0:
        fup = np.asarray(Image.fromarray(full_prob_map.astype(np.float32), mode="F").resize((canvas_w, canvas_h), Image.Resampling.BILINEAR), dtype=np.float32)
        acc += fup * float(full_weight)
        wsum += float(full_weight)

    return np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0).astype(np.float32)


def measure_tile_boundary_artifact(
    stitched_prob: np.ndarray,
    tile_boxes: Sequence[tuple[int, int, int, int]],
) -> dict[str, float]:
    """Quantify probability discontinuity along internal tile boundaries vs. interior gradient baseline."""

    h, w = stitched_prob.shape
    v_seams = sorted({x for (x1, _, x2, _) in tile_boxes for x in (x1, x2) if 1 <= x <= w - 2})
    h_seams = sorted({y for (_, y1, _, y2) in tile_boxes for y in (y1, y2) if 1 <= y <= h - 2})

    seam_diffs: list[float] = []
    for x in v_seams:
        seam_diffs.append(float(np.mean(np.abs(stitched_prob[:, x] - stitched_prob[:, x - 1]))))
    for y in h_seams:
        seam_diffs.append(float(np.mean(np.abs(stitched_prob[y, :] - stitched_prob[y - 1, :]))))

    interior_dx = float(np.mean(np.abs(stitched_prob[:, 1:] - stitched_prob[:, :-1])))
    interior_dy = float(np.mean(np.abs(stitched_prob[1:, :] - stitched_prob[:-1, :])))
    interior_grad = 0.5 * (interior_dx + interior_dy)
    seam_grad = float(np.mean(seam_diffs)) if seam_diffs else 0.0
    return {
        "seam_grad": round(seam_grad, 6),
        "interior_grad": round(interior_grad, 6),
        "seam_to_interior_ratio": round(seam_grad / max(interior_grad, 1e-6), 3),
    }


def merge_tile_box_detections(
    per_tile_dets: Sequence[Sequence[EvaluationPrediction]],
    *,
    image_id: Any,
    iou_threshold: float = 0.45,
    mode: str = "wbf",
) -> list[EvaluationPrediction]:
    """Method 1 (Box-level tile merge): merge native-coordinate tile detections via WBF or NMS."""

    flat = sorted([p for tl in per_tile_dets for p in tl], key=lambda p: p.confidence, reverse=True)
    if not flat:
        return []

    if mode == "nms":
        kept: list[EvaluationPrediction] = []
        for p in flat:
            if any(box_iou(p.box, k.box) >= float(iou_threshold) for k in kept):
                continue
            kept.append(EvaluationPrediction(image_id=image_id, box=list(p.box), confidence=float(p.confidence)))
        return kept

    # Weighted Boxes Fusion (confidence-weighted average of overlapping clusters, keeping max cluster score)
    clusters: list[list[EvaluationPrediction]] = []
    rep_boxes: list[list[float]] = []
    for p in flat:
        best_ci, best_iou = -1, 0.0
        for ci, rb in enumerate(rep_boxes):
            v = box_iou(p.box, rb)
            if v >= float(iou_threshold) and v > best_iou:
                best_iou, best_ci = v, ci
        if best_ci >= 0:
            clusters[best_ci].append(p)
            ws = np.array([max(q.confidence, 1e-4) for q in clusters[best_ci]], dtype=np.float64)
            bs = np.array([q.box for q in clusters[best_ci]], dtype=np.float64)
            rep_boxes[best_ci] = (ws[:, None] * bs).sum(axis=0).tolist()
            wsum = float(ws.sum())
            rep_boxes[best_ci] = [v / wsum for v in rep_boxes[best_ci]]
        else:
            clusters.append([p])
            rep_boxes.append(list(p.box))

    merged: list[EvaluationPrediction] = []
    for cl, rb in zip(clusters, rep_boxes):
        # Preserve top confidence (avoid penalizing a person seen inside only 1 non-overlapping tile!)
        conf = max(q.confidence for q in cl)
        merged.append(EvaluationPrediction(image_id=image_id, box=rb, confidence=float(conf)))
    merged.sort(key=lambda p: p.confidence, reverse=True)
    return merged


def map_tile_box_to_native(
    tile_box: Sequence[float],
    tile_region: tuple[int, int, int, int],
    *,
    tile_input_w: int = 320,
    tile_input_h: int = 256,
) -> list[float]:
    """Map a box in ``(tile_input_w, tile_input_h)`` tile coordinates cleanly into native image coordinates."""

    rx1, ry1, rx2, ry2 = tile_region
    sx = float(rx2 - rx1) / float(tile_input_w)
    sy = float(ry2 - ry1) / float(tile_input_h)
    bx1, by1, bx2, by2 = [float(v) for v in tile_box]
    return [
        rx1 + bx1 * sx,
        ry1 + by1 * sy,
        rx1 + bx2 * sx,
        ry1 + by2 * sy,
    ]
