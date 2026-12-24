"""Non-circular boundary recovery & volumetric occlusion diagnostics (Stage 11.8).

Implements three strictly separated evaluation primitives:
  1. Exact binary silhouette metrics (Cheng et al. CVPR 2021 Boundary IoU, Mask IoU,
     Dice, symmetric Boundary F1, and 95th-percentile Hausdorff distance) — intended
     exclusively for independent silhouettes, **never** Otsu training pseudo-masks.
  2. Component-geometry and detection-error taxonomy (box-fill ratio, isoperimetric
     compactness, GT fragmentation, multi-GT merging, localization error, duplicate
     fragments, warm-glare vs. cool-canopy clutter).
  3. Clean wrapper around the MR-29 3D volumetric forest simulator exposing exact
     amodal & unoccluded visible human silhouettes, per-target blocked-ray fraction,
     and oracle blind-cell flags without modifying MR-22 or MR-29 source files.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from forestpersons.mr22_simulation_coverage import compute_oracle_and_simple_coverage
from forestpersons.mr29_multiview_multimodal_simulation import (
    PairedRGBThermalScene,
    _paint_paired_targets,
    _sample_ground_z,
    _trace_canopy_rays_paired,
    project_paired_person_boxes,
)


def extract_binary_boundary(mask: np.ndarray, width_px: int = 2) -> np.ndarray:
    """Return boolean boundary band ``mask & ~erode(mask, width_px)``.

    For tiny masks whose erosion vanishes completely, returns ``mask`` unchanged so
    every non-empty silhouette retains a well-defined boundary band.
    """

    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
    w = max(1, int(width_px))
    # Pad with False so foreground pixels touching image edges count as boundary
    padded = np.pad(m, pad_width=w, mode="constant", constant_values=False)
    struct = ndimage.generate_binary_structure(2, 1)
    eroded = ndimage.binary_erosion(padded, structure=struct, iterations=w)
    eroded = eroded[w:-w, w:-w]
    bnd = m & (~eroded)
    return bnd if np.any(bnd) else m.copy()


def compute_mask_iou_and_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Compute binary Mask IoU and Dice coefficient."""

    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    if union == 0:
        return 1.0, 1.0
    ps, gs = int(p.sum()), int(g.sum())
    return float(inter / union), float((2.0 * inter) / max(1, ps + gs))


def compute_boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, width_px: int = 2) -> float:
    """Exact Cheng et al. (CVPR 2021) Boundary IoU over morphological boundary bands."""

    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    p_any, g_any = bool(np.any(p)), bool(np.any(g))
    if not p_any and not g_any:
        return 1.0
    if not p_any or not g_any:
        return 0.0
    pb = extract_binary_boundary(p, width_px=width_px)
    gb = extract_binary_boundary(g, width_px=width_px)
    inter = int(np.logical_and(pb, gb).sum())
    union = int(np.logical_or(pb, gb).sum())
    return float(inter / max(1, union))


def compute_boundary_f1_and_hd95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_px: float = 2.0,
) -> tuple[float, float | None]:
    """Compute symmetric Boundary F1 at ``tolerance_px`` and 95th-percentile Hausdorff distance."""

    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if not np.any(p) or not np.any(g):
        return (1.0 if (not np.any(p) and not np.any(g)) else 0.0), None

    pb = extract_binary_boundary(p, width_px=1)
    gb = extract_binary_boundary(g, width_px=1)
    dt_to_g = ndimage.distance_transform_edt(~gb)
    dt_to_p = ndimage.distance_transform_edt(~pb)
    d_p2g = dt_to_g[pb]
    d_g2p = dt_to_p[gb]
    tol = float(tolerance_px)
    prec = float(np.mean(d_p2g <= tol))
    rec = float(np.mean(d_g2p <= tol))
    bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    hd95 = float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))
    return float(bf1), hd95


def compute_component_compactness_and_fill(mask: np.ndarray) -> dict[str, float]:
    """Compute area, bounding-box fill ratio, perimeter, and isoperimetric compactness."""

    m = np.asarray(mask, dtype=bool)
    area = int(m.sum())
    if area == 0:
        return {
            "area_px": 0.0,
            "bbox_area_px": 0.0,
            "box_fill_ratio": 0.0,
            "perimeter_px": 0.0,
            "isoperimetric_compactness": 0.0,
        }
    ys, xs = np.nonzero(m)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    bbox_area = max(1, bw * bh)
    bnd = extract_binary_boundary(m, width_px=1)
    perim = float(max(1, int(bnd.sum())))
    compact = float(min(1.0, (4.0 * math.pi * area) / (perim * perim)))
    return {
        "area_px": float(area),
        "bbox_area_px": float(bbox_area),
        "box_fill_ratio": float(area / bbox_area),
        "perimeter_px": perim,
        "isoperimetric_compactness": compact,
    }


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ba = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / max(1e-9, aa + ba - inter))


def _box_mean_intensity(gray: np.ndarray, box: Sequence[float]) -> float:
    h, w = gray.shape[:2]
    x1 = max(0, min(w - 1, int(math.floor(float(box[0])))))
    y1 = max(0, min(h - 1, int(math.floor(float(box[1])))))
    x2 = max(x1 + 1, min(w, int(math.ceil(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(math.ceil(float(box[3])))))
    return float(np.mean(gray[y1:y2, x1:x2]))


def decompose_ir_detection_errors(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes_scores: Sequence[tuple[Sequence[float], float]],
    image_gray: np.ndarray,
    *,
    score_thr: float = 0.99,
    iou_match: float = 0.50,
    iou_loc_low: float = 0.10,
    glare_quantile: float = 0.90,
) -> dict[str, int]:
    """Decompose single-image predictions into TP, fragmentation, merging, and FP taxonomy.

    Every FP at ``score >= score_thr`` receives exactly one mutually exclusive label:
      1. ``loc_error_iou10_50``: overlaps an *unmatched* GT with ``iou_loc_low <= IoU < iou_match``.
      2. ``duplicate_fragment``: overlaps an *already-matched* GT with ``IoU >= iou_loc_low``.
      3. ``warm_glare_fp``: mean patch intensity >= ``glare_quantile`` of the image.
      4. ``cool_canopy_clutter_fp``: remaining background clutter.
    """

    gray = np.asarray(image_gray, dtype=np.float32)
    glare_thr = float(np.quantile(gray, float(glare_quantile))) if gray.size else 1.0

    active = sorted(
        [(tuple(float(v) for v in b), float(s)) for b, s in pred_boxes_scores if float(s) >= float(score_thr)],
        key=lambda t: t[1],
        reverse=True,
    )
    gts = [tuple(float(v) for v in g) for g in gt_boxes]

    matched_gt: set[int] = set()
    pred_match: list[int | None] = []
    # Greedy 1-to-1 matching by descending score
    for pb, _ in active:
        best_i, best_iou = -1, 0.0
        for gi, gb in enumerate(gts):
            if gi in matched_gt:
                continue
            ov = _box_iou_xyxy(pb, gb)
            if ov >= float(iou_match) and ov > best_iou:
                best_iou = ov
                best_i = gi
        if best_i >= 0:
            matched_gt.add(best_i)
            pred_match.append(best_i)
        else:
            pred_match.append(None)

    # Fragmentation: GT overlapped (IoU >= iou_loc_low) by >= 2 active predictions
    fragmented_gt = 0
    for gi, gb in enumerate(gts):
        n_hit = sum(1 for pb, _ in active if _box_iou_xyxy(pb, gb) >= float(iou_loc_low))
        if n_hit >= 2:
            fragmented_gt += 1

    # Merging: single active prediction overlapping >= 2 distinct GTs with IoU >= iou_loc_low
    merged_comp = 0
    for pb, _ in active:
        n_gt = sum(1 for gb in gts if _box_iou_xyxy(pb, gb) >= float(iou_loc_low))
        if n_gt >= 2:
            merged_comp += 1

    loc_err = dup_frag = warm_fp = cool_fp = 0
    for (pb, _), mg in zip(active, pred_match):
        if mg is not None:
            continue
        ov_unmatched = max((_box_iou_xyxy(pb, gts[gi]) for gi in range(len(gts)) if gi not in matched_gt), default=0.0)
        ov_matched = max((_box_iou_xyxy(pb, gts[gi]) for gi in matched_gt), default=0.0)
        if ov_unmatched >= float(iou_loc_low):
            loc_err += 1
        elif ov_matched >= float(iou_loc_low):
            dup_frag += 1
        elif _box_mean_intensity(gray, pb) > glare_thr:
            warm_fp += 1
        else:
            cool_fp += 1

    return {
        "n_gt": len(gts),
        "tp": len(matched_gt),
        "fn": len(gts) - len(matched_gt),
        "fp": loc_err + dup_frag + warm_fp + cool_fp,
        "fragmented_gt": fragmented_gt,
        "merged_comp": merged_comp,
        "loc_error_iou10_50": loc_err,
        "duplicate_fragment": dup_frag,
        "warm_glare_fp": warm_fp,
        "cool_canopy_clutter_fp": cool_fp,
    }


def decompose_empty_forest_clutter(
    prob_map: np.ndarray,
    image_gray: np.ndarray,
    *,
    mask_thr: float = 0.30,
    min_area: int = 64,
    glare_quantile: float = 0.90,
) -> dict[str, float]:
    """Partition raw empty-forest predicted components into warm hotspots vs. cool canopy."""

    pm = np.asarray(prob_map, dtype=np.float32)
    gray = np.asarray(image_gray, dtype=np.float32)
    if gray.shape != pm.shape:
        raise ValueError(f"prob_map shape {pm.shape} must match image_gray shape {gray.shape}")

    glare_thr = float(np.quantile(gray, float(glare_quantile))) if gray.size else 1.0
    binary = pm >= float(mask_thr)
    labeled, n_cc = ndimage.label(binary)
    warm_cc = cool_cc = 0
    for cid in range(1, n_cc + 1):
        cm = labeled == cid
        if int(cm.sum()) < int(min_area):
            continue
        if float(np.mean(gray[cm])) > glare_thr:
            warm_cc += 1
        else:
            cool_cc += 1
    uncertain_rim = float(np.mean((pm > 0.10) & (pm < 0.90)))
    return {
        "total_comps": float(warm_cc + cool_cc),
        "warm_hotspot_comps": float(warm_cc),
        "cool_canopy_comps": float(cool_cc),
        "uncertain_rim_frac": uncertain_rim,
        "frac_px_ge_thr": float(np.mean(binary)),
    }


def render_synthetic_silhouette_benchmark(
    paired: PairedRGBThermalScene,
    *,
    view_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Render thermal MR-29 views WITH exact amodal & visible human silhouette masks.

    Leaves ``mr29_multiview_multimodal_simulation.py`` completely untouched. Returns
    per-view thermal images (`uint8 HxW`), exact boolean `amodal_masks[tid]`, exact
    unoccluded `visible_masks[tid]`, per-target `blocked_ray_frac`, projected 3D GT
    boxes, and oracle blind-cell flags for the reference viewpoint.
    """

    sc = paired.base_scene
    v_list = list(range(sc.num_views)) if view_indices is None else [int(i) for i in view_indices]
    h, w = sc.img_h, sc.img_w
    K = sc.K
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    d_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones((h, w), dtype=np.float64)], axis=-1)

    th_views: dict[int, np.ndarray] = {}
    ref_amodal: dict[int, np.ndarray] = {}
    ref_visible: dict[int, np.ndarray] = {}
    ref_blocked_frac: dict[int, float] = {}
    ref_gt_boxes: list[dict[str, Any]] = []

    for vidx in v_list:
        M = sc.Ms_true[vidx]
        R, t = M[:, :3], M[:, 3]
        cam_c = -(R.T @ t)
        dirs_w = np.einsum("ij,hwj->hwi", R.T, d_cam)

        # Flat-plane approximation for fast initial ground intersection, refined once for relief
        dz = np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], 1e-6)
        t_g = (float(sc.altitude_m) - cam_c[2]) / dz
        wx_g = cam_c[0] + dirs_w[..., 0] * t_g
        wy_g = cam_c[1] + dirs_w[..., 1] * t_g
        if float(paired.terrain_relief_m) > 1e-4:
            z_loc = _sample_ground_z(paired, wx_g, wy_g)
            t_g = (z_loc - cam_c[2]) / dz
            wx_g = cam_c[0] + dirs_w[..., 0] * t_g
            wy_g = cam_c[1] + dirs_w[..., 1] * t_g

        th_g, _, person_masks, _, _ = _paint_paired_targets(paired, wx_g, wy_g, cam_c, dirs_w, view_time_s=0.0)
        hit, hit_temp, _ = _trace_canopy_rays_paired(paired, cam_c, dirs_w)
        th_out = np.where(hit, hit_temp, th_g)
        th_views[vidx] = np.clip(th_out * 255.0, 0.0, 255.0).astype(np.uint8)

        if vidx == sc.ref_idx:
            ref_gt_boxes = project_paired_person_boxes(paired, view_idx=vidx, view_time_s=0.0)
            for tid, amodal in person_masks.items():
                am = np.asarray(amodal, dtype=bool)
                vis = am & (~hit)
                n_am = int(am.sum())
                n_vis = int(vis.sum())
                ref_amodal[int(tid)] = am
                ref_visible[int(tid)] = vis
                ref_blocked_frac[int(tid)] = float(1.0 - (n_vis / n_am)) if n_am > 0 else 1.0

    # Oracle multi-view blind-cell coverage across all aperture views
    cov_info = compute_oracle_and_simple_coverage(sc, view_indices=v_list)
    t_occ_map = cov_info["target_occ_by_id"]
    target_oracle_blind: dict[int, bool] = {}
    target_oracle_clear_frac: dict[int, float] = {}
    for tgt in paired.targets_ext:
        if not tgt.is_person:
            continue
        info = t_occ_map.get(tgt.target_id, {"clear_views": 0, "in_fov_views": 1, "is_oracle_blind_spot": True})
        n_in = max(1, int(info["in_fov_views"]))
        n_clr = int(info["clear_views"])
        target_oracle_clear_frac[int(tgt.target_id)] = float(n_clr / n_in)
        target_oracle_blind[int(tgt.target_id)] = bool(info["is_oracle_blind_spot"])

    return {
        "th_views_u8": th_views,
        "ref_idx": sc.ref_idx,
        "ref_gt_boxes": ref_gt_boxes,
        "ref_amodal_masks": ref_amodal,
        "ref_visible_masks": ref_visible,
        "ref_blocked_ray_frac": ref_blocked_frac,
        "target_oracle_clear_frac": target_oracle_clear_frac,
        "target_oracle_blind": target_oracle_blind,
        "volumetric_veg_density": float(sc.volumetric_veg_density),
        "projected_canopy_coverage": float(sc.projected_canopy_coverage),
        "oracle_scene_blind_frac": float(cov_info["frac_oracle_clear_0_blindspot"]),
    }
