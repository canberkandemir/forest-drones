"""MR-07: Multi-Modal RGB-Thermal Fusion utilities, calibration, alignment, and diagnostics.

Implements reusable, training-free multimodal fusion methods (A-G) plus alignment
perturbation, independent per-modality score calibration, complementarity / error
decomposition, and MR-28 pipeline design specifications for LogXY aerial SAR detection.

All utilities preserve strict non-TEST split isolation and canonical MR-25 behavior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from . import aos_visibility as av
from .detection import box_iou
from .evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)
from .mr27a_aos_dataset_audit import assert_mr27a_split_allowed


def assert_mr07_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking any protected TEST partition or AOS TEST scene."""

    assert_mr27a_split_allowed(split_name, scene)


# ---------------------------------------------------------------------------
# 1. Exact 4-Corner Box Homography & Controlled Misalignment Perturbations
# ---------------------------------------------------------------------------


def transform_box_corners_homography(
    box_xyxy: Sequence[float],
    H_src_to_dst: np.ndarray,
    *,
    width: int = 512,
    height: int = 512,
) -> list[float] | None:
    """Transform all 4 bounding-box corners via homography ``H_src_to_dst``.

    Uses exact corner projection (``[x1, y1], [x2, y1], [x2, y2], [x1, y2]``) and returns
    the axis-aligned enclosing box clipped to ``[0, width] x [0, height]``, or ``None`` if
    degenerate after clipping.
    """

    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    corners = np.array(
        [
            [x1, x2, x2, x1],
            [y1, y1, y2, y2],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = np.asarray(H_src_to_dst, dtype=np.float64)
    proj = H @ corners
    w = proj[2]
    if np.any(np.abs(w) < 1e-8) or np.any(w <= 0.0):
        return None
    xs = proj[0] / w
    ys = proj[1] / w
    nx1 = float(np.clip(np.min(xs), 0.0, float(width)))
    ny1 = float(np.clip(np.min(ys), 0.0, float(height)))
    nx2 = float(np.clip(np.max(xs), 0.0, float(width)))
    ny2 = float(np.clip(np.max(ys), 0.0, float(height)))
    if (nx2 - nx1) < 1.0 or (ny2 - ny1) < 1.0:
        return None
    return [nx1, ny1, nx2, ny2]


def perturb_detections_shift(
    dets: Sequence[dict[str, Any]],
    dx_px: float,
    dy_px: float,
    *,
    width: int = 512,
    height: int = 512,
) -> list[dict[str, Any]]:
    """Apply a controlled synthetic translation ``(dx_px, dy_px)`` to detection boxes."""

    out: list[dict[str, Any]] = []
    for d in dets:
        x1, y1, x2, y2 = [float(v) for v in d["box"]]
        nx1 = float(np.clip(x1 + dx_px, 0.0, float(width)))
        ny1 = float(np.clip(y1 + dy_px, 0.0, float(height)))
        nx2 = float(np.clip(x2 + dx_px, 0.0, float(width)))
        ny2 = float(np.clip(y2 + dy_px, 0.0, float(height)))
        if (nx2 - nx1) >= 1.0 and (ny2 - ny1) >= 1.0:
            item = dict(d)
            item["box"] = [nx1, ny1, nx2, ny2]
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# 2. Independent Per-Modality Confidence Calibration (Calibration-Split Only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModalityScoreCalibrator:
    """Monotone logistic (Platt) probability calibrator fitted on calibration fold only."""

    a: float
    b: float
    base_rate: float
    n_samples: int
    raw_ece: float
    cal_ece: float
    raw_brier: float
    cal_brier: float

    def transform(self, score: float) -> float:
        s = float(np.clip(score, 1e-6, 1.0 - 1e-6))
        logit = math.log(s / (1.0 - s))
        z = float(np.clip(self.a * logit + self.b, -30.0, 30.0))
        return 1.0 / (1.0 + math.exp(-z))


def compute_ece_and_brier(probs: Sequence[float], labels: Sequence[int], *, n_bins: int = 10) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Brier score on binary detection correctness."""

    if len(probs) == 0:
        return 0.0, 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece), brier


def fit_modality_score_calibrator(
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    gts_by_img: Mapping[str, Sequence[EvaluationGroundTruth]],
    image_ids: Sequence[str],
    *,
    iou_threshold: float = 0.25,
    max_per_image: int = 30,
) -> ModalityScoreCalibrator:
    """Fit a regularized monotone Platt calibrator on calibration-split detections only.

    Maps heterogeneous detector confidence scales (YOLO, FCOS Full-MVR, Dino U-Net)
    onto a comparable empirical TP-probability scale ``[0, 1]`` without touching evaluation data.
    """

    raw_scores: list[float] = []
    labels: list[int] = []
    for img_id in image_ids:
        gts = list(gts_by_img.get(img_id, []))
        dets = sorted(preds_by_img.get(img_id, []), key=lambda d: float(d["confidence"]), reverse=True)[:max_per_image]
        ev_preds = [EvaluationPrediction(img_id, list(d["box"]), float(d["confidence"])) for d in dets]
        matches = _match_predictions_at_iou(gts, ev_preds, iou_threshold)
        for pred, mgt, _ in matches:
            raw_scores.append(float(np.clip(pred.confidence, 1e-6, 1.0 - 1e-6)))
            labels.append(1 if mgt is not None else 0)

    n = len(raw_scores)
    if n < 5:
        return ModalityScoreCalibrator(1.0, 0.0, 0.0, n, 0.0, 0.0, 0.0, 0.0)

    s_arr = np.asarray(raw_scores, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.float64)
    base_rate = float(np.mean(y_arr))
    raw_ece, raw_brier = compute_ece_and_brier(s_arr, labels)

    if len(set(labels)) < 2:
        # Degenerate all-negative or all-positive calibration fold: shrink smoothly toward prior
        prior_p = float(np.clip((float(np.sum(y_arr)) + 0.5) / (n + 1.0), 1e-3, 1.0 - 1e-3))
        b_only = math.log(prior_p / (1.0 - prior_p))
        cal_probs = [1.0 / (1.0 + math.exp(-np.clip(0.25 * math.log(s / (1.0 - s)) + b_only, -30, 30))) for s in s_arr]
        cal_ece, cal_brier = compute_ece_and_brier(cal_probs, labels)
        return ModalityScoreCalibrator(0.25, float(b_only), base_rate, n, raw_ece, cal_ece, raw_brier, cal_brier)

    logits = np.log(s_arr / (1.0 - s_arr))

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * logits + b, -30.0, 30.0)
        # Numerically stable binary cross-entropy + mild L2 regularization
        nll = np.mean(np.logaddexp(0.0, z) - y_arr * z)
        reg = 1e-2 * ((a - 1.0) ** 2) + 1e-3 * (b ** 2)
        return float(nll + reg)

    res = minimize(_loss, x0=np.array([1.0, 0.0]), bounds=[(0.05, 8.0), (-12.0, 12.0)], method="L-BFGS-B")
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(a_opt * logits + b_opt, -30.0, 30.0)))
    cal_ece, cal_brier = compute_ece_and_brier(cal_probs.tolist(), labels)
    return ModalityScoreCalibrator(a_opt, b_opt, base_rate, n, raw_ece, cal_ece, raw_brier, cal_brier)


def calibrate_predictions_map(
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    calibrator: ModalityScoreCalibrator,
) -> dict[str, list[dict[str, Any]]]:
    """Return a copy of predictions with independently calibrated ``confidence`` scores."""

    out: dict[str, list[dict[str, Any]]] = {}
    for img_id, dets in preds_by_img.items():
        cur: list[dict[str, Any]] = []
        for d in dets:
            item = dict(d)
            item["raw_confidence"] = float(d["confidence"])
            item["confidence"] = calibrator.transform(float(d["confidence"]))
            cur.append(item)
        out[img_id] = cur
    return out


# ---------------------------------------------------------------------------
# 3. Cross-Modal Matching & Fusion Methods (B, C, D, E, F, G)
# ---------------------------------------------------------------------------


def _box_center(box: Sequence[float]) -> tuple[float, float]:
    return 0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))


def _box_iou_pair(b1: Sequence[float], b2: Sequence[float]) -> float:
    return float(box_iou([float(v) for v in b1], [float(v) for v in b2]))


def _nms_dict_dets(dets: Sequence[dict[str, Any]], iou_thr: float = 0.50) -> list[dict[str, Any]]:
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: float(dets[i]["confidence"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for idx in order:
        cand = dets[idx]
        cb = [float(v) for v in cand["box"]]
        if all(float(box_iou(cb, [float(v) for v in k["box"]])) <= iou_thr for k in kept):
            kept.append(dict(cand))
    return kept


def match_cross_modal_detections(
    th_dets: Sequence[dict[str, Any]],
    rgb_dets: Sequence[dict[str, Any]],
    *,
    iou_thr: float = 0.25,
    max_center_dist_px: float | None = None,
) -> tuple[list[tuple[int, int, float, float]], list[int], list[int]]:
    """Greedy one-to-one cross-modal matching between thermal and RGB detections.

    A pair ``(i_th, j_rgb)`` is eligible if ``IoU >= iou_thr`` OR (when
    ``max_center_dist_px`` is set) ``center_dist <= max_center_dist_px``.
    Returns ``(matched_pairs, unmatched_th_indices, unmatched_rgb_indices)``.
    """

    candidates: list[tuple[float, int, int, float, float]] = []
    for i, td in enumerate(th_dets):
        tcx, tcy = _box_center(td["box"])
        for j, rd in enumerate(rgb_dets):
            rcx, rcy = _box_center(rd["box"])
            iou = _box_iou_pair(td["box"], rd["box"])
            dist = math.hypot(tcx - rcx, tcy - rcy)
            ok = (iou >= iou_thr) or (max_center_dist_px is not None and dist <= max_center_dist_px)
            if ok:
                # Prioritize higher IoU, then closer center distance
                rank_key = iou + (0.05 * max(0.0, 1.0 - dist / max(max_center_dist_px or 20.0, 1.0)))
                candidates.append((rank_key, i, j, iou, dist))
    candidates.sort(key=lambda x: x[0], reverse=True)

    used_th: set[int] = set()
    used_rgb: set[int] = set()
    matched: list[tuple[int, int, float, float]] = []
    for _, i, j, iou, dist in candidates:
        if i not in used_th and j not in used_rgb:
            used_th.add(i)
            used_rgb.add(j)
            matched.append((i, j, iou, dist))

    un_th = [i for i in range(len(th_dets)) if i not in used_th]
    un_rgb = [j for j in range(len(rgb_dets)) if j not in used_rgb]
    return matched, un_th, un_rgb


def _weighted_box_merge(b_th: Sequence[float], b_rgb: Sequence[float], w_th: float, w_rgb: float) -> list[float]:
    tot = max(float(w_th) + float(w_rgb), 1e-8)
    wt = float(w_th) / tot
    wr = float(w_rgb) / tot
    return [wt * float(b_th[k]) + wr * float(b_rgb[k]) for k in range(4)]


def fuse_multimodal_frame(
    th_dets: Sequence[dict[str, Any]],
    rgb_dets: Sequence[dict[str, Any]],
    method: str,
    *,
    w_th: float = 0.75,
    loc_rel_th: float = 0.75,
    iou_match: float = 0.25,
    center_tol_px: float = 18.0,
    rgb_rescue_floor: float = 0.35,
    veto_penalty: float = 0.15,
    veto_high_th_protect: float = 0.70,
    image_cues: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Fuse independently calibrated thermal and RGB detections on one aligned frame.

    Supported methods:
      - ``B_union_nms``: Independent detection union + class-aware NMS (`IoU=0.50`)
      - ``C_agree_iou_strict``: Strict cross-modal IoU agreement (`IoU>=iou_match` only)
      - ``C_agree_ctr_strict``: Strict alignment-tolerant center-distance agreement
      - ``D_max``: Maximum calibrated confidence across matched/unmatched union
      - ``D_mean``: Equal-weight mean confidence (`0.5*p_th + 0.5*p_rgb`, unmatched `0.5*p`)
      - ``D_weighted_th_primary``: Thermal-primary weighted sum (`w_th*p_th + (1-w_th)*p_rgb`)
      - ``D_weighted_rgb_primary``: RGB-primary weighted sum (`0.25*p_th + 0.75*p_rgb`)
      - ``D_prob_noisy_or``: Probabilistic noisy-OR (`1 - (1-p_th)*(1-p_rgb)`)
      - ``E_wbf_conf``: Cross-modal Weighted Boxes Fusion (confidence-weighted coords)
      - ``E_wbf_loc_rel``: Modality-localization-reliability weighted WBF
      - ``E_wbf_align_tol``: Alignment-tolerant (`IoU>=0.15` or `dist<=center_tol_px`) WBF
      - ``F_th_primary_rgb_rescue``: Thermal-primary keeping unmatched thermal + calibrated RGB rescue
      - ``F_th_primary_rgb_veto``: Thermal-primary + mild RGB-absent penalty on low-conf thermal only
      - ``G_deployable_adaptive``: Label-free observable image-quality adaptive modality weighting
    """

    th_list = list(th_dets)
    rgb_list = list(rgb_dets)

    if method == "B_union_nms":
        pooled = [dict(d, source="thermal") for d in th_list] + [dict(d, source="rgb") for d in rgb_list]
        return _nms_dict_dets(pooled, iou_thr=0.50)

    if method == "C_agree_iou_strict":
        matched, _, _ = match_cross_modal_detections(th_list, rgb_list, iou_thr=iou_match, max_center_dist_px=None)
        out = []
        for i, j, iou, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            box = _weighted_box_merge(th_list[i]["box"], rgb_list[j]["box"], pt, pr)
            out.append({"box": box, "confidence": math.sqrt(max(pt * pr, 0.0)), "source": "both", "match_iou": iou})
        return _nms_dict_dets(out, iou_thr=0.50)

    if method == "C_agree_ctr_strict":
        matched, _, _ = match_cross_modal_detections(th_list, rgb_list, iou_thr=0.15, max_center_dist_px=center_tol_px)
        out = []
        for i, j, iou, dist in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            box = _weighted_box_merge(th_list[i]["box"], rgb_list[j]["box"], pt, pr)
            out.append({"box": box, "confidence": math.sqrt(max(pt * pr, 0.0)), "source": "both", "match_iou": iou, "match_dist": dist})
        return _nms_dict_dets(out, iou_thr=0.50)

    use_align_tol = method in ("E_wbf_align_tol", "F_th_primary_rgb_rescue", "F_th_primary_rgb_veto", "G_deployable_adaptive")
    matched, un_th, un_rgb = match_cross_modal_detections(
        th_list,
        rgb_list,
        iou_thr=0.15 if use_align_tol else iou_match,
        max_center_dist_px=center_tol_px if use_align_tol else None,
    )

    # Compute deployable label-free adaptive thermal weight for Method G
    eff_w_th = float(w_th)
    if method == "G_deployable_adaptive":
        cues = image_cues or {}
        th_contrast = float(cues.get("thermal_contrast_iqr", 0.15))
        rgb_edge = float(cues.get("rgb_edge_energy", 0.05))
        n_agree = len(matched)
        # Observable physical rule: higher thermal contrast -> rely more on thermal;
        # stronger RGB texture + cross-modal agreement -> increase RGB contribution modestly
        base_w = 0.80 if th_contrast >= 0.12 else 0.65
        if rgb_edge >= 0.06 and n_agree >= 1:
            base_w -= 0.10
        eff_w_th = float(np.clip(base_w, 0.55, 0.90))
    elif method == "D_weighted_rgb_primary":
        eff_w_th = 0.25
    elif method == "D_mean":
        eff_w_th = 0.50

    out: list[dict[str, Any]] = []

    if method in ("D_max", "D_mean", "D_weighted_th_primary", "D_weighted_rgb_primary", "D_prob_noisy_or"):
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            # Keep higher-confidence modality box for pure score-fusion Method D
            box = list(th_list[i]["box"]) if pt >= pr else list(rgb_list[j]["box"])
            if method == "D_max":
                sc = max(pt, pr)
            elif method == "D_prob_noisy_or":
                sc = 1.0 - (1.0 - pt) * (1.0 - pr)
            else:
                sc = eff_w_th * pt + (1.0 - eff_w_th) * pr
            out.append({"box": box, "confidence": float(np.clip(sc, 0.0, 1.0)), "source": "both"})
        for i in un_th:
            pt = float(th_list[i]["confidence"])
            sc = pt if method in ("D_max", "D_prob_noisy_or") else eff_w_th * pt
            out.append({"box": list(th_list[i]["box"]), "confidence": float(np.clip(sc, 0.0, 1.0)), "source": "thermal"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            sc = pr if method in ("D_max", "D_prob_noisy_or") else (1.0 - eff_w_th) * pr
            out.append({"box": list(rgb_list[j]["box"]), "confidence": float(np.clip(sc, 0.0, 1.0)), "source": "rgb"})
        return _nms_dict_dets(out, iou_thr=0.50)

    if method in ("E_wbf_conf", "E_wbf_loc_rel", "E_wbf_align_tol"):
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            if method == "E_wbf_loc_rel":
                box = _weighted_box_merge(th_list[i]["box"], rgb_list[j]["box"], loc_rel_th * max(pt, 1e-4), (1.0 - loc_rel_th) * max(pr, 1e-4))
            else:
                box = _weighted_box_merge(th_list[i]["box"], rgb_list[j]["box"], max(pt, 1e-4), max(pr, 1e-4))
            # Boost matched pairs via weighted noisy-OR capped at 1.0
            sc = 1.0 - (1.0 - eff_w_th * pt) * (1.0 - (1.0 - eff_w_th) * pr)
            # Ensure matched box never scores below thermal-primary weighted score
            sc = max(sc, eff_w_th * pt + (1.0 - eff_w_th) * pr)
            out.append({"box": box, "confidence": float(np.clip(sc, 0.0, 1.0)), "source": "both"})
        for i in un_th:
            pt = float(th_list[i]["confidence"])
            out.append({"box": list(th_list[i]["box"]), "confidence": float(np.clip(eff_w_th * pt, 0.0, 1.0)), "source": "thermal"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            out.append({"box": list(rgb_list[j]["box"]), "confidence": float(np.clip((1.0 - eff_w_th) * pr, 0.0, 1.0)), "source": "rgb"})
        return _nms_dict_dets(out, iou_thr=0.50)

    if method in ("F_th_primary_rgb_rescue", "F_th_primary_rgb_veto", "G_deployable_adaptive"):
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            # Thermal-anchored localization with mild RGB refinement weighted by reliability
            box = _weighted_box_merge(
                th_list[i]["box"],
                rgb_list[j]["box"],
                loc_rel_th * max(pt, 1e-4),
                (1.0 - loc_rel_th) * max(pr, 1e-4),
            )
            # Monotone boost when RGB agrees
            sc = float(np.clip(pt + (1.0 - eff_w_th) * (1.0 - pt) * pr, 0.0, 1.0))
            out.append({"box": box, "confidence": sc, "source": "both"})
        for i in un_th:
            pt = float(th_list[i]["confidence"])
            if method == "F_th_primary_rgb_veto" and pt < veto_high_th_protect:
                sc = float(np.clip(pt * (1.0 - veto_penalty), 0.0, 1.0))
            else:
                # Preserve unmatched thermal detection intact
                sc = pt
            out.append({"box": list(th_list[i]["box"]), "confidence": sc, "source": "thermal"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            if pr >= rgb_rescue_floor:
                # Calibrated RGB rescue scaled conservatively below strong thermal agreement
                sc = float(np.clip((1.0 - eff_w_th) * pr + 0.5 * eff_w_th * pr, 0.0, 1.0))
                out.append({"box": list(rgb_list[j]["box"]), "confidence": sc, "source": "rgb_rescue"})
        return _nms_dict_dets(out, iou_thr=0.50)

    raise ValueError(f"Unknown MR-07 fusion method: {method}")


# ---------------------------------------------------------------------------
# 4. Atomic Feasibility-Aware Calibration (Canonical <= 0.425 FP/image)
# ---------------------------------------------------------------------------


def select_atomic_threshold_at_fp_budget(
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    gts_by_img: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_image_ids: Sequence[str],
    *,
    fp_budget: float = 0.425,
    iou_threshold: float = 0.25,
) -> dict[str, Any]:
    """Exact atomic threshold selection on calibration images only (zero silent fallback).

    Sweeps every unique prediction score plus ``1.01`` (zero-detection endpoint) and
    selects the threshold maximizing ``Recall@iou_threshold`` subject to
    ``FP/image <= fp_budget`` (breaking ties by lower FP/image, then higher threshold).
    Explicitly reports ``feasible=True/False``.
    """

    n_img = max(len(cal_image_ids), 1)
    scores_set: set[float] = {1.01}
    gt_list_all: list[EvaluationGroundTruth] = []
    pred_map_ev: dict[str, list[EvaluationPrediction]] = {}
    for img_id in cal_image_ids:
        gts = list(gts_by_img.get(img_id, []))
        gt_list_all.extend(gts)
        ev_p = [EvaluationPrediction(img_id, list(d["box"]), float(d["confidence"])) for d in preds_by_img.get(img_id, [])]
        pred_map_ev[img_id] = ev_p
        for p in ev_p:
            scores_set.add(round(float(p.confidence), 6))

    tot_gt = len(gt_list_all)
    # Match once on full ranked predictions? No — threshold filtering can change greedy matching
    # if lower-confidence boxes aren't present, wait: greedy sorts descending by confidence, so
    # filtering confidence >= thr is an EXACT prefix of sorted predictions! That makes atomic sweep O(N)!
    scored_outcomes: list[tuple[float, int, int]] = []  # (score, is_tp, is_fp)
    for img_id in cal_image_ids:
        matches = _match_predictions_at_iou(gts_by_img.get(img_id, []), pred_map_ev[img_id], iou_threshold)
        for pred, mgt, _ in matches:
            scored_outcomes.append((float(pred.confidence), 1 if mgt is not None else 0, 0 if mgt is not None else 1))
    scored_outcomes.sort(key=lambda x: x[0], reverse=True)

    # Prefix scan at every unique score boundary (descending)
    best_feasible: tuple[float, float, float, int, int] | None = None  # (recall, -fp_per_img, thr, tp, fp)
    tp_cum = 0
    fp_cum = 0
    idx = 0
    m_len = len(scored_outcomes)
    # Endpoint thr=1.01 (0 detections -> always feasible with 0 FP)
    best_feasible = (0.0, 0.0, 1.01, 0, 0)

    while idx < m_len:
        cur_s = scored_outcomes[idx][0]
        while idx < m_len and scored_outcomes[idx][0] >= cur_s - 1e-12:
            tp_cum += scored_outcomes[idx][1]
            fp_cum += scored_outcomes[idx][2]
            idx += 1
        fp_per_img = fp_cum / n_img
        rec = (tp_cum / tot_gt) if tot_gt > 0 else 0.0
        if fp_per_img <= fp_budget + 1e-9:
            cand = (rec, -fp_per_img, cur_s, tp_cum, fp_cum)
            if cand > best_feasible:
                best_feasible = cand

    rec, neg_fp, thr, tp, fp = best_feasible
    return {
        "threshold": round(float(thr), 6),
        "cal_recall": round(float(rec), 6),
        "cal_fp_per_img": round(float(-neg_fp), 6),
        "cal_tp": int(tp),
        "cal_fp": int(fp),
        "cal_total_gt": int(tot_gt),
        "feasible": True,
        "selected_nonempty": bool(thr <= 1.0),
    }


# ---------------------------------------------------------------------------
# 5. Per-Person Modality Complementarity & Error Decomposition (Section 9)
# ---------------------------------------------------------------------------


def analyze_modality_complementarity(
    rgb_preds_op: Mapping[str, Sequence[dict[str, Any]]],
    th_preds_op: Mapping[str, Sequence[dict[str, Any]]],
    fused_preds_op: Mapping[str, Sequence[dict[str, Any]]],
    gts_by_img: Mapping[str, Sequence[EvaluationGroundTruth]],
    image_ids: Sequence[str],
    *,
    iou_threshold: float = 0.25,
) -> dict[str, Any]:
    """Quantify exact per-person paired complementarity, rescues, losses, FPs, and localization shifts."""

    both = rgb_only = th_only = missed_both = 0
    rescued_by_rgb = rescued_by_th = lost_after_fusion = 0
    rgb_fp_cnt = th_fp_cnt = fused_fp_cnt = 0
    fp_removed_vs_union = 0
    loc_improved = loc_degraded = loc_unchanged = 0
    iou_deltas_on_shared: list[float] = []
    tot_gt = 0

    for img_id in image_ids:
        gts = list(gts_by_img.get(img_id, []))
        tot_gt += len(gts)

        def _match_map(dets: Sequence[dict[str, Any]]) -> tuple[dict[int, float], int]:
            ev_p = [EvaluationPrediction(img_id, list(d["box"]), float(d["confidence"])) for d in dets]
            ms = _match_predictions_at_iou(gts, ev_p, iou_threshold)
            hit_iou: dict[int, float] = {}
            fp_c = 0
            for _, mgt, iou in ms:
                if mgt is not None:
                    hit_iou[int(mgt.annotation_id)] = float(iou)
                else:
                    fp_c += 1
            return hit_iou, fp_c

        r_hits, r_fp = _match_map(rgb_preds_op.get(img_id, []))
        t_hits, t_fp = _match_map(th_preds_op.get(img_id, []))
        f_hits, f_fp = _match_map(fused_preds_op.get(img_id, []))
        rgb_fp_cnt += r_fp
        th_fp_cnt += t_fp
        fused_fp_cnt += f_fp
        fp_removed_vs_union += max((r_fp + t_fp) - f_fp, 0)

        for gt in gts:
            aid = int(gt.annotation_id)
            hr = aid in r_hits
            ht = aid in t_hits
            hf = aid in f_hits
            if hr and ht:
                both += 1
            elif hr and not ht:
                rgb_only += 1
                if hf:
                    rescued_by_rgb += 1
            elif ht and not hr:
                th_only += 1
                if hf:
                    rescued_by_th += 1
            else:
                missed_both += 1

            if (hr or ht) and not hf:
                lost_after_fusion += 1

            # Localization change vs best unimodal hit (thermal if hit, else rgb)
            if ht and hf:
                delta = f_hits[aid] - t_hits[aid]
                iou_deltas_on_shared.append(delta)
                if delta > 0.02:
                    loc_improved += 1
                elif delta < -0.02:
                    loc_degraded += 1
                else:
                    loc_unchanged += 1

    n_img = max(len(image_ids), 1)
    return {
        "total_gt": int(tot_gt),
        "num_images": len(image_ids),
        "detected_both": int(both),
        "detected_rgb_only": int(rgb_only),
        "detected_thermal_only": int(th_only),
        "missed_both": int(missed_both),
        "thermal_misses_rescued_by_rgb_in_fusion": int(rescued_by_rgb),
        "rgb_misses_rescued_by_thermal_in_fusion": int(rescued_by_th),
        "unimodal_tp_lost_after_fusion": int(lost_after_fusion),
        "rgb_fp_total": int(rgb_fp_cnt),
        "thermal_fp_total": int(th_fp_cnt),
        "fused_fp_total": int(fused_fp_cnt),
        "fp_delta_vs_thermal": int(fused_fp_cnt - th_fp_cnt),
        "fp_removed_vs_union": int(fp_removed_vs_union),
        "rgb_fp_per_img": round(rgb_fp_cnt / n_img, 4),
        "thermal_fp_per_img": round(th_fp_cnt / n_img, 4),
        "fused_fp_per_img": round(fused_fp_cnt / n_img, 4),
        "loc_improved_gt_0p02": int(loc_improved),
        "loc_degraded_gt_0p02": int(loc_degraded),
        "loc_unchanged": int(loc_unchanged),
        "mean_iou_delta_vs_thermal_tp": round(float(np.mean(iou_deltas_on_shared)), 4) if iou_deltas_on_shared else 0.0,
    }


def paired_scene_bootstrap_ci(
    scene_deltas: Mapping[str, float],
    *,
    n_boot: int = 5000,
    seed: int = 20261213,
) -> dict[str, float]:
    """Paired scene-level bootstrap mean and 95% confidence interval."""

    vals = np.asarray(list(scene_deltas.values()), dtype=np.float64)
    if vals.size == 0:
        return {"mean_delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_scenes": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    return {
        "mean_delta": round(float(np.mean(vals)), 5),
        "ci_lo": round(float(np.percentile(means, 2.5)), 5),
        "ci_hi": round(float(np.percentile(means, 97.5)), 5),
        "n_scenes": int(vals.size),
    }


def compute_observable_image_cues(rgb_arr: np.ndarray, th_arr: np.ndarray) -> dict[str, float]:
    """Compute strictly label-free observable image-quality cues for Method G."""

    th = np.asarray(th_arr, dtype=np.float32)
    if th.ndim == 3:
        th = th.mean(axis=2)
    if th.max() > 1.5:
        th = th / 255.0
    rgb = np.asarray(rgb_arr, dtype=np.float32)
    if rgb.ndim == 3:
        rgb_g = rgb.mean(axis=2)
    else:
        rgb_g = rgb
    if rgb_g.max() > 1.5:
        rgb_g = rgb_g / 255.0

    q25, q75, q99 = np.percentile(th, [25, 75, 99])
    gx = np.abs(np.diff(rgb_g, axis=1))
    gy = np.abs(np.diff(rgb_g, axis=0))
    edge_energy = 0.5 * (float(np.mean(gx)) + float(np.mean(gy)))
    return {
        "thermal_contrast_iqr": round(float(q75 - q25), 5),
        "thermal_peak_excess": round(float(q99 - q75), 5),
        "rgb_edge_energy": round(edge_energy, 5),
        "rgb_brightness": round(float(np.mean(rgb_g)), 5),
    }


# ---------------------------------------------------------------------------
# 6. MR-28 Candidate Multi-View + Multi-Modal Pipeline Specs (Section 11)
# ---------------------------------------------------------------------------


def build_mr28_candidate_pipeline_rows(best_mr07_summary: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Structured MR-28 candidate pipeline design specifications (prepared, NOT executed)."""

    rec = best_mr07_summary or {}
    best_method = str(rec.get("best_fusion_method", "F_th_primary_rgb_rescue"))
    best_pair = str(rec.get("best_model_pair", "rgb_lora_full_mvr + dino_unet_pseudo_16c7"))
    return [
        {
            "pipeline_id": "MR28_P1_per_view_mm_then_mr25_mv",
            "processing_order": "Per-viewpoint RGB+Thermal fusion (MR-07) -> Exact Canonical MR-25 geometric multi-view fusion",
            "preserves_canonical_mr25": True,
            "reused_mr07_components": f"{best_method}; independent Platt score calibration; H_{{th->rgb}} 4-corner transform",
            "recommended_model_pairs": f"Heterogeneous: {best_pair}; Symmetric: rgb_lora+thermal_lora, rgb_frozen+thermal_frozen, rgb_yolo+thermal_yolo",
            "expected_strengths": "Drops directly into unmodified MR-25 F_mv_consensus (N=16, R=5.5, scale=0.65); suppresses single-view false positives before multi-view voting",
            "key_risks_and_caveats": "Raw single-view RGB is heavily camouflage-occluded (MR-27A/MR-07); must preserve unmatched thermal detections so canopy views are not dropped before multi-view fusion",
            "execution_status": "PREPARED_NOT_EXECUTED",
        },
        {
            "pipeline_id": "MR28_P2_independent_mv_then_mm_decision",
            "processing_order": "Independent MR-25 Multi-View RGB (or AOS RGB Integral) + Exact Canonical MR-25 Multi-View Thermal -> Cross-modal late decision fusion",
            "preserves_canonical_mr25": True,
            "reused_mr07_components": "Method D/E/F cross-modal decision fusion; independent LOSO score calibration; alignment-tolerant matching",
            "recommended_model_pairs": f"Best heterogeneous: MV/Integral RGB LoRA Full-MVR + Exact MR-25 Thermal DinoUNet Pseudo 16C.7; Symmetric MVR/YOLO pairs",
            "expected_strengths": "Decouples optical occlusion removal per modality first (leveraging MR-27A/MR-07 finding that multi-view/integral RGB restores RGB DINOv3 sensitivity 4-5x) while keeping Exact Canonical MR-25 thermal untouched",
            "key_risks_and_caveats": "Higher inference compute (N=16 RGB + N=16 Thermal) unless paired with pre-integrated RGB or sliding-window streaming; thermal MR-25 already sits at 0.9750 LOSO R25 / 0.000 empty FP",
            "execution_status": "PREPARED_NOT_EXECUTED",
        },
        {
            "pipeline_id": "MR28_P3_joint_mv_mm_geometric_pool",
            "processing_order": "Project all N=16 calibrated RGB and N=16 calibrated Thermal source-view detections into shared reference frame -> Joint modality-weighted geometric consensus",
            "preserves_canonical_mr25": True,
            "reused_mr07_components": "Exact K_rect + COLMAP world poses (0.000m / 0.8896deg rig); independent modality calibrators; thermal-primary rescue weights",
            "recommended_model_pairs": "Thermal DinoUNet Pseudo 16C.7 + RGB LoRA/Frozen Full-MVR; Symmetric LoRA/Frozen Full-MVR",
            "expected_strengths": "Single unified geometric voting pool counting distinct physical drone viewpoints (never double-counting co-located RGB+T from the same drone position as 2 independent viewpoints)",
            "key_risks_and_caveats": "Must enforce viewpoint-ID deduplication across co-located RGB+T frames so baseline-diversity weighting is not inflated; raw single-view RGB noise requires conservative RGB weight",
            "execution_status": "PREPARED_NOT_EXECUTED",
        },
    ]
