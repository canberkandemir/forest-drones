"""MR-24: Historical Search-and-Rescue (SAR) Saved-Prediction Audit & Re-evaluation.

Provides strict protected-test split guards, saved-prediction provenance and
truncation auditing, historical AP50/AP75 reproduction verification, SAR
IoU25/50/75 + FROC + visibility-specific evaluation (reusing
``forestpersons.evaluation``), geometric localization error decomposition, and
paired folder/scene bootstrap statistical comparisons.

Strictly read-only with respect to models and datasets: performs zero training,
zero inference, and refuses any protected TEST partition.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    DEFAULT_RECALL_THRESHOLDS,
    SAR_FP_BUDGETS,
    SAR_IOU_THRESHOLDS,
    EvaluationGroundTruth,
    EvaluationPrediction,
    _box_center_and_area,
    _evaluate_at_iou,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
    safe_div,
)
from forestpersons.statistical_validation import (
    froc_operating_point,
    match_ranked_outcomes,
    paired_folder_samples,
    percentile_interval,
    weighted_ap,
)

PROTECTED_TEST_TOKENS: tuple[str, ...] = (
    "test1376",
    "test900",
    "protected_test",
    "official_test",
    "test_predictions",
    "airesq",
    "/test/",
    "annotations/test.json",
    "saraos_thermal/aos/test",
    "saraos/test",
)


def assert_mr24_split_allowed(split_or_path: str | Path) -> None:
    """Hard split guard blocking protected TEST partitions from MR-24 re-evaluation."""

    text = str(split_or_path).replace("\\", "/").lower()
    for token in PROTECTED_TEST_TOKENS:
        if token in text:
            raise ValueError(
                f"MR-24 protected-TEST guard blocked access to '{split_or_path}' "
                f"(matched forbidden token '{token}'). Cite historical TEST results "
                "read-only without recomputing them."
            )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coco_xywh_to_xyxy(bbox: list[float] | tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox]
    return (x, y, x + max(0.0, w), y + max(0.0, h))


def load_coco_predictions(
    path: Path,
    allowed_image_ids: set[int | str] | None = None,
) -> list[EvaluationPrediction]:
    """Load saved COCO-format prediction JSON (`bbox` xywh or xyxy) safely."""

    assert_mr24_split_allowed(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "predictions" in raw:
            raw = raw["predictions"]
        elif "annotations" in raw:
            raw = raw["annotations"]
        else:
            raise ValueError(f"Unsupported dict prediction schema in {path}: keys={list(raw.keys())[:8]}")
    preds: list[EvaluationPrediction] = []
    for item in raw:
        img_id = item["image_id"]
        if allowed_image_ids is not None and img_id not in allowed_image_ids:
            # Handle int/str image_id coercion gracefully when sets use int or str
            if isinstance(img_id, str) and img_id.isdigit() and int(img_id) in allowed_image_ids:
                img_id = int(img_id)
            elif isinstance(img_id, int) and str(img_id) in allowed_image_ids:
                img_id = str(img_id)
            else:
                continue
        score = float(item.get("score", item.get("confidence", 0.0)))
        if "bbox" in item:
            box = coco_xywh_to_xyxy(item["bbox"])
        elif "box" in item:
            b = item["box"]
            box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        else:
            raise ValueError(f"Prediction missing bbox/box key in {path}")
        preds.append(EvaluationPrediction(image_id=img_id, box=box, confidence=score))
    return preds


def audit_prediction_file(
    path: Path,
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    *,
    locked_threshold: float,
    provenance_stage: str = "post_nms_ranked",
) -> dict[str, Any]:
    """Audit prediction integrity, confidence floor, top-k density, and ranked completeness."""

    assert_mr24_split_allowed(path)
    n_images = max(len(image_ids), 1)
    by_img: dict[int | str, int] = defaultdict(int)
    scores: list[float] = []
    invalid_boxes = 0
    for p in predictions:
        by_img[p.image_id] += 1
        scores.append(float(p.confidence))
        x1, y1, x2, y2 = p.box
        if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)) or x2 <= x1 or y2 <= y1:
            invalid_boxes += 1

    min_score = float(min(scores)) if scores else float("nan")
    max_score = float(max(scores)) if scores else float("nan")
    med_score = float(np.median(scores)) if scores else float("nan")
    max_per_img = int(max(by_img.values())) if by_img else 0
    mean_per_img = float(len(predictions) / n_images)
    imgs_with_preds = len(by_img)

    # Determine whether ranked AP / full FROC are valid or truncated at the operating threshold
    # If provenance explicitly marks threshold_filtered OR min_score >= locked_threshold - 1e-3 (and locked_threshold > 0.15)
    is_threshold_filtered = (
        provenance_stage == "threshold_filtered"
        or (
            bool(scores)
            and locked_threshold > 0.15
            and min_score >= locked_threshold - 1e-3
            and mean_per_img < 3.0
        )
    )
    ranked_metrics_valid = (not is_threshold_filtered) and len(predictions) > 0
    truncation_status = "threshold_filtered_truncated" if is_threshold_filtered else provenance_stage

    return {
        "sha256": file_sha256(path),
        "n_predictions": int(len(predictions)),
        "images_total": int(len(image_ids)),
        "images_with_predictions": int(imgs_with_preds),
        "mean_preds_per_image": round(mean_per_img, 3),
        "max_preds_per_image": int(max_per_img),
        "min_score": round(min_score, 6) if math.isfinite(min_score) else None,
        "median_score": round(med_score, 6) if math.isfinite(med_score) else None,
        "max_score": round(max_score, 6) if math.isfinite(max_score) else None,
        "invalid_boxes": int(invalid_boxes),
        "locked_threshold": float(locked_threshold),
        "truncation_status": truncation_status,
        "ranked_metrics_valid": bool(ranked_metrics_valid),
    }


def verify_historical_reproduction(
    observed: dict[str, float],
    expected: dict[str, float],
    *,
    tolerance: float = 2e-3,
) -> dict[str, Any]:
    """Verify freshly computed AP/AP50/AP75/Recall/FP match historical records before accepting AP25."""

    diffs: dict[str, dict[str, float | bool]] = {}
    all_ok = True
    for key, exp_val in expected.items():
        if exp_val is None or key not in observed or observed[key] is None:
            continue
        obs_val = float(observed[key])
        err = abs(obs_val - float(exp_val))
        ok = err <= tolerance
        if not ok:
            all_ok = False
        diffs[key] = {
            "expected": float(exp_val),
            "observed": obs_val,
            "abs_diff": float(err),
            "passed": bool(ok),
        }
    return {
        "passed": bool(all_ok),
        "tolerance": float(tolerance),
        "checks": diffs,
    }


def select_calibration_threshold_at_iou(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    *,
    iou_threshold: float,
    fp_budget: float,
    max_det: int = 100,
) -> dict[str, Any]:
    """Select the highest-recall calibration-only threshold satisfying FP/image <= fp_budget at iou_threshold."""

    gt_by_img: dict[int | str, list[EvaluationGroundTruth]] = defaultdict(list)
    pred_by_img: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for g in ground_truth:
        gt_by_img[g.image_id].append(g)
    for p in predictions:
        pred_by_img[p.image_id].append(p)

    n_images = max(len(image_ids), 1)
    total_gt = sum(len(gt_by_img.get(iid, [])) for iid in image_ids)
    scored: list[tuple[float, int, int]] = []
    for iid in image_ids:
        ig = gt_by_img.get(iid, [])
        ip = sorted(pred_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)[:max_det]
        for pred, matched_gt, _ in _match_predictions_at_iou(ig, ip, float(iou_threshold)):
            scored.append((float(pred.confidence), 1 if matched_gt is not None else 0, 0 if matched_gt is not None else 1))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_thr = 1.0
    best_rec = 0.0
    best_fp = 0.0
    tp_cum = 0
    fp_cum = 0
    i = 0
    n = len(scored)
    while i < n:
        conf = scored[i][0]
        while i < n and scored[i][0] == conf:
            tp_cum += scored[i][1]
            fp_cum += scored[i][2]
            i += 1
        fp_img = fp_cum / float(n_images)
        rec = safe_div(tp_cum, total_gt)
        if fp_img <= float(fp_budget) + 1e-12:
            if rec > best_rec + 1e-12 or (abs(rec - best_rec) <= 1e-12 and conf > best_thr):
                best_thr = float(conf)
                best_rec = float(rec)
                best_fp = float(fp_img)
    return {
        "iou_threshold": float(iou_threshold),
        "fp_budget": float(fp_budget),
        "selected_threshold": float(best_thr),
        "cal_recall": float(best_rec),
        "cal_fp_per_image": float(best_fp),
    }


def evaluate_visibility_and_size_sar(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    *,
    confidence_threshold: float,
    max_det: int = 100,
    compute_ranked_vis_ap: bool = True,
) -> dict[str, Any]:
    """Compute visibility-stratified AP25/AP50 and Recall@IoU25/50/75 plus COCO-small recall."""

    gt_by_img: dict[int | str, list[EvaluationGroundTruth]] = defaultdict(list)
    pred_by_img: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for g in ground_truth:
        gt_by_img[g.image_id].append(g)
    for p in predictions:
        pred_by_img[p.image_id].append(p)

    vis_levels = sorted({int(g.visibility_level) for g in ground_truth if g.visibility_level is not None and int(g.visibility_level) > 0})
    vis_summary: dict[str, dict[str, Any]] = {}
    small_stats: dict[str, dict[str, Any]] = {}

    for thr in SAR_IOU_THRESHOLDS:
        tag = f"iou{int(round(thr * 100))}"
        vis_tp: dict[int, int] = defaultdict(int)
        vis_gt: dict[int, int] = defaultdict(int)
        sm_tp = 0
        sm_gt = 0
        non_sm_tp = 0
        non_sm_gt = 0
        for iid in image_ids:
            ig = gt_by_img.get(iid, [])
            for g in ig:
                if g.visibility_level is not None and int(g.visibility_level) > 0:
                    vis_gt[int(g.visibility_level)] += 1
                _, _, g_area, _ = _box_center_and_area(g.box)
                if g_area < 1024.0:
                    sm_gt += 1
                else:
                    non_sm_gt += 1
            ip = sorted(
                [p for p in pred_by_img.get(iid, []) if p.confidence >= confidence_threshold],
                key=lambda x: x.confidence,
                reverse=True,
            )[:max_det]
            for _, matched_gt, _ in _match_predictions_at_iou(ig, ip, float(thr)):
                if matched_gt is not None:
                    if matched_gt.visibility_level is not None and int(matched_gt.visibility_level) > 0:
                        vis_tp[int(matched_gt.visibility_level)] += 1
                    _, _, g_area, _ = _box_center_and_area(matched_gt.box)
                    if g_area < 1024.0:
                        sm_tp += 1
                    else:
                        non_sm_tp += 1
        for v in vis_levels:
            vk = str(v)
            vis_summary.setdefault(vk, {"gt": int(vis_gt[v])})
            vis_summary[vk][f"tp_{tag}"] = int(vis_tp[v])
            vis_summary[vk][f"recall_{tag}"] = float(safe_div(vis_tp[v], vis_gt[v]))
        small_stats[tag] = {
            "small_gt": int(sm_gt),
            "small_tp": int(sm_tp),
            "small_recall": float(safe_div(sm_tp, sm_gt)) if sm_gt > 0 else None,
            "non_small_gt": int(non_sm_gt),
            "non_small_tp": int(non_sm_tp),
            "non_small_recall": float(safe_div(non_sm_tp, non_sm_gt)) if non_sm_gt > 0 else None,
        }

    # Visibility-conditioned AP25 & AP50 (ignore predictions matched to other visibility strata)
    if compute_ranked_vis_ap and vis_levels:
        for v in vis_levels:
            vk = str(v)
            for thr in (0.25, 0.50):
                tag = f"AP{int(round(thr * 100))}"
                # Standard visibility-filtered AP: match against all GTs at thr;
                # predictions matching a GT of visibility != v are ignored (not counted as FP for stratum v).
                gt_count = sum(1 for iid in image_ids for g in gt_by_img.get(iid, []) if g.visibility_level == v)
                if gt_count == 0:
                    vis_summary[vk][tag] = None
                    continue
                scored: list[tuple[float, int, int]] = []
                for iid in image_ids:
                    ig = gt_by_img.get(iid, [])
                    ip = sorted(pred_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)[:max_det]
                    for pred, matched_gt, _ in _match_predictions_at_iou(ig, ip, float(thr)):
                        if matched_gt is not None:
                            if matched_gt.visibility_level == v:
                                scored.append((float(pred.confidence), 1, 0))
                            # Else: valid person of another visibility level -> ignore
                        else:
                            scored.append((float(pred.confidence), 0, 1))
                scored.sort(key=lambda x: x[0], reverse=True)
                if not scored:
                    vis_summary[vk][tag] = 0.0
                    continue
                tps = np.cumsum([s[1] for s in scored], dtype=np.float64)
                fps = np.cumsum([s[2] for s in scored], dtype=np.float64)
                recalls = tps / float(gt_count)
                precisions = tps / np.maximum(tps + fps, 1e-12)
                # 101-point COCO interpolation
                ap_vals = []
                for r_thr in DEFAULT_RECALL_THRESHOLDS:
                    mask = recalls >= r_thr
                    ap_vals.append(float(np.max(precisions[mask])) if np.any(mask) else 0.0)
                vis_summary[vk][tag] = float(np.mean(ap_vals))

    return {
        "by_visibility": vis_summary,
        "by_size": small_stats,
    }


def evaluate_group_sar(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    group_of: dict[int | str, str],
    *,
    confidence_threshold: float,
    max_det: int = 100,
) -> list[dict[str, Any]]:
    """Compute per-sequence / per-scene / per-folder operating-point SAR metrics."""

    gt_by_img: dict[int | str, list[EvaluationGroundTruth]] = defaultdict(list)
    pred_by_img: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for g in ground_truth:
        gt_by_img[g.image_id].append(g)
    for p in predictions:
        pred_by_img[p.image_id].append(p)

    groups: dict[str, list[int | str]] = defaultdict(list)
    for iid in image_ids:
        groups[str(group_of.get(iid, "unknown"))].append(iid)

    rows: list[dict[str, Any]] = []
    for gname in sorted(groups):
        gids = groups[gname]
        n_img = len(gids)
        n_gt = sum(len(gt_by_img.get(iid, [])) for iid in gids)
        row: dict[str, Any] = {"group": gname, "images": int(n_img), "gt": int(n_gt)}
        for thr in SAR_IOU_THRESHOLDS:
            tag = int(round(thr * 100))
            tp = 0
            fp = 0
            for iid in gids:
                ig = gt_by_img.get(iid, [])
                ip = sorted(
                    [p for p in pred_by_img.get(iid, []) if p.confidence >= confidence_threshold],
                    key=lambda x: x.confidence,
                    reverse=True,
                )[:max_det]
                for _, mgt, _ in _match_predictions_at_iou(ig, ip, float(thr)):
                    if mgt is not None:
                        tp += 1
                    else:
                        fp += 1
            row[f"tp{tag}"] = int(tp)
            row[f"fp{tag}"] = int(fp)
            row[f"R{tag}"] = float(safe_div(tp, n_gt)) if n_gt > 0 else None
            row[f"FP{tag}_img"] = float(safe_div(fp, n_img))
        rows.append(row)
    return rows


def decompose_localization_errors(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    *,
    confidence_threshold: float,
    max_det: int = 100,
) -> dict[str, Any]:
    """Detailed MR-24 Section 6 localization error taxonomy and IoU50->IoU25 person recovery.

    Distinguishes:
    - Operating-point GT outcomes: strict IoU>=0.75, moderate 0.50<=IoU<0.75,
      approximate-only 0.25<=IoU<0.50 (recovered unique people at IoU25),
      weak overlap 0.10<=IoU<0.25, and completely missed (<0.10).
    - Geometric failure causes among approximate-only (0.25<=IoU<0.50) and
      weak-overlap (0.10<=IoU<0.25) detections: oversized box (area_ratio > 1.5),
      undersized box (area_ratio < 0.67), center displacement (norm err > 0.20),
      or aspect/boundary mismatch.
    - Operating-point FP breakdown at IoU50 and IoU25: localization error
      (0.25<=IoU<0.50), weak overlap (0.10<=IoU<0.25), duplicate detection,
      and pure background FP (<0.10).
    - Candidate-level (all saved post-NMS predictions vs operating threshold)
      loss breakdown quantifying how many missed GTs actually had a saved
      candidate at IoU>=0.25 or >=0.50 dropped by confidence ranking/thresholding.
    """

    gt_by_img: dict[int | str, list[EvaluationGroundTruth]] = defaultdict(list)
    pred_by_img: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for g in ground_truth:
        gt_by_img[g.image_id].append(g)
    for p in predictions:
        pred_by_img[p.image_id].append(p)

    total_gt = sum(len(gt_by_img.get(iid, [])) for iid in image_ids)
    n_images = max(len(image_ids), 1)

    # GT-centric accounting
    gt_counts = {
        "total_gt": int(total_gt),
        "op_tp_iou75": 0,
        "op_tp_iou50_75": 0,
        "op_approx_iou25_50": 0,
        "op_weak_iou10_25": 0,
        "op_missed_lt10": 0,
        # Exact one-to-one unique person counts
        "op_unique_tp_iou50": 0,
        "op_unique_tp_iou25": 0,
        "recovered_unique_persons_iou50_to_iou25": 0,
        # Candidate-level losses (from all saved predictions)
        "saved_cand_iou50_missed_at_op": 0,
        "saved_cand_iou25_missed_at_op": 0,
        "no_saved_cand_iou25": 0,
    }
    recovered_by_vis: dict[str, int] = defaultdict(int)
    recovered_small = 0
    recovered_non_small = 0

    # Geometric error breakdown on approximate-only (0.25<=IoU<0.50) matched predictions
    geom_approx = {
        "n_approx": 0,
        "oversized_gt_1_5x": 0,
        "undersized_lt_0_67x": 0,
        "center_shifted_norm_gt_0_20": 0,
        "shape_or_edge_only": 0,
        "center_err_px_median": None,
        "area_ratio_median": None,
    }
    approx_c_errs: list[float] = []
    approx_a_ratios: list[float] = []

    # Prediction-centric FP breakdown at operating point (strictly at IoU50 and IoU25)
    fp_tax_iou50 = {
        "total_preds": 0,
        "tp_iou50": 0,
        "approx_loc_025_050": 0,
        "weak_loc_010_025": 0,
        "duplicate_iou50": 0,
        "duplicate_iou25": 0,
        "background_lt_010": 0,
    }
    fp_tax_iou25 = {
        "total_preds": 0,
        "tp_iou25": 0,
        "weak_loc_010_025": 0,
        "duplicate_iou25": 0,
        "background_lt_010": 0,
    }

    for iid in image_ids:
        ig = gt_by_img.get(iid, [])
        all_ip = sorted(pred_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
        op_ip = [p for p in all_ip if p.confidence >= confidence_threshold][:max_det]

        # Independent strict one-to-one matching at IoU75, IoU50, IoU25
        m75 = _match_predictions_at_iou(ig, op_ip, 0.75)
        m50 = _match_predictions_at_iou(ig, op_ip, 0.50)
        m25 = _match_predictions_at_iou(ig, op_ip, 0.25)

        gt_id_map = {id(g): idx for idx, g in enumerate(ig)}
        matched75_gt = {gt_id_map[id(mg)] for _, mg, _ in m75 if mg is not None}
        matched50_gt = {gt_id_map[id(mg)] for _, mg, _ in m50 if mg is not None}
        matched25_map: dict[int, tuple[EvaluationPrediction, float]] = {
            gt_id_map[id(mg)]: (pred, iou) for pred, mg, iou in m25 if mg is not None
        }
        matched25_gt = set(matched25_map.keys())

        gt_counts["op_unique_tp_iou50"] += len(matched50_gt)
        gt_counts["op_unique_tp_iou25"] += len(matched25_gt)

        # Prediction-centric FP taxonomy at IoU50
        fp_tax_iou50["total_preds"] += len(op_ip)
        for pred, mgt, _ in m50:
            if mgt is not None:
                fp_tax_iou50["tp_iou50"] += 1
                continue
            best_all_iou = 0.0
            best_all_idx = -1
            for gi, g in enumerate(ig):
                iou_val = box_iou(g.box, pred.box)
                if iou_val > best_all_iou:
                    best_all_iou = iou_val
                    best_all_idx = gi
            if best_all_iou < 0.10:
                fp_tax_iou50["background_lt_010"] += 1
            elif best_all_idx in matched50_gt and best_all_iou >= 0.50:
                fp_tax_iou50["duplicate_iou50"] += 1
            elif best_all_idx in matched50_gt and best_all_iou >= 0.25:
                fp_tax_iou50["duplicate_iou25"] += 1
            elif best_all_iou >= 0.25:
                fp_tax_iou50["approx_loc_025_050"] += 1
            else:
                fp_tax_iou50["weak_loc_010_025"] += 1

        # Prediction-centric FP taxonomy at IoU25
        fp_tax_iou25["total_preds"] += len(op_ip)
        for pred, mgt, _ in m25:
            if mgt is not None:
                fp_tax_iou25["tp_iou25"] += 1
                continue
            best_all_iou = 0.0
            best_all_idx = -1
            for gi, g in enumerate(ig):
                iou_val = box_iou(g.box, pred.box)
                if iou_val > best_all_iou:
                    best_all_iou = iou_val
                    best_all_idx = gi
            if best_all_iou < 0.10:
                fp_tax_iou25["background_lt_010"] += 1
            elif best_all_idx in matched25_gt and best_all_iou >= 0.25:
                fp_tax_iou25["duplicate_iou25"] += 1
            else:
                fp_tax_iou25["weak_loc_010_025"] += 1

        # GT-centric outcome & geometric diagnosis
        for gi, g in enumerate(ig):
            if gi in matched75_gt:
                gt_counts["op_tp_iou75"] += 1
            elif gi in matched50_gt:
                gt_counts["op_tp_iou50_75"] += 1
            elif gi in matched25_gt:
                gt_counts["op_approx_iou25_50"] += 1
                pred, _ = matched25_map[gi]
                if g.visibility_level is not None and int(g.visibility_level) > 0:
                    recovered_by_vis[str(int(g.visibility_level))] += 1
                pcx, pcy, p_area, _ = _box_center_and_area(pred.box)
                gcx, gcy, g_area, g_diag = _box_center_and_area(g.box)
                if g_area < 1024.0:
                    recovered_small += 1
                else:
                    recovered_non_small += 1
                c_err = float(np.hypot(pcx - gcx, pcy - gcy))
                c_norm = c_err / max(g_diag, 1e-6)
                a_rat = p_area / max(g_area, 1e-6)
                approx_c_errs.append(c_err)
                approx_a_ratios.append(a_rat)
                geom_approx["n_approx"] += 1
                flagged = False
                if a_rat > 1.5:
                    geom_approx["oversized_gt_1_5x"] += 1
                    flagged = True
                elif a_rat < (1.0 / 1.5):
                    geom_approx["undersized_lt_0_67x"] += 1
                    flagged = True
                if c_norm > 0.20:
                    geom_approx["center_shifted_norm_gt_0_20"] += 1
                    flagged = True
                if not flagged:
                    geom_approx["shape_or_edge_only"] += 1
            else:
                # Check if any operating prediction had weak overlap [0.10, 0.25)
                best_op_iou = max((box_iou(g.box, p.box) for p in op_ip), default=0.0)
                if best_op_iou >= 0.10:
                    gt_counts["op_weak_iou10_25"] += 1
                else:
                    gt_counts["op_missed_lt10"] += 1

            # Saved-candidate coverage (confidence ranking loss vs absence from saved candidates)
            if gi not in matched50_gt:
                best_saved_iou = max((box_iou(g.box, p.box) for p in all_ip), default=0.0)
                if best_saved_iou >= 0.50:
                    gt_counts["saved_cand_iou50_missed_at_op"] += 1
            if gi not in matched25_gt:
                best_saved_iou = max((box_iou(g.box, p.box) for p in all_ip), default=0.0)
                if best_saved_iou >= 0.25:
                    gt_counts["saved_cand_iou25_missed_at_op"] += 1
                else:
                    gt_counts["no_saved_cand_iou25"] += 1

    gt_counts["recovered_unique_persons_iou50_to_iou25"] = (
        gt_counts["op_unique_tp_iou25"] - gt_counts["op_unique_tp_iou50"]
    )
    if approx_c_errs:
        geom_approx["center_err_px_median"] = round(float(np.median(approx_c_errs)), 3)
        geom_approx["area_ratio_median"] = round(float(np.median(approx_a_ratios)), 4)

    return {
        "n_images": int(n_images),
        "gt_outcomes": gt_counts,
        "recovered_by_visibility": dict(sorted(recovered_by_vis.items(), key=lambda kv: int(kv[0]))),
        "recovered_small_gt": int(recovered_small),
        "recovered_non_small_gt": int(recovered_non_small),
        "approx_iou25_50_geometry": geom_approx,
        "fp_taxonomy_iou50": fp_tax_iou50,
        "fp_taxonomy_iou25": fp_tax_iou25,
    }


def evaluate_mr24_run(
    *,
    run_id: str,
    family: str,
    model_name: str,
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    image_ids: list[int | str],
    locked_threshold: float,
    pred_path: Path,
    provenance_stage: str = "post_nms_ranked",
    historical_expected: dict[str, float] | None = None,
    group_of: dict[int | str, str] | None = None,
    cal_ground_truth: list[EvaluationGroundTruth] | None = None,
    cal_predictions: list[EvaluationPrediction] | None = None,
    cal_image_ids: list[int | str] | None = None,
    latency_ms_img: float | None = None,
    training_budget: str = "",
    max_det: int = 100,
) -> dict[str, Any]:
    """Run complete MR-24 audit + SAR evaluation + localization decomposition for one saved run."""

    assert_mr24_split_allowed(pred_path)
    audit = audit_prediction_file(
        pred_path,
        predictions,
        image_ids,
        locked_threshold=locked_threshold,
        provenance_stage=provenance_stage,
    )
    sar = evaluate_sar_detection_suite(
        ground_truth,
        predictions,
        image_ids,
        confidence_threshold=locked_threshold,
        fp_budgets=SAR_FP_BUDGETS,
        iou_thresholds=SAR_IOU_THRESHOLDS,
        max_det=max_det,
    )
    ranked_ok = audit["ranked_metrics_valid"]
    vis_size = evaluate_visibility_and_size_sar(
        ground_truth,
        predictions,
        image_ids,
        confidence_threshold=locked_threshold,
        max_det=max_det,
        compute_ranked_vis_ap=ranked_ok,
    )
    err_decomp = decompose_localization_errors(
        ground_truth,
        predictions,
        image_ids,
        confidence_threshold=locked_threshold,
        max_det=max_det,
    )
    groups = (
        evaluate_group_sar(
            ground_truth,
            predictions,
            image_ids,
            group_of,
            confidence_threshold=locked_threshold,
            max_det=max_det,
        )
        if group_of is not None
        else []
    )

    observed_hist = {
        "AP": sar["coco_standard"]["AP"],
        "AP50": sar["coco_standard"]["AP50"],
        "AP75": sar["coco_standard"]["AP75"],
        "AR100": sar["coco_standard"]["AR@100"],
        "recall": sar["operating_by_iou"]["iou50"]["recall"],
        "FP_per_image": sar["operating_by_iou"]["iou50"]["fp_per_image"],
    }
    repro = (
        verify_historical_reproduction(observed_hist, historical_expected)
        if historical_expected
        else {"passed": True, "tolerance": 2e-3, "checks": {}}
    )

    # Optional calibration-only IoU25 vs IoU50 SAR threshold selection
    cal_sar_ops: dict[str, Any] = {}
    if cal_ground_truth is not None and cal_predictions is not None and cal_image_ids is not None:
        for budget in (0.425, 0.30):
            bkey = f"fp{int(round(budget * 1000)):03d}"
            for cal_iou in (0.25, 0.50):
                ikey = f"cal_iou{int(round(cal_iou * 100))}"
                sel = select_calibration_threshold_at_iou(
                    cal_ground_truth,
                    cal_predictions,
                    cal_image_ids,
                    iou_threshold=cal_iou,
                    fp_budget=budget,
                    max_det=max_det,
                )
                eval_at_sel = evaluate_sar_detection_suite(
                    ground_truth,
                    predictions,
                    image_ids,
                    confidence_threshold=sel["selected_threshold"],
                    fp_budgets=SAR_FP_BUDGETS,
                    iou_thresholds=(0.25, 0.50),
                    max_det=max_det,
                )
                cal_sar_ops[f"{bkey}_{ikey}"] = {
                    **sel,
                    "eval_R25": eval_at_sel["operating_by_iou"]["iou25"]["recall"],
                    "eval_FP25": eval_at_sel["operating_by_iou"]["iou25"]["fp_per_image"],
                    "eval_R50": eval_at_sel["operating_by_iou"]["iou50"]["recall"],
                    "eval_FP50": eval_at_sel["operating_by_iou"]["iou50"]["fp_per_image"],
                }

    # Mask ranked metrics cleanly if saved file is threshold-filtered / truncated
    ranked_summary = (
        {
            "AP": sar["coco_standard"]["AP"],
            "AP25": sar["ap_by_iou"]["AP25"],
            "AP50": sar["ap_by_iou"]["AP50"],
            "AP75": sar["ap_by_iou"]["AP75"],
            "AR100": sar["coco_standard"]["AR@100"],
            "froc25": sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"],
            "froc50": sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"],
            "froc75": sar["froc_by_iou"]["iou75"]["recall_at_fp_budgets"],
        }
        if ranked_ok
        else {
            "AP": None,
            "AP25": None,
            "AP50": None,
            "AP75": None,
            "AR100": None,
            "froc25": None,
            "froc50": None,
            "froc75": None,
            "note": "Saved predictions are threshold-filtered/truncated; ranked AP and FROC marked unavailable.",
        }
    )

    return {
        "run_id": run_id,
        "family": family,
        "model_name": model_name,
        "training_budget": training_budget,
        "latency_ms_img": latency_ms_img,
        "audit": audit,
        "reproduction_check": repro,
        "ranked": ranked_summary,
        "operating_point_by_iou": sar["operating_by_iou"],
        "visibility_and_size": vis_size,
        "error_decomposition": err_decomp,
        "calibration_sar_operating_points": cal_sar_ops,
        "per_group": groups,
    }


def _weighted_ap_batch_exact(
    outcomes: list[Any],
    samples_matrix: np.ndarray,
    gt_by_folder: np.ndarray,
    recall_thresholds: np.ndarray,
    chunk_size: int = 1000,
) -> np.ndarray:
    """Exact vectorized 101-point COCO AP across bootstrap resamples (matches weighted_ap to 1e-12).

    Because recall only increases at true-positive positions and precision monotonically
    decreases across consecutive false positives before the next true positive, the
    precision-recall envelope at every recall level > 0 is determined identically by
    evaluating (cum_tp, cum_fp) at the true-positive positions only.
    """

    resamples = int(samples_matrix.shape[0])
    n_groups = int(samples_matrix.shape[1])
    total_gt = samples_matrix @ gt_by_folder.astype(np.float64)  # (R,)
    out_ap = np.zeros(resamples, dtype=np.float64)
    if not outcomes:
        return out_ap

    folders = np.fromiter((item.folder_index for item in outcomes), dtype=np.int32, count=len(outcomes))
    tp_flags = np.fromiter((item.true_positive for item in outcomes), dtype=np.int8, count=len(outcomes))
    tp_pos = np.flatnonzero(tp_flags)
    if len(tp_pos) == 0:
        return out_ap

    # Build exact per-group TP and FP increments up to each TP position: shape (n_tp, n_groups)
    n_tp = len(tp_pos)
    tp_by_g = np.zeros((n_tp, n_groups), dtype=np.float64)
    fp_by_g = np.zeros((n_tp, n_groups), dtype=np.float64)
    prev = 0
    for k, pos in enumerate(tp_pos):
        if pos > prev:
            fp_slice = folders[prev:pos]
            np.add.at(fp_by_g[k], fp_slice, 1.0)
        tp_by_g[k, folders[pos]] = 1.0
        prev = int(pos) + 1
    cum_tp_g = np.cumsum(tp_by_g, axis=0)  # (n_tp, n_groups)
    cum_fp_g = np.cumsum(fp_by_g, axis=0)  # (n_tp, n_groups)
    eps = np.finfo(np.float64).eps

    for start in range(0, resamples, chunk_size):
        end = min(start + chunk_size, resamples)
        w = samples_matrix[start:end].astype(np.float64)  # (B, G)
        t_gt = total_gt[start:end]  # (B,)
        tp = w @ cum_tp_g.T  # (B, n_tp)
        fp = w @ cum_fp_g.T  # (B, n_tp)
        prec = tp / np.maximum(tp + fp, eps)
        env = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
        for bi in range(end - start):
            if t_gt[bi] <= 0.0:
                continue
            rec = tp[bi] / t_gt[bi]
            idx = np.searchsorted(rec, recall_thresholds, side="left")
            sampled = np.where(idx < n_tp, env[bi, np.minimum(idx, n_tp - 1)], 0.0)
            out_ap[start + bi] = float(np.mean(sampled))
    return out_ap


def paired_sar_bootstrap(
    *,
    models_preds: dict[str, list[EvaluationPrediction]],
    ground_truth: list[EvaluationGroundTruth],
    image_ids: list[int | str],
    group_of: dict[int | str, str],
    pairs: list[tuple[str, str]],
    resamples: int = 2000,
    seed: int = 20261209,
    fp_budgets: tuple[float, ...] = (0.30, 0.425),
    bonferroni_comparisons: int = 3,
) -> dict[str, Any]:
    """Paired group-level bootstrap for AP25/AP50/AP75/AP and FROC25/FROC50 at fixed FP budgets."""

    gt_by_img: dict[int | str, list[EvaluationGroundTruth]] = defaultdict(list)
    for g in ground_truth:
        gt_by_img[g.image_id].append(g)

    groups = sorted({str(group_of[iid]) for iid in image_ids})
    gi_map = {g: i for i, g in enumerate(groups)}
    folder_of = {iid: gi_map[str(group_of[iid])] for iid in image_ids}
    n_groups = len(groups)

    images_by = np.zeros(n_groups, dtype=int)
    gt_by = np.zeros(n_groups, dtype=int)
    vis_by: dict[int, np.ndarray] = {v: np.zeros(n_groups, dtype=int) for v in (20, 40, 70, 100)}
    for iid in image_ids:
        gidx = folder_of[iid]
        images_by[gidx] += 1
        for g in gt_by_img.get(iid, []):
            gt_by[gidx] += 1
            if g.visibility_level in vis_by:
                vis_by[int(g.visibility_level)][gidx] += 1

    samples_matrix = paired_folder_samples(n_groups, resamples, seed)
    ones = np.ones(n_groups, dtype=int)
    coco_ious = tuple(round(float(v), 2) for v in np.arange(0.50, 0.951, 0.05))
    all_ious = (0.25,) + coco_ious
    rec_thrs = np.asarray(DEFAULT_RECALL_THRESHOLDS, dtype=np.float64)

    model_samples: dict[str, dict[str, np.ndarray]] = {}
    model_points: dict[str, dict[str, float]] = {}

    for mname, preds in models_preds.items():
        pred_by_img: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
        for p in preds:
            pred_by_img[p.image_id].append(p)
        outcomes = {
            iou: match_ranked_outcomes(gt_by_img, pred_by_img, image_ids, folder_of, iou)
            for iou in all_ious
        }
        # Exact point values on original sample
        pts: dict[str, float] = {}
        pts["AP25"] = float(weighted_ap(outcomes[0.25], ones, gt_by)[0])
        coco_pts = [weighted_ap(outcomes[iou], ones, gt_by)[0] for iou in coco_ious]
        pts["AP"] = float(np.mean(coco_pts))
        pts["AP50"] = float(coco_pts[0])
        pts["AP75"] = float(coco_pts[5])

        # Exact vectorized bootstrap across all resamples
        ap25_arr = _weighted_ap_batch_exact(outcomes[0.25], samples_matrix, gt_by, rec_thrs)
        coco_arrs = [_weighted_ap_batch_exact(outcomes[iou], samples_matrix, gt_by, rec_thrs) for iou in coco_ious]
        arr: dict[str, np.ndarray] = {
            "AP25": ap25_arr,
            "AP50": coco_arrs[0],
            "AP75": coco_arrs[5],
            "AP": np.mean(np.stack(coco_arrs, axis=0), axis=0),
        }

        # Matched-FP FROC25 & FROC50 bootstrap (fixed descriptive operating threshold on full sample)
        for iou in (0.25, 0.50):
            itag = int(round(iou * 100))
            outs = outcomes[iou]
            for b in fp_budgets:
                btag = f"{b:.3f}".rstrip("0").rstrip(".")
                mkey = f"FROC{itag}_{btag}"
                op_pt = froc_operating_point(outs, ones, images_by, gt_by, vis_by, b)
                pts[mkey] = float(op_pt["recall"])
                thr = op_pt["threshold"]
                tp_g = np.zeros(n_groups, dtype=np.float64)
                for x in outs:
                    if x.score >= thr and x.true_positive:
                        tp_g[x.folder_index] += 1.0
                denom = np.maximum(samples_matrix @ gt_by, 1e-12)
                arr[mkey] = (samples_matrix @ tp_g) / denom

        model_points[mname] = pts
        model_samples[mname] = arr

    metric_keys = list(next(iter(model_points.values())).keys())
    pair_rows: list[dict[str, Any]] = []
    sim_level = 1.0 - (0.05 / max(bonferroni_comparisons, 1))
    for first, second in pairs:
        for mk in metric_keys:
            diff_samples = model_samples[first][mk] - model_samples[second][mk]
            lo, hi = percentile_interval(diff_samples, 0.95)
            slo, shi = percentile_interval(diff_samples, sim_level)
            pt_diff = model_points[first][mk] - model_points[second][mk]
            pair_rows.append(
                {
                    "first": first,
                    "second": second,
                    "metric": mk,
                    "first_val": round(model_points[first][mk], 6),
                    "second_val": round(model_points[second][mk], 6),
                    "diff_pp": round(pt_diff * 100.0, 3),
                    "ci95_low_pp": round(lo * 100.0, 3),
                    "ci95_high_pp": round(hi * 100.0, 3),
                    "sim_ci_low_pp": round(slo * 100.0, 3),
                    "sim_ci_high_pp": round(shi * 100.0, 3),
                    "excludes_zero_95": bool(lo > 0.0 or hi < 0.0),
                }
            )

    return {
        "n_groups": int(n_groups),
        "resamples": int(resamples),
        "seed": int(seed),
        "model_points": model_points,
        "pairwise": pair_rows,
    }
