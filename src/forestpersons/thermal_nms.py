"""Lifecycle diagnostics for thermal FCOS candidates and NMS selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torchvision.ops import nms

from .thermal_confidence import pairwise_iou_numpy


def hard_nms_with_suppressors(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run torchvision hard NMS and identify the retained suppressor of each loss."""

    boxes_t = torch.from_numpy(np.asarray(boxes, dtype=np.float32))
    scores_t = torch.from_numpy(np.asarray(scores, dtype=np.float32))
    if boxes_t.ndim != 2 or boxes_t.shape[1:] != (4,):
        raise ValueError("boxes must have shape [N, 4]")
    if scores_t.ndim != 1 or len(scores_t) != len(boxes_t):
        raise ValueError("scores must have shape [N]")
    kept = nms(boxes_t, scores_t, iou_threshold).cpu().numpy().astype(np.int64)
    suppressor = np.full(len(boxes_t), -1, dtype=np.int64)
    kept_set = set(kept.tolist())
    if not kept_set:
        return kept, suppressor
    overlaps = pairwise_iou_numpy(np.asarray(boxes_t), np.asarray(boxes_t)[kept])
    for index in range(len(boxes_t)):
        if index in kept_set:
            continue
        candidates = np.flatnonzero(overlaps[index] > iou_threshold)
        if len(candidates):
            suppressor[index] = int(kept[int(candidates[0])])
    return kept, suppressor


def size_bucket(box: np.ndarray) -> str:
    width = max(float(box[2] - box[0]), 0.0)
    height = max(float(box[3] - box[1]), 0.0)
    area = width * height
    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def trace_ground_truth_lifecycle(
    boxes: np.ndarray,
    scores: np.ndarray,
    topk_indices: np.ndarray,
    retained_indices: np.ndarray,
    ground_truth: list[dict[str, Any]],
    *,
    nms_iou: float,
    operating_threshold: float,
    candidate_floor: float = 0.001,
    selection_boxes: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Trace each GT's best raw candidate through floor, top-k, NMS and threshold."""

    boxes = np.asarray(boxes, dtype=np.float64)
    selection_boxes = boxes if selection_boxes is None else np.asarray(selection_boxes, dtype=np.float64)
    if selection_boxes.shape != boxes.shape:
        raise ValueError("selection_boxes must match boxes shape")
    scores = np.asarray(scores, dtype=np.float64)
    topk_indices = np.asarray(topk_indices, dtype=np.int64)
    retained_indices = np.asarray(retained_indices, dtype=np.int64)
    gt_boxes = np.asarray([row["box"] for row in ground_truth], dtype=np.float64).reshape(-1, 4)
    overlaps = pairwise_iou_numpy(boxes, gt_boxes)
    top_lookup = {int(index): local for local, index in enumerate(topk_indices)}
    retained_lookup = {int(index): local for local, index in enumerate(retained_indices)}
    _, suppressors_local = hard_nms_with_suppressors(
        selection_boxes[topk_indices], scores[topk_indices], nms_iou,
    ) if len(topk_indices) else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    rows: list[dict[str, Any]] = []
    for gt_index, gt in enumerate(ground_truth):
        best_index = int(np.argmax(overlaps[:, gt_index])) if len(boxes) else -1
        best_iou = float(overlaps[best_index, gt_index]) if best_index >= 0 else 0.0
        best_score = float(scores[best_index]) if best_index >= 0 else 0.0
        suppressor_index = -1
        suppressor_score = None
        suppressor_gt_iou = None
        mutual_iou = None
        if best_index < 0 or best_iou < 0.50:
            stage = "localization_below_iou50"
        elif best_score < candidate_floor:
            stage = "candidate_floor"
        elif best_index not in top_lookup:
            stage = "topk"
        elif best_index not in retained_lookup:
            stage = "hard_nms"
            suppressor_local = int(suppressors_local[top_lookup[best_index]])
            if suppressor_local >= 0:
                suppressor_index = int(topk_indices[suppressor_local])
                suppressor_score = float(scores[suppressor_index])
                suppressor_gt_iou = float(overlaps[suppressor_index, gt_index])
                mutual_iou = float(pairwise_iou_numpy(
                    selection_boxes[[best_index]], selection_boxes[[suppressor_index]],
                )[0, 0])
        elif best_score < operating_threshold:
            stage = "final_threshold"
        else:
            stage = "retained_above_threshold"
        localization_relation = None
        if stage == "hard_nms" and suppressor_gt_iou is not None:
            if best_iou > suppressor_gt_iou + 0.05:
                localization_relation = "better_localized_candidate_suppressed"
            elif suppressor_gt_iou > best_iou + 0.05:
                localization_relation = "better_localized_suppressor"
            else:
                localization_relation = "similarly_localized_duplicate"
        rows.append({
            "annotation_id": int(gt["annotation_id"]),
            "visibility": int(gt["visibility"]),
            "size": size_bucket(gt_boxes[gt_index]),
            "best_raw_index": best_index,
            "best_raw_iou": best_iou,
            "best_raw_score": best_score,
            "stage": stage,
            "suppressor_index": suppressor_index,
            "suppressor_score": suppressor_score,
            "suppressor_gt_iou": suppressor_gt_iou,
            "mutual_iou": mutual_iou,
            "localization_relation": localization_relation,
        })
    return rows


def oracle_hard_nms_indices(
    boxes: np.ndarray,
    baseline_scores: np.ndarray,
    ground_truth_boxes: np.ndarray,
    topk_indices: np.ndarray,
    iou_threshold: float = 0.50,
    selection_boxes: np.ndarray | None = None,
) -> np.ndarray:
    """Order canonical top-k candidates by GT IoU for a non-deployable oracle."""

    topk_indices = np.asarray(topk_indices, dtype=np.int64)
    if len(topk_indices) == 0:
        return topk_indices
    boxes = np.asarray(boxes, dtype=np.float64)
    selection_boxes = boxes if selection_boxes is None else np.asarray(selection_boxes, dtype=np.float64)
    if selection_boxes.shape != boxes.shape:
        raise ValueError("selection_boxes must match boxes shape")
    overlaps = pairwise_iou_numpy(
        boxes[topk_indices],
        np.asarray(ground_truth_boxes, dtype=np.float64).reshape(-1, 4),
    )
    quality = overlaps.max(axis=1) if overlaps.shape[1] else np.zeros(len(topk_indices))
    tie_break = np.asarray(baseline_scores, dtype=np.float64)[topk_indices] * 1e-6
    oracle_scores = torch.from_numpy((quality + tie_break).astype(np.float32))
    selected = nms(
        torch.from_numpy(selection_boxes.astype(np.float32, copy=False)[topk_indices]),
        oracle_scores,
        iou_threshold,
    ).cpu().numpy()
    return topk_indices[selected].astype(np.int64, copy=False)


def covered_annotation_ids(
    candidate_boxes: np.ndarray,
    ground_truth: list[dict[str, Any]],
    iou_threshold: float,
) -> set[int]:
    if not ground_truth or len(candidate_boxes) == 0:
        return set()
    gt_boxes = np.asarray([row["box"] for row in ground_truth], dtype=np.float64)
    overlaps = pairwise_iou_numpy(np.asarray(candidate_boxes, dtype=np.float64), gt_boxes)
    return {
        int(ground_truth[index]["annotation_id"])
        for index in range(len(ground_truth))
        if float(overlaps[:, index].max()) >= iou_threshold
    }
