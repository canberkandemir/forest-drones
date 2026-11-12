"""Calibration-only global box-scale correction for saved detector outputs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .detection import box_iou


def scale_box_about_center(
    box: list[float], width_scale: float, height_scale: float,
    image_width: float, image_height: float,
) -> list[float]:
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max(0.0, x2 - x1) * float(width_scale)
    height = max(0.0, y2 - y1) * float(height_scale)
    return [
        max(0.0, cx - width / 2.0), max(0.0, cy - height / 2.0),
        min(float(image_width), cx + width / 2.0),
        min(float(image_height), cy + height / 2.0),
    ]


def estimate_median_scale(
    ground_truth: dict[int, list[Any]], predictions: dict[int, list[Any]],
    minimum_iou: float = 0.50, clamp: tuple[float, float] = (0.8, 1.25),
) -> dict[str, float | int]:
    """Estimate robust global width/height factors from greedy calibration matches."""
    log_width: list[float] = []
    log_height: list[float] = []
    for image_id, annotations in ground_truth.items():
        image_predictions = predictions.get(image_id, [])
        pairs = []
        for gt_index, gt in enumerate(annotations):
            for pred_index, pred in enumerate(image_predictions):
                iou = box_iou(gt.box, pred.box)
                if iou >= minimum_iou:
                    pairs.append((iou, gt_index, pred_index))
        used_gt: set[int] = set()
        used_pred: set[int] = set()
        for _, gt_index, pred_index in sorted(pairs, reverse=True):
            if gt_index in used_gt or pred_index in used_pred:
                continue
            used_gt.add(gt_index); used_pred.add(pred_index)
            gt_box = annotations[gt_index].box
            pred_box = image_predictions[pred_index].box
            gt_width, gt_height = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
            pred_width, pred_height = pred_box[2] - pred_box[0], pred_box[3] - pred_box[1]
            if min(gt_width, gt_height, pred_width, pred_height) <= 0:
                continue
            log_width.append(math.log(gt_width / pred_width))
            log_height.append(math.log(gt_height / pred_height))
    if not log_width:
        raise ValueError("No calibration matches available for scale estimation")
    lower, upper = clamp
    return {
        "matched_boxes": len(log_width),
        "width_scale": float(np.clip(np.exp(np.median(log_width)), lower, upper)),
        "height_scale": float(np.clip(np.exp(np.median(log_height)), lower, upper)),
        "minimum_match_iou": float(minimum_iou),
        "clamp_min": float(lower), "clamp_max": float(upper),
    }
