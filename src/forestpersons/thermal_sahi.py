"""Overlapping tiled (SAHI-style) inference and size-stratified analysis utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
from torchvision.ops import nms

from .detection import box_iou, evaluate_image_matches
from .evaluation import EvaluationGroundTruth, EvaluationPrediction


def build_tile_boxes(
    width: int,
    height: int,
    grid_x: int = 2,
    grid_y: int = 2,
    overlap: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Return integer (x1, y1, x2, y2) tiles covering [0, width] x [0, height]."""
    if width <= 0 or height <= 0 or grid_x <= 0 or grid_y <= 0:
        raise ValueError("Image dimensions and grid counts must be positive")
    if not (0.0 <= overlap < 0.5):
        raise ValueError("overlap must lie in [0.0, 0.5)")

    def _axis_spans(length: int, count: int) -> list[tuple[int, int]]:
        if count == 1:
            return [(0, length)]
        # Tile size chosen so `count` overlapping spans cover [0, length] evenly.
        tile_len = int(round(length / (count - overlap * (count - 1))))
        tile_len = min(length, max(1, tile_len))
        step = (length - tile_len) / (count - 1)
        spans: list[tuple[int, int]] = []
        for idx in range(count):
            start = int(round(idx * step))
            end = start + tile_len
            if idx == count - 1:
                end = length
                start = max(0, length - tile_len)
            spans.append((start, end))
        return spans

    xs = _axis_spans(width, grid_x)
    ys = _axis_spans(height, grid_y)
    return [(x1, y1, x2, y2) for (y1, y2) in ys for (x1, x2) in xs]


def map_tile_detections(
    detections: Sequence[Mapping[str, Any]],
    tile_box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Map tile-local XYXY detections back to full-image coordinates."""
    ox, oy, _, _ = tile_box
    mapped: list[dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        gx1 = min(max(x1 + ox, 0.0), float(image_width))
        gy1 = min(max(y1 + oy, 0.0), float(image_height))
        gx2 = min(max(x2 + ox, 0.0), float(image_width))
        gy2 = min(max(y2 + oy, 0.0), float(image_height))
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        mapped.append({"box": [gx1, gy1, gx2, gy2], "confidence": float(det["confidence"])})
    return mapped


def merge_detections_nms(
    detections: Sequence[Mapping[str, Any]],
    iou_threshold: float = 0.50,
    topk: int = 300,
) -> list[dict[str, Any]]:
    """Merge multi-tile / full-frame detections with deterministic NMS."""
    if not detections:
        return []
    boxes = torch.tensor([d["box"] for d in detections], dtype=torch.float32)
    scores = torch.tensor([float(d["confidence"]) for d in detections], dtype=torch.float32)
    keep = nms(boxes, scores, iou_threshold)[:topk]
    return [
        {"box": [float(v) for v in boxes[idx].tolist()], "confidence": float(scores[idx].item())}
        for idx in keep.tolist()
    ]


def compute_size_and_coverage_metrics(
    gt_by_image: Mapping[int, Sequence[EvaluationGroundTruth]],
    preds_by_image: Mapping[int, Sequence[EvaluationPrediction]],
    image_ids: Sequence[int],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute max-side size-binned operating recall and candidate IoU50/75 coverage."""
    bins: dict[str, dict[str, int]] = {
        "tiny_lt32": {"gt": 0, "tp": 0, "cov50": 0, "cov75": 0},
        "medium_32_96": {"gt": 0, "tp": 0, "cov50": 0, "cov75": 0},
        "large_ge96": {"gt": 0, "tp": 0, "cov50": 0, "cov75": 0},
    }
    total_gt = total_cov50 = total_cov75 = 0
    for iid in image_ids:
        gts = list(gt_by_image.get(int(iid), ()))
        all_preds = list(preds_by_image.get(int(iid), ()))
        locked = sorted(
            [{"box": p.box, "confidence": p.confidence} for p in all_preds if p.confidence >= threshold],
            key=lambda r: r["confidence"],
            reverse=True,
        )
        gt_rows = [{"box": g.box, "visibility_level": g.visibility_level} for g in gts]
        matches, _, _, _, _ = evaluate_image_matches(gt_rows, locked, iou_threshold)
        matched_gt = {int(m["gt_index"]) for m in matches}
        for idx, g in enumerate(gts):
            side = max(float(g.box[2]) - float(g.box[0]), float(g.box[3]) - float(g.box[1]))
            key = "tiny_lt32" if side < 32.0 else "medium_32_96" if side < 96.0 else "large_ge96"
            best_iou = max((box_iou(g.box, p.box) for p in all_preds), default=0.0)
            bins[key]["gt"] += 1
            bins[key]["tp"] += int(idx in matched_gt)
            bins[key]["cov50"] += int(best_iou >= 0.50)
            bins[key]["cov75"] += int(best_iou >= 0.75)
            total_gt += 1
            total_cov50 += int(best_iou >= 0.50)
            total_cov75 += int(best_iou >= 0.75)

    out_bins = {}
    for key, c in bins.items():
        denom = c["gt"]
        out_bins[key] = {
            **c,
            "recall": c["tp"] / denom if denom else 0.0,
            "cov50_fraction": c["cov50"] / denom if denom else 0.0,
            "cov75_fraction": c["cov75"] / denom if denom else 0.0,
        }
    return {
        "total_gt": total_gt,
        "coverage50": total_cov50 / total_gt if total_gt else 0.0,
        "coverage75": total_cov75 / total_gt if total_gt else 0.0,
        "bins": out_bins,
    }
