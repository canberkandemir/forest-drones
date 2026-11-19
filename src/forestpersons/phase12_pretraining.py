"""Aggregate-only diagnostics for the Phase 12 pretraining comparison."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from .detection import evaluate_image_matches
from .evaluation import EvaluationGroundTruth, EvaluationPrediction


def pose_recall(
    ground_truth_by_image: dict[int, list[EvaluationGroundTruth]],
    predictions_by_image: dict[int, list[EvaluationPrediction]],
    image_ids: Iterable[int],
    confidence_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, dict[str, float | int]]:
    """Return one-to-one operating-point recall grouped by verified pose."""

    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"ground_truth": 0, "true_positives": 0})
    for image_id in image_ids:
        ground_truth = [
            {
                "box": item.box,
                "visibility_level": item.visibility_level,
                "pose": item.pose or "unknown",
            }
            for item in ground_truth_by_image.get(image_id, [])
        ]
        predictions = [
            {"box": item.box, "confidence": item.confidence}
            for item in predictions_by_image.get(image_id, [])
            if item.confidence >= confidence_threshold
        ]
        _matches, matched_gt, _matched_pred, _overall, _visibility = evaluate_image_matches(
            ground_truth, predictions, iou_threshold
        )
        for index, item in enumerate(ground_truth):
            pose = str(item["pose"])
            totals[pose]["ground_truth"] += 1
            totals[pose]["true_positives"] += int(index in matched_gt)
    return {
        pose: {
            **counts,
            "false_negatives": counts["ground_truth"] - counts["true_positives"],
            "recall": counts["true_positives"] / counts["ground_truth"],
        }
        for pose, counts in sorted(totals.items())
        if counts["ground_truth"]
    }


def patch_center_foreground_mask(
    grid_height: int,
    grid_width: int,
    patch_size: int,
    scale: float,
    boxes: Iterable[Iterable[float]],
) -> torch.Tensor:
    """Mark patches whose center lies inside at least one original-image box."""

    ys = (torch.arange(grid_height, dtype=torch.float32) + 0.5) * patch_size / scale
    xs = (torch.arange(grid_width, dtype=torch.float32) + 0.5) * patch_size / scale
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    mask = torch.zeros((grid_height, grid_width), dtype=torch.bool)
    for box in boxes:
        x1, y1, x2, y2 = [float(value) for value in box]
        mask |= (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    return mask


def representation_statistics(
    features: torch.Tensor,
    foreground_mask: torch.Tensor,
) -> list[dict[str, float | int]]:
    """Summarize normalized layer features without retaining descriptors."""

    if features.ndim != 4:
        raise ValueError("features must have shape [layers, height, width, channels]")
    if tuple(features.shape[1:3]) != tuple(foreground_mask.shape):
        raise ValueError("foreground mask must match the feature grid")
    flat_mask = foreground_mask.reshape(-1).to(features.device)
    if not flat_mask.any() or flat_mask.all():
        return []
    output = []
    for layer_index, layer in enumerate(features, start=1):
        flattened = layer.reshape(-1, layer.shape[-1]).float()
        foreground = flattened[flat_mask]
        background = flattened[~flat_mask]
        foreground_mean = foreground.mean(dim=0)
        background_mean = background.mean(dim=0)
        cosine = F.cosine_similarity(foreground_mean, background_mean, dim=0)
        output.append({
            "layer_slot": layer_index,
            "foreground_patches": int(foreground.shape[0]),
            "background_patches": int(background.shape[0]),
            "foreground_background_cosine": float(cosine.cpu()),
            "foreground_background_cosine_distance": float((1.0 - cosine).cpu()),
            "foreground_background_centroid_l2": float(
                torch.linalg.vector_norm(foreground_mean - background_mean).cpu()
            ),
            "foreground_activation_std": float(foreground.std(unbiased=False).cpu()),
            "background_activation_std": float(background.std(unbiased=False).cpu()),
        })
    return output


def aggregate_representation_statistics(
    rows: Iterable[list[dict[str, float | int]]],
) -> dict[str, Any]:
    """Average per-image representation statistics by layer slot."""

    grouped: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    for image_rows in rows:
        for row in image_rows:
            grouped[int(row["layer_slot"])].append(row)
    output: dict[str, Any] = {}
    scalar_keys = (
        "foreground_background_cosine",
        "foreground_background_cosine_distance",
        "foreground_background_centroid_l2",
        "foreground_activation_std",
        "background_activation_std",
    )
    for layer, members in sorted(grouped.items()):
        output[str(layer)] = {
            "images": len(members),
            "foreground_patches": sum(int(row["foreground_patches"]) for row in members),
            "background_patches": sum(int(row["background_patches"]) for row in members),
            **{
                key: sum(float(row[key]) for row in members) / len(members)
                for key in scalar_keys
            },
        }
    return output
