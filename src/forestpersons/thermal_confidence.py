"""Post-hoc confidence calibration helpers for thermal MVR-FCOS candidates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F


EPSILON = 1e-6


class RawCandidateStore:
    """Memory-mapped view over the compact raw-candidate NPZ format."""

    def __init__(self, path: Path) -> None:
        data = np.load(path, mmap_mode="r")
        self.image_ids = data["image_ids"]
        self.offsets = data["offsets"]
        self.boxes = data["boxes"]
        self.class_scores = data["class_scores"]
        self.centerness_scores = data["centerness_scores"]
        self.flat_indices = data["flat_indices"]
        self.valid_mask = data["valid_mask"] if "valid_mask" in data.files else None
        self.nms_boxes = data["nms_boxes"] if "nms_boxes" in data.files else None
        self.lookup = {int(image_id): index for index, image_id in enumerate(self.image_ids)}

    def image(self, image_id: int) -> dict[str, np.ndarray]:
        index = self.lookup[int(image_id)]
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        output = {
            "boxes": np.asarray(self.boxes[start:end]),
            "class_scores": np.asarray(self.class_scores[start:end]),
            "centerness_scores": np.asarray(self.centerness_scores[start:end]),
            "flat_indices": np.asarray(self.flat_indices[start:end]),
        }
        if self.valid_mask is not None:
            output["valid_mask"] = np.asarray(self.valid_mask[start:end])
        if self.nms_boxes is not None:
            output["nms_boxes"] = np.asarray(self.nms_boxes[start:end])
        return output


@dataclass(frozen=True)
class CalibrationModel:
    method: str
    parameters: dict[str, float]


def safe_logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    return np.log(clipped) - np.log1p(-clipped)


def pairwise_iou_numpy(boxes: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1:] != (4,):
        raise ValueError("boxes must have shape [N, 4]")
    if ground_truth.ndim != 2 or ground_truth.shape[1:] != (4,):
        raise ValueError("ground_truth must have shape [M, 4]")
    if len(ground_truth) == 0:
        return np.zeros((len(boxes), 0), dtype=np.float64)
    left_top = np.maximum(boxes[:, None, :2], ground_truth[None, :, :2])
    right_bottom = np.minimum(boxes[:, None, 2:], ground_truth[None, :, 2:])
    intersection_wh = np.maximum(right_bottom - left_top, 0.0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    box_area = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
        boxes[:, 3] - boxes[:, 1], 0.0
    )
    gt_area = np.maximum(ground_truth[:, 2] - ground_truth[:, 0], 0.0) * np.maximum(
        ground_truth[:, 3] - ground_truth[:, 1], 0.0
    )
    union = box_area[:, None] + gt_area[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def baseline_scores(class_scores: np.ndarray, centerness_scores: np.ndarray) -> np.ndarray:
    return np.sqrt(
        np.clip(np.asarray(class_scores, dtype=np.float64), 0.0, 1.0)
        * np.clip(np.asarray(centerness_scores, dtype=np.float64), 0.0, 1.0)
    )


def baseline_top_indices(
    class_scores: np.ndarray,
    centerness_scores: np.ndarray,
    *,
    topk: int = 300,
    candidate_floor: float = 0.001,
) -> np.ndarray:
    scores = baseline_scores(class_scores, centerness_scores)
    eligible = np.flatnonzero(scores >= candidate_floor)
    order = np.argsort(-scores[eligible], kind="stable")
    return eligible[order[:topk]]


def candidate_examples(
    store: RawCandidateStore,
    image_ids: Iterable[int],
    ground_truth: dict[int, list[list[float]]],
    *,
    topk: int = 300,
    iou_threshold: float = 0.50,
) -> dict[str, np.ndarray]:
    classes: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    ious: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    for image_id in image_ids:
        candidates = store.image(int(image_id))
        selected = baseline_top_indices(
            candidates["class_scores"], candidates["centerness_scores"], topk=topk
        )
        gt = np.asarray(ground_truth.get(int(image_id), []), dtype=np.float64).reshape(-1, 4)
        overlap = pairwise_iou_numpy(candidates["boxes"][selected], gt)
        best = overlap.max(axis=1) if overlap.shape[1] else np.zeros(len(selected), dtype=np.float64)
        classes.append(candidates["class_scores"][selected].astype(np.float64))
        centers.append(candidates["centerness_scores"][selected].astype(np.float64))
        labels.append((best >= iou_threshold).astype(np.float64))
        ious.append(best)
        owners.append(np.full(len(selected), int(image_id), dtype=np.int64))
    return {
        "class_scores": np.concatenate(classes) if classes else np.empty(0),
        "centerness_scores": np.concatenate(centers) if centers else np.empty(0),
        "labels": np.concatenate(labels) if labels else np.empty(0),
        "best_iou": np.concatenate(ious) if ious else np.empty(0),
        "image_ids": np.concatenate(owners) if owners else np.empty(0, dtype=np.int64),
    }


def fit_monotonic_platt(scores: np.ndarray, labels: np.ndarray) -> CalibrationModel:
    x = torch.from_numpy(safe_logit(scores)).double()
    y = torch.from_numpy(np.asarray(labels, dtype=np.float64)).double()
    raw_slope = torch.tensor(0.5413, dtype=torch.float64, requires_grad=True)
    intercept = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        slope = F.softplus(raw_slope) + 1e-6
        loss = F.binary_cross_entropy_with_logits(slope * x + intercept, y)
        loss.backward()
        return loss

    optimizer = torch.optim.LBFGS(
        [raw_slope, intercept], lr=0.5, max_iter=100, tolerance_grad=1e-10,
        tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )
    optimizer.step(closure)
    slope = float((F.softplus(raw_slope) + 1e-6).detach())
    return CalibrationModel("monotonic_platt", {"slope": slope, "intercept": float(intercept.detach())})


def fit_class_temperature(
    class_scores: np.ndarray, labels: np.ndarray
) -> CalibrationModel:
    x = torch.from_numpy(safe_logit(class_scores)).double()
    y = torch.from_numpy(np.asarray(labels, dtype=np.float64)).double()
    log_temperature = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.5, max_iter=100, tolerance_grad=1e-10,
        tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(x / temperature, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    return CalibrationModel("class_temperature", {"temperature": temperature})


def fit_factorized_platt(
    class_scores: np.ndarray,
    centerness_scores: np.ndarray,
    labels: np.ndarray,
) -> CalibrationModel:
    cls = torch.from_numpy(safe_logit(class_scores)).double()
    center = torch.from_numpy(safe_logit(centerness_scores)).double()
    y = torch.from_numpy(np.asarray(labels, dtype=np.float64)).double()
    weights = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], lr=0.25, max_iter=150, tolerance_grad=1e-10,
        tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = weights[0] * cls + weights[1] * center + weights[2]
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = weights.detach().cpu().numpy()
    return CalibrationModel(
        "factorized_platt",
        {"class_weight": float(fitted[0]), "centerness_weight": float(fitted[1]), "intercept": float(fitted[2])},
    )


def fit_calibrators(examples: dict[str, np.ndarray]) -> dict[str, CalibrationModel]:
    labels = examples["labels"]
    if len(labels) == 0 or labels.min() == labels.max():
        raise ValueError("calibration fitting requires both positive and negative candidate labels")
    base = baseline_scores(examples["class_scores"], examples["centerness_scores"])
    return {
        "monotonic_platt": fit_monotonic_platt(base, labels),
        "class_temperature": fit_class_temperature(examples["class_scores"], labels),
        "factorized_platt": fit_factorized_platt(
            examples["class_scores"], examples["centerness_scores"], labels
        ),
    }


def apply_calibration(
    method: str,
    class_scores: np.ndarray,
    centerness_scores: np.ndarray,
    model: CalibrationModel | None = None,
) -> np.ndarray:
    cls = np.asarray(class_scores, dtype=np.float64)
    center = np.asarray(centerness_scores, dtype=np.float64)
    base = baseline_scores(cls, center)
    if method in {"baseline_historical", "baseline_recalibrated"}:
        output = base
    elif method == "monotonic_platt":
        assert model is not None and model.method == method
        output = apply_monotonic_mapping(base, model)
    elif method == "class_temperature":
        assert model is not None and model.method == method
        adjusted_cls = 1.0 / (
            1.0 + np.exp(-np.clip(safe_logit(cls) / model.parameters["temperature"], -60.0, 60.0))
        )
        output = np.sqrt(adjusted_cls * np.clip(center, 0.0, 1.0))
    elif method == "factorized_platt":
        assert model is not None and model.method == method
        logits = (
            model.parameters["class_weight"] * safe_logit(cls)
            + model.parameters["centerness_weight"] * safe_logit(center)
            + model.parameters["intercept"]
        )
        output = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    output = np.asarray(output, dtype=np.float32)
    if not np.isfinite(output).all() or np.any((output < 0.0) | (output > 1.0)):
        raise ValueError(f"Invalid calibrated scores for {method}")
    return output


def apply_monotonic_mapping(
    scores: np.ndarray, model: CalibrationModel,
) -> np.ndarray:
    if model.method != "monotonic_platt":
        raise ValueError("apply_monotonic_mapping requires a monotonic_platt model")
    logits = model.parameters["slope"] * safe_logit(scores) + model.parameters["intercept"]
    output = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return np.asarray(output, dtype=np.float32)


def reliability_metrics(
    probabilities: np.ndarray, labels: np.ndarray, bins: int = 10
) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if probabilities.shape != labels.shape or probabilities.ndim != 1:
        raise ValueError("probabilities and labels must be same-length vectors")
    clipped = np.clip(probabilities, EPSILON, 1.0 - EPSILON)
    brier = float(np.mean((probabilities - labels) ** 2))
    nll = float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log1p(-clipped)))
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float | int]] = []
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == bins - 1 else probabilities < upper
        )
        count = int(mask.sum())
        if count:
            confidence = float(probabilities[mask].mean())
            accuracy = float(labels[mask].mean())
            ece += count / len(labels) * abs(confidence - accuracy)
        else:
            confidence = accuracy = 0.0
        rows.append({
            "lower": float(lower), "upper": float(upper), "count": count,
            "mean_confidence": confidence, "positive_fraction": accuracy,
        })
    return {"brier": brier, "nll": nll, "ece": float(ece), "bins": rows}


def split_calibration_images(images: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    """Chronologically split one sequence into disjoint fitting and tuning halves."""

    ordered = sorted(images, key=lambda row: str(row["file_name"]))
    midpoint = len(ordered) // 2
    if midpoint == 0 or midpoint == len(ordered):
        raise ValueError("calibration split requires at least two images")
    return (
        [int(row["id"]) for row in ordered[:midpoint]],
        [int(row["id"]) for row in ordered[midpoint:]],
    )


def assert_split_isolation(*groups: Iterable[int]) -> None:
    materialized = [set(group) for group in groups]
    for left in range(len(materialized)):
        for right in range(left + 1, len(materialized)):
            overlap = materialized[left] & materialized[right]
            if overlap:
                raise ValueError(f"split overlap detected: {sorted(overlap)[:5]}")


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])
