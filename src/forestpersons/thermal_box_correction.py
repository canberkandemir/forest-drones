"""Center-preserving global geometry correction for fixed thermal boxes."""

from __future__ import annotations

import math

import numpy as np


def correct_boxes_centered(
    boxes: np.ndarray,
    width_scale: float,
    height_scale: float,
    image_width: float,
    image_height: float,
) -> np.ndarray:
    """Scale boxes about their centers, shifting only when clipping requires it."""
    array = np.asarray(boxes, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("boxes must have shape [N,4]")
    if width_scale <= 0 or height_scale <= 0:
        raise ValueError("scale factors must be positive")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if array.size == 0:
        return array.copy()
    widths = array[:, 2] - array[:, 0]
    heights = array[:, 3] - array[:, 1]
    if np.any(widths <= 0) or np.any(heights <= 0):
        raise ValueError("degenerate input boxes are not supported")
    centers_x = (array[:, 0] + array[:, 2]) / 2.0
    centers_y = (array[:, 1] + array[:, 3]) / 2.0
    widths = np.minimum(widths * float(width_scale), float(image_width))
    heights = np.minimum(heights * float(height_scale), float(image_height))
    x1 = np.clip(centers_x - widths / 2.0, 0.0, float(image_width) - widths)
    y1 = np.clip(centers_y - heights / 2.0, 0.0, float(image_height) - heights)
    return np.stack((x1, y1, x1 + widths, y1 + heights), axis=1).astype(np.float32)


def fit_robust_scale_factors(
    predicted_boxes: np.ndarray,
    ground_truth_boxes: np.ndarray,
    *,
    reasonable_range: tuple[float, float] = (0.75, 1.25),
) -> dict[str, float | int]:
    """Fit independent dimensions using medians in log-ratio space.

    The range is a validity gate, not a clamp: unsupported estimates fail
    instead of being silently changed.
    """
    predicted = np.asarray(predicted_boxes, dtype=np.float64)
    target = np.asarray(ground_truth_boxes, dtype=np.float64)
    if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != 4:
        raise ValueError("predicted and target boxes must share shape [N,4]")
    if len(predicted) == 0:
        raise ValueError("at least one matched box is required")
    predicted_wh = predicted[:, 2:] - predicted[:, :2]
    target_wh = target[:, 2:] - target[:, :2]
    if np.any(predicted_wh <= 0) or np.any(target_wh <= 0):
        raise ValueError("matched boxes must be nondegenerate")
    factors = np.exp(np.median(np.log(target_wh / predicted_wh), axis=0))
    lower, upper = reasonable_range
    if np.any(factors < lower) or np.any(factors > upper):
        raise ValueError(
            f"estimated factors {factors.tolist()} fall outside predeclared "
            f"reasonable range [{lower}, {upper}]"
        )
    return {
        "matched_boxes": int(len(predicted)),
        "width_scale": float(factors[0]),
        "height_scale": float(factors[1]),
        "reasonable_min": float(lower),
        "reasonable_max": float(upper),
    }


def bootstrap_scale_intervals(
    predicted_boxes: np.ndarray,
    ground_truth_boxes: np.ndarray,
    *,
    seed: int,
    repetitions: int = 1000,
) -> dict[str, list[float]]:
    """Deterministic matched-pair bootstrap intervals for fit diagnostics."""
    predicted = np.asarray(predicted_boxes, dtype=np.float64)
    target = np.asarray(ground_truth_boxes, dtype=np.float64)
    if predicted.shape != target.shape or len(predicted) == 0:
        raise ValueError("matched predicted/target arrays are required")
    ratios = np.log((target[:, 2:] - target[:, :2]) / (predicted[:, 2:] - predicted[:, :2]))
    generator = np.random.default_rng(seed)
    estimates = np.empty((repetitions, 2), dtype=np.float64)
    for index in range(repetitions):
        sample = generator.integers(0, len(ratios), size=len(ratios))
        estimates[index] = np.exp(np.median(ratios[sample], axis=0))
    return {
        "width_scale_95ci": [float(value) for value in np.percentile(estimates[:, 0], (2.5, 97.5))],
        "height_scale_95ci": [float(value) for value in np.percentile(estimates[:, 1], (2.5, 97.5))],
    }
