"""Convert segmentation probabilities into bounding-box detections."""

from __future__ import annotations

from collections import deque

import numpy as np


def _components(binary: np.ndarray) -> list[np.ndarray]:
    if binary.ndim != 2:
        raise ValueError("Connected components expect a two-dimensional mask")
    visited = np.zeros(binary.shape, dtype=bool)
    components: list[np.ndarray] = []
    height, width = binary.shape
    for row, col in np.argwhere(binary):
        if visited[row, col]:
            continue
        queue = deque([(int(row), int(col))])
        visited[row, col] = True
        points: list[tuple[int, int]] = []
        while queue:
            current_row, current_col = queue.popleft()
            points.append((current_row, current_col))
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    if delta_row == 0 and delta_col == 0:
                        continue
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and binary[next_row, next_col]
                        and not visited[next_row, next_col]
                    ):
                        visited[next_row, next_col] = True
                        queue.append((next_row, next_col))
        components.append(np.asarray(points, dtype=np.int32))
    return components


def mask_probabilities_to_detections(
    probabilities: np.ndarray,
    *,
    source_size: tuple[int, int],
    mask_threshold: float = 0.5,
    minimum_area: int = 4,
) -> list[dict[str, float | list[float]]]:
    """Create boxes from 8-connected components in a probability map.

    Touching foreground regions form one box; fragmented regions form separate
    boxes. Confidence is the mean probability inside each retained component.
    """

    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be a finite two-dimensional array")
    if not 0.0 < mask_threshold < 1.0:
        raise ValueError("mask_threshold must be between zero and one")
    if minimum_area <= 0:
        raise ValueError("minimum_area must be positive")
    source_width, source_height = source_size
    height, width = probabilities.shape
    scale_x = source_width / width
    scale_y = source_height / height
    detections = []
    for component in _components(probabilities >= mask_threshold):
        if len(component) < minimum_area:
            continue
        rows, cols = component[:, 0], component[:, 1]
        left, right = int(cols.min()), int(cols.max()) + 1
        top, bottom = int(rows.min()), int(rows.max()) + 1
        confidence = float(probabilities[rows, cols].mean())
        detections.append(
            {
                "box": [
                    max(0.0, left * scale_x),
                    max(0.0, top * scale_y),
                    min(float(source_width), right * scale_x),
                    min(float(source_height), bottom * scale_y),
                ],
                "confidence": confidence,
                "component_area": int(len(component)),
            }
        )
    return sorted(detections, key=lambda item: float(item["confidence"]), reverse=True)
