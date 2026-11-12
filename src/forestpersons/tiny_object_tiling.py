"""Small, deterministic helpers for tiny-object tiled FCOS diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .mvr_tiling import Tile, map_tile_box


def effective_tile_scale(tile: Tile, short_side: int) -> float:
    """Image-to-network scale applied to a tile before patch extraction."""

    if short_side <= 0:
        raise ValueError("short_side must be positive")
    return float(short_side) / float(min(tile.width, tile.height))


def select_scored_candidates(
    raw: dict[str, np.ndarray],
    *,
    score_floor: float,
    topk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply canonical sqrt(class*centerness), floor and pre-NMS top-k."""

    if topk <= 0:
        raise ValueError("topk must be positive")
    scores = np.sqrt(
        np.clip(raw["class_scores"], 0.0, 1.0)
        * np.clip(raw["centerness_scores"], 0.0, 1.0)
    )
    indices = np.flatnonzero(scores >= score_floor)
    if indices.size:
        order = np.argsort(-scores[indices], kind="stable")[:topk]
        indices = indices[order]
    return raw["boxes"][indices], scores[indices]


def map_candidate_arrays(
    boxes: np.ndarray,
    scores: np.ndarray,
    tile: Tile,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Map tile-local candidate arrays into the full thermal frame."""

    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have equal length")
    mapped = []
    for box, score in zip(boxes, scores):
        full_box = map_tile_box(box.tolist(), tile, image_width, image_height)
        if full_box is not None:
            mapped.append({"box": full_box, "confidence": float(score)})
    return mapped


def object_size_bin(box: list[float]) -> str:
    """Fixed native-pixel bins declared before the RGBT pilot."""

    width = max(0.0, float(box[2]) - float(box[0]))
    height = max(0.0, float(box[3]) - float(box[1]))
    longest = max(width, height)
    if longest < 16.0:
        return "tiny_lt16"
    if longest <= 32.0:
        return "small_16_32"
    return "larger_gt32"
