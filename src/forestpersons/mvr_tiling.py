"""Geometry and duplicate suppression for Full-MVR tiled inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torchvision.ops import nms


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def axis_tiles(length: int, count: int, overlap_fraction: float) -> list[tuple[int, int]]:
    """Return exactly ``count`` intervals covering an axis.

    Adjacent tiles overlap by approximately ``overlap_fraction`` of the tile
    extent. The first and last intervals are anchored to the image boundaries.
    """

    if length <= 0:
        raise ValueError("Axis length must be positive")
    if count <= 0:
        raise ValueError("Tile count must be positive")
    if not 0.0 <= overlap_fraction < 1.0:
        raise ValueError("Overlap fraction must satisfy 0 <= overlap < 1")
    if count == 1:
        return [(0, length)]
    tile_extent = min(
        length,
        max(1, int(math.ceil(length / (count - overlap_fraction * (count - 1))))),
    )
    maximum_origin = length - tile_extent
    origins = [int(round(index * maximum_origin / (count - 1))) for index in range(count)]
    intervals = [(origin, min(length, origin + tile_extent)) for origin in origins]
    intervals[0] = (0, intervals[0][1])
    intervals[-1] = (intervals[-1][0], length)
    return intervals


def grid_tiles(
    width: int,
    height: int,
    columns: int,
    rows: int | None = None,
    overlap_fraction: float = 0.20,
) -> list[Tile]:
    rows = columns if rows is None else rows
    xs = axis_tiles(width, columns, overlap_fraction)
    ys = axis_tiles(height, rows, overlap_fraction)
    return [Tile(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs]


def map_tile_box(
    box: list[float] | tuple[float, float, float, float],
    tile: Tile,
    image_width: int,
    image_height: int,
) -> list[float] | None:
    """Translate a tile-local XYXY box to clipped full-image coordinates."""

    x1, y1, x2, y2 = [float(value) for value in box]
    mapped = [
        min(max(x1 + tile.x0, 0.0), float(image_width)),
        min(max(y1 + tile.y0, 0.0), float(image_height)),
        min(max(x2 + tile.x0, 0.0), float(image_width)),
        min(max(y2 + tile.y0, 0.0), float(image_height)),
    ]
    if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
        return None
    return mapped


def suppress_duplicates(
    detections: list[dict[str, object]],
    *,
    nms_iou: float = 0.50,
    max_detections: int = 300,
) -> tuple[list[dict[str, object]], int]:
    """Apply deterministic class-agnostic NMS to mapped person detections."""

    if not detections:
        return [], 0
    boxes = torch.tensor([item["box"] for item in detections], dtype=torch.float32)
    scores = torch.tensor([float(item["confidence"]) for item in detections], dtype=torch.float32)
    order = torch.argsort(scores, descending=True, stable=True)
    ordered_boxes = boxes[order]
    ordered_scores = scores[order]
    kept_local = nms(ordered_boxes, ordered_scores, nms_iou)[:max_detections]
    kept_indices = order[kept_local].tolist()
    kept = [detections[index] for index in kept_indices]
    return kept, len(detections) - len(kept)


def merge_detection_sets(
    *sets: list[dict[str, object]],
    nms_iou: float = 0.50,
    max_detections: int = 300,
) -> tuple[list[dict[str, object]], int]:
    combined = [item for values in sets for item in values]
    return suppress_duplicates(combined, nms_iou=nms_iou, max_detections=max_detections)
