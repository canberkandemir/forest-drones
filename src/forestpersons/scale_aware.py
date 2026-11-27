"""Deterministic training-only scale transforms for bounded detection pilots."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image


def size_group(box: Sequence[float]) -> str:
    longest = max(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))
    return "tiny_lt32px" if longest < 32 else ("small_32_64px" if longest < 64 else "large_ge64px")


def patch_compatible_short_side(base: int, factor: float, patch_size: int = 16) -> int:
    if base <= 0 or factor <= 0 or patch_size <= 0:
        raise ValueError("base, factor and patch_size must be positive")
    return max(patch_size, int(round(base * factor / patch_size)) * patch_size)


def deterministic_scale_factor(
    factors: Sequence[float], *, seed: int, epoch: int, sample_key: str
) -> float:
    if not factors or any(value <= 0 for value in factors):
        raise ValueError("Scale factors must be non-empty and positive")
    digest = hashlib.sha256(f"{seed}|{epoch}|{sample_key}".encode()).digest()
    return float(factors[int.from_bytes(digest[:8], "big") % len(factors)])


@dataclass(frozen=True)
class CropConfig:
    eligible_longest_side: float = 32.0
    min_crop_side: int = 256
    context_multiplier: float = 8.0
    min_intersection_retained: float = 0.5


def object_centric_crop(
    image: Image.Image,
    ground_truth: list[dict[str, Any]],
    *,
    config: CropConfig,
    seed: int,
    epoch: int,
    sample_key: str,
) -> tuple[Image.Image, list[dict[str, Any]], dict[str, Any]]:
    """Crop around one tiny GT or safely return the original image.

    Every intersecting annotation is clipped and retained. The transform is
    rejected when it would retain too little of any intersecting person.
    """

    eligible = [
        row for row in ground_truth
        if max(row["box"][2] - row["box"][0], row["box"][3] - row["box"][1])
        < config.eligible_longest_side
    ]
    if not eligible:
        return image, ground_truth, {"applied": False, "reason": "no_eligible_gt"}
    digest = hashlib.sha256(f"{seed}|{epoch}|{sample_key}|crop".encode()).digest()
    selected = eligible[int.from_bytes(digest[:8], "big") % len(eligible)]
    x1, y1, x2, y2 = map(float, selected["box"])
    side = int(round(max(config.min_crop_side, config.context_multiplier * max(x2 - x1, y2 - y1))))
    side = min(side, image.width, image.height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(0, int(round(cx - side / 2))), image.width - side)
    top = min(max(0, int(round(cy - side / 2))), image.height - side)
    right, bottom = left + side, top + side
    transformed: list[dict[str, Any]] = []
    for row in ground_truth:
        gx1, gy1, gx2, gy2 = map(float, row["box"])
        ix1, iy1 = max(gx1, left), max(gy1, top)
        ix2, iy2 = min(gx2, right), min(gy2, bottom)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if intersection == 0:
            continue
        area = max(1e-12, (gx2 - gx1) * (gy2 - gy1))
        retained = intersection / area
        if retained < config.min_intersection_retained:
            return image, ground_truth, {"applied": False, "reason": "unsafe_truncation"}
        copied = dict(row)
        copied["box"] = [ix1 - left, iy1 - top, ix2 - left, iy2 - top]
        copied["original_box"] = list(row["box"])
        transformed.append(copied)
    if not transformed:
        raise RuntimeError("Eligible crop unexpectedly contains no targets")
    return image.crop((left, top, right, bottom)), transformed, {
        "applied": True,
        "reason": "eligible_tiny_gt",
        "crop_xyxy": [left, top, right, bottom],
        "targets": len(transformed),
        "original_size": [image.width, image.height],
    }
