"""Deterministic box-constrained thermal silhouette pseudo-masks for causal U-Net testing."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def otsu_threshold(values: np.ndarray) -> float:
    """Compute classic 1D Otsu threshold on finite float values in [0, 1]."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size < 2:
        return float(flat[0]) if flat.size else 0.5
    lo, hi = float(flat.min()), float(flat.max())
    if hi - lo < 1e-8:
        return lo
    hist, edges = np.histogram(flat, bins=64, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    max_val = float(between.max())
    best_bins = np.flatnonzero(between >= max_val - 1e-12)
    return float(centers[best_bins].mean())


def _elliptical_mask(height: int, width: int) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    ry = max(height / 2.0, 1.0)
    rx = max(width / 2.0, 1.0)
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0


def build_thermal_box_or_pseudo_mask(
    thermal_gray_01: np.ndarray,
    annotations: Sequence[dict[str, Any]],
    source_size: tuple[int, int],
    *,
    mode: str = "box_mask",
    min_fill: float = 0.15,
    max_fill: float = 0.95,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build either solid rectangular box masks or Otsu thermal silhouette pseudo-masks.

    Strictly constrained inside ground-truth boxes; zero pixels outside GT boxes
    are ever marked positive.
    """
    if mode not in ("box_mask", "thermal_pseudo_mask"):
        raise ValueError(f"Unsupported mask mode: {mode!r}")
    target_h, target_w = thermal_gray_01.shape
    source_w, source_h = source_size
    scale_x = target_w / source_w
    scale_y = target_h / source_h

    mask = np.zeros((target_h, target_w), dtype=np.float32)
    box_pixels = 0
    fg_pixels = 0
    fallbacks = 0
    box_count = 0

    for ann in annotations:
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        left = max(0, min(target_w, math.floor(x * scale_x)))
        top = max(0, min(target_h, math.floor(y * scale_y)))
        right = max(0, min(target_w, math.ceil((x + w) * scale_x)))
        bottom = max(0, min(target_h, math.ceil((y + h) * scale_y)))
        if right <= left or bottom <= top:
            continue

        box_count += 1
        bh, bw = bottom - top, right - left
        box_area = bh * bw
        box_pixels += box_area

        if mode == "box_mask":
            mask[top:bottom, left:right] = 1.0
            fg_pixels += box_area
            continue

        patch = thermal_gray_01[top:bottom, left:right]
        if bh < 4 or bw < 4 or float(patch.max() - patch.min()) < 0.03:
            sub = _elliptical_mask(bh, bw)
            fallbacks += 1
        else:
            # Determine contrast polarity by comparing center region vs border ring
            cy0, cy1 = max(1, bh // 4), min(bh - 1, (3 * bh) // 4)
            cx0, cx1 = max(1, bw // 4), min(bw - 1, (3 * bw) // 4)
            center_mean = float(patch[cy0:cy1, cx0:cx1].mean())
            border_mask = np.ones((bh, bw), dtype=bool)
            border_mask[1:-1, 1:-1] = False
            border_mean = float(patch[border_mask].mean())
            thr = otsu_threshold(patch)
            sub = (patch >= thr) if center_mean >= border_mean else (patch <= thr)
            fill = float(sub.mean())
            if fill < min_fill or fill > max_fill:
                sub = _elliptical_mask(bh, bw)
                fallbacks += 1

        mask[top:bottom, left:right] = np.maximum(
            mask[top:bottom, left:right], sub.astype(np.float32)
        )
        fg_pixels += int(sub.sum())

    return mask, {
        "boxes": float(box_count),
        "box_pixels": float(box_pixels),
        "foreground_pixels": float(fg_pixels),
        "fill_ratio": float(fg_pixels / box_pixels) if box_pixels else 0.0,
        "fallbacks": float(fallbacks),
    }
