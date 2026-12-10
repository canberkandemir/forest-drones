"""Unit tests for Phase 16C.6 box-constrained thermal pseudo-mask supervision."""

from __future__ import annotations

import numpy as np
import pytest

from forestpersons.segmentation.thermal_pseudo_masks import (
    build_thermal_box_or_pseudo_mask,
    otsu_threshold,
)


def test_otsu_separates_bimodal_thermal_signal() -> None:
    vals = np.concatenate([np.full(80, 0.15), np.full(40, 0.85)])
    thr = otsu_threshold(vals)
    assert 0.20 < thr < 0.80


def test_thermal_pseudo_mask_excludes_cold_box_corners_and_stays_inside_gt() -> None:
    img = np.full((100, 100), 0.15, dtype=np.float32)
    # Bright warm silhouette in center of box [20, 20, 60, 60] (bbox xywh = 20, 20, 40, 40)
    img[30:50, 32:48] = 0.90
    anns = [{"bbox": [20.0, 20.0, 40.0, 40.0]}]

    box_mask, box_stats = build_thermal_box_or_pseudo_mask(
        img, anns, (100, 100), mode="box_mask"
    )
    pseudo_mask, pseudo_stats = build_thermal_box_or_pseudo_mask(
        img, anns, (100, 100), mode="thermal_pseudo_mask"
    )

    assert box_stats["fill_ratio"] == pytest.approx(1.0)
    assert 0.15 <= pseudo_stats["fill_ratio"] <= 0.40
    # Zero pixels outside GT box
    assert float(pseudo_mask[:20, :].sum()) == 0.0
    assert float(pseudo_mask[60:, :].sum()) == 0.0
    # Center warm blob preserved
    assert float(pseudo_mask[35:45, 36:44].mean()) == pytest.approx(1.0)
    # Cold corner excluded
    assert float(pseudo_mask[21, 21]) == 0.0
