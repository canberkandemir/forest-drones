"""Unit tests for Phase 16C.5 thermal SAHI tiled inference helpers."""

from __future__ import annotations

import pytest

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.thermal_sahi import (
    build_tile_boxes,
    compute_size_and_coverage_metrics,
    map_tile_detections,
    merge_detections_nms,
)


def test_build_tile_boxes_covers_full_image_with_overlap() -> None:
    tiles = build_tile_boxes(1280, 1024, grid_x=2, grid_y=2, overlap=0.20)
    assert len(tiles) == 4
    assert min(t[0] for t in tiles) == 0
    assert min(t[1] for t in tiles) == 0
    assert max(t[2] for t in tiles) == 1280
    assert max(t[3] for t in tiles) == 1024
    # Horizontal and vertical overlap exist
    assert tiles[0][2] > tiles[1][0]
    assert tiles[0][3] > tiles[2][1]


def test_map_and_merge_deduplicates_overlapping_tile_boxes() -> None:
    mapped_a = map_tile_detections(
        [{"box": [500.0, 400.0, 520.0, 424.0], "confidence": 0.90}],
        (0, 0, 700, 600),
        1280,
        1024,
    )
    mapped_b = map_tile_detections(
        [{"box": [100.0, 400.0, 120.0, 424.0], "confidence": 0.75}],
        (400, 0, 1280, 600),
        1280,
        1024,
    )
    merged = merge_detections_nms(mapped_a + mapped_b, iou_threshold=0.50)
    assert len(merged) == 1
    assert merged[0]["confidence"] == pytest.approx(0.90)
    assert merged[0]["box"] == [500.0, 400.0, 520.0, 424.0]


def test_size_stratified_metrics_bins_tiny_medium_large() -> None:
    gt = {
        1: [
            EvaluationGroundTruth(1, 1, [10.0, 10.0, 26.0, 30.0]),      # tiny (max side 20)
            EvaluationGroundTruth(1, 2, [100.0, 100.0, 150.0, 160.0]),  # medium (max side 60)
            EvaluationGroundTruth(1, 3, [200.0, 200.0, 320.0, 320.0]),  # large (max side 120)
        ]
    }
    preds = {
        1: [
            EvaluationPrediction(1, [10.0, 10.0, 26.0, 30.0], 0.85),
            EvaluationPrediction(1, [200.0, 200.0, 320.0, 320.0], 0.40),
        ]
    }
    res = compute_size_and_coverage_metrics(gt, preds, [1], threshold=0.50)
    assert res["bins"]["tiny_lt32"]["recall"] == pytest.approx(1.0)
    assert res["bins"]["medium_32_96"]["recall"] == pytest.approx(0.0)
    assert res["bins"]["large_ge96"]["recall"] == pytest.approx(0.0)
    assert res["bins"]["large_ge96"]["cov75_fraction"] == pytest.approx(1.0)
