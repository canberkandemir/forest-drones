from __future__ import annotations

from forestpersons.dinov3_detector import PreprocessInfo, build_fcos_targets
from scripts.audit_mvr_fcos_positive_assignment import (
    assign_image,
    preprocess_info,
    regression_top4_projection,
)


def info64() -> PreprocessInfo:
    return PreprocessInfo(64, 64, 64, 64, 1.0, 4, 4)


def gt(annotation_id: int, box: list[float], visibility: int = 20) -> dict:
    return {
        "annotation_id": annotation_id,
        "box": box,
        "visibility_level": visibility,
        "pose": "standing",
    }


def test_manifest_geometry_reproduces_patch_grid_rounding() -> None:
    info = preprocess_info(1920, 1080, 672)
    assert (info.resized_width, info.resized_height) == (1200, 672)
    assert (info.grid_width, info.grid_height) == (75, 42)
    assert info.scale_x == 1200 / 1920
    assert info.scale_y == 672 / 1080


def test_audit_reproduces_production_positive_and_overwrite_counts() -> None:
    ground_truth = [
        gt(1, [0.0, 0.0, 64.0, 64.0], 100),
        gt(2, [20.0, 20.0, 44.0, 44.0], 20),
    ]
    records, stats = assign_image(ground_truth, info64())
    _classification, _boxes, _centerness, mask, production = build_fcos_targets(
        ground_truth, info64()
    )
    assert stats["positive_cells"] == int(mask.sum()) == production["positive_cells"]
    assert stats["multi_gt_overwrites"] == production["multi_gt_overwrites"] == 4
    assert records[1]["positive_locations"] == 4
    assert records[1]["contested_candidates"] == 4


def test_regular_positive_targets_decode_exactly() -> None:
    records, _stats = assign_image([gt(1, [8.0, 8.0, 56.0, 56.0])], info64())
    assert records[0]["positive_locations"] == 4
    assert records[0]["min_target_decode_iou"] == 1.0
    assert records[0]["max_target_decode_iou"] == 1.0


def test_tiny_fallback_is_positive_but_target_is_geometrically_imperfect() -> None:
    records, stats = assign_image([gt(1, [1.0, 1.0, 5.0, 5.0])], info64())
    record = records[0]
    assert stats["center_fallbacks"] == 1
    assert record["used_center_fallback"]
    assert record["positive_locations"] == 1
    assert 0.0 < record["min_target_decode_iou"] < 1.0


def test_smaller_gt_wins_shared_locations_regardless_of_larger_owner() -> None:
    records, _stats = assign_image(
        [gt(1, [0.0, 0.0, 64.0, 64.0]), gt(2, [20.0, 20.0, 44.0, 44.0])],
        info64(),
    )
    assert records[0]["candidate_locations_lost"] == 4
    assert records[1]["candidate_locations_lost"] == 0
    assert records[1]["positive_locations"] == 4


def test_top4_projection_uses_final_owned_locations_without_new_zero_gt() -> None:
    records = [
        {"positive_locations": 9},
        {"positive_locations": 3},
        {"positive_locations": 1},
        {"positive_locations": 0},
    ]
    projection = regression_top4_projection(records)
    assert projection["original_regression_locations"] == 13
    assert projection["projected_regression_locations"] == 8
    assert projection["projected_mean_per_gt"] == 2.0
    assert projection["zero_regression_gt"] == 1
