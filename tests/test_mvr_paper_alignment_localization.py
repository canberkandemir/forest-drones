import math

from scripts.analyze_mvr_paper_alignment_localization import (
    box_geometry,
    localization_oracle,
    project_size_group,
    size_group,
    spearman,
)


def test_box_geometry_identical_and_scaled_boxes() -> None:
    identical = box_geometry([10.0, 20.0, 30.0, 60.0], [10.0, 20.0, 30.0, 60.0])
    assert identical["center_error_gt_diagonal"] == 0.0
    assert identical["width_ratio"] == 1.0
    assert identical["height_ratio"] == 1.0
    assert identical["area_ratio"] == 1.0
    scaled = box_geometry([0.0, 0.0, 10.0, 20.0], [0.0, 0.0, 20.0, 10.0])
    assert scaled["width_ratio"] == 2.0
    assert scaled["height_ratio"] == 0.5
    assert scaled["area_ratio"] == 1.0
    assert math.isfinite(scaled["center_error_gt_diagonal"])


def test_localization_oracle_preserves_scores_backgrounds_and_duplicates() -> None:
    gt = {1: [{"box": [0.0, 0.0, 10.0, 10.0]}]}
    predictions = {1: [
        {"box": [1.0, 1.0, 9.0, 9.0], "score": 0.8},
        {"box": [2.0, 2.0, 8.0, 8.0], "score": 0.7},
        {"box": [20.0, 20.0, 30.0, 30.0], "score": 0.6},
    ]}
    converted = localization_oracle(gt, predictions, minimum_overlap=0.1)[1]
    assert len(converted) == 3
    assert converted[0]["box"] == gt[1][0]["box"]
    assert converted[1]["box"] == gt[1][0]["box"]
    assert converted[2]["box"] == predictions[1][2]["box"]
    assert [row["score"] for row in converted] == [0.8, 0.7, 0.6]


def test_size_bins_and_spearman() -> None:
    assert size_group(32.0**2 - 1) == "small"
    assert size_group(32.0**2) == "medium"
    assert size_group(96.0**2) == "large"
    assert project_size_group(40.0, 95.0) == "small_lt96"
    assert project_size_group(96.0, 120.0) == "medium_96_192"
    assert project_size_group(192.0, 80.0) == "large_ge192"
    assert math.isclose(spearman([1, 2, 3], [10, 20, 30]), 1.0)
    assert math.isclose(spearman([1, 2, 3], [30, 20, 10]), -1.0)
