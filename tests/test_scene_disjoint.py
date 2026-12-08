import pytest

from forestpersons.scene_disjoint import (
    aggregate_group_counts,
    bootstrap_group_gap,
    construct_controlled_partitions,
    generalization_gap,
    overlap_matrix,
    verified_group,
)


def fixture_items(groups=70, images=35):
    rows = []
    image_id = 1
    for group_index in range(groups):
        group = f"{group_index:03d}_FPV_Person_summer_forest"
        for frame in range(images):
            rows.append({
                "image_id": image_id,
                "file_name": f"{group}/{group}-{frame:04d}.jpg",
                "folder": group,
                "annotation_count": 1,
                "visibilities": [20, 40, 70, 100][frame % 4:frame % 4 + 1],
                "poses": [["lying", "sitting", "standing"][frame % 3]],
                "season": "summer",
            })
            image_id += 1
    return rows


def test_verified_group_uses_released_folder_only():
    assert verified_group({"file_name": "012_FPV_Person_summer_forest/x.jpg"}) == "012_FPV_Person_summer_forest"


def test_partition_construction_is_deterministic_and_isolated():
    first = construct_controlled_partitions(fixture_items(), seed=17, balance_trials=20)
    second = construct_controlled_partitions(fixture_items(), seed=17, balance_trials=20)
    assert first["partition_digest"] == second["partition_digest"]
    partitions = first["partitions"]
    assert {name: len(rows) for name, rows in partitions.items()} == {
        "image_disjoint_train400": 400,
        "scene_disjoint_train400": 400,
        "calibration100": 100,
        "locked_evaluation200": 200,
    }
    matrix = overlap_matrix(partitions)
    lookup = {(row["partition_a"], row["partition_b"]): row for row in matrix}
    assert lookup[("image_disjoint_train400", "locked_evaluation200")]["filename_overlap"] == 0
    assert lookup[("image_disjoint_train400", "locked_evaluation200")]["group_overlap"] == 20
    assert lookup[("scene_disjoint_train400", "locked_evaluation200")]["group_overlap"] == 0
    assert lookup[("calibration100", "locked_evaluation200")]["group_overlap"] == 0


def test_generalization_gap_direction_is_scene_minus_image():
    image = {"AP": .4, "AP75": .3, "recall": .8, "R20": .6, "R40": .7, "FP_per_image": .4}
    scene = {"AP": .3, "AP75": .2, "recall": .7, "R20": .4, "R40": .6, "FP_per_image": .5}
    gap = generalization_gap(image, scene)
    assert gap["AP"] == pytest.approx(-0.1)
    assert gap["R20"] == pytest.approx(-0.2)
    assert gap["FP_per_image"] == pytest.approx(0.1)


def test_group_aggregation_and_paired_bootstrap_use_group_counts():
    image = [
        {"group": "a", "images": 2, "ground_truth": 4, "true_positives": 3, "false_positives": 1},
        {"group": "b", "images": 3, "ground_truth": 6, "true_positives": 3, "false_positives": 2},
    ]
    scene = [
        {"group": "a", "images": 2, "ground_truth": 4, "true_positives": 2, "false_positives": 2},
        {"group": "b", "images": 3, "ground_truth": 6, "true_positives": 2, "false_positives": 3},
    ]
    pooled = aggregate_group_counts(image)
    assert pooled["recall"] == pytest.approx(0.6)
    assert pooled["fp_per_image"] == pytest.approx(0.6)
    result = bootstrap_group_gap(image, scene, seed=7, iterations=100)
    assert result["recall"]["estimate"] < 0
    assert result["fp_per_image"]["estimate"] > 0
