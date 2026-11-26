import pytest
import torch

from forestpersons.domain_adaptation import (
    MixedDomainDataset, assert_role_isolation, deterministic_replay_rows,
    nested_scene_balanced_rows, subset_coco,
)
from forestpersons.dinov3_detector import DINOv3MVRFCOSHead
from forestpersons.dinov3_detector import annotations_to_ground_truth
from scripts.train_dinov3_lora_mvr_fcos import load_online_mvr_initialization
from scripts.analyze_phase16a5_domain_adaptation import analyze, size_group


def rows(prefix, count, start=0):
    return [
        {"id": start + index, "file_name": f"{prefix}_{start + index:04d}_50.0.JPG", "width": 1280, "height": 1024}
        for index in range(count)
    ]


def test_nested_scene_budgets_are_reproducible_and_nested():
    source = rows("F1", 20) + rows("F2", 20, 100)
    first = nested_scene_balanced_rows(source, (5, 12, 25), seed=7)
    second = nested_scene_balanced_rows(source, (5, 12, 25), seed=7)
    assert [row["id"] for row in first[25]] == [row["id"] for row in second[25]]
    assert {row["id"] for row in first[5]} < {row["id"] for row in first[12]}
    assert {row["file_name"].split("_")[0] for row in first[12]} == {"F1", "F2"}


def test_protocol_roles_reject_scene_leakage():
    assert_role_isolation({"train": rows("F1", 2), "calibration": rows("F13", 2, 10)})
    with pytest.raises(ValueError, match="Scene leakage"):
        assert_role_isolation({"train": rows("F1", 2), "calibration": rows("F1", 2, 10)})


def test_split_local_image_ids_may_repeat_when_scenes_are_disjoint():
    assert_role_isolation({"train": rows("F1", 2), "calibration": rows("F13", 2)})


def test_subset_coco_recomputes_area_and_rejects_invalid_boxes():
    image = rows("F1", 1)[0]
    coco = {"images": [image], "annotations": [{"id": 1, "image_id": image["id"], "category_id": 1, "bbox": [1, 2, 3, 4], "area": 1}], "categories": [{"id": 1, "name": "person"}]}
    result = subset_coco(coco, [image])
    assert result["annotations"][0]["area"] == 12
    coco["annotations"][0]["bbox"][2] = 0
    with pytest.raises(ValueError, match="Invalid box"):
        subset_coco(coco, [image])


def test_online_frozen_checkpoint_initialization(tmp_path):
    source = DINOv3MVRFCOSHead()
    checkpoint = tmp_path / "source.pt"
    torch.save({
        "experiment": "frozen_vs_lora_full_mvr", "head": "mvr_fcos", "arm": "frozen",
        "head_state": source.state_dict(), "optimizer_steps": 10, "manifest_sha256": "abc",
    }, checkpoint)
    loaded, metadata = load_online_mvr_initialization(
        checkpoint, "frozen", torch.nn.Identity(), torch.device("cpu")
    )
    assert metadata["initialization_mode"] == "source_online_checkpoint"
    for key, value in source.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])


def test_missing_visibility_requires_explicit_opt_in():
    annotations = [{"id": 1, "bbox": [1, 2, 3, 4], "metadata": {}}]
    assert annotations_to_ground_truth(annotations) == []
    targets = annotations_to_ground_truth(annotations, require_visibility=False)
    assert targets[0]["box"] == [1.0, 2.0, 4.0, 6.0]
    assert targets[0]["visibility_level"] is None


def test_domain_adaptation_size_groups_use_longest_box_side():
    assert size_group({"width": 10, "height": 31}) == "tiny_lt32px"
    assert size_group({"width": 32, "height": 12}) == "small_32_64px"
    assert size_group({"width": 40, "height": 64}) == "large_ge64px"


def test_saved_prediction_diagnostics_separate_fp_types():
    ground_truth = {
        1: [
            {"box": [0, 0, 20, 20], "width": 20, "height": 20},
            {"box": [50, 50, 90, 90], "width": 40, "height": 40},
        ]
    }
    predictions = {
        1: [
            {"box": [0, 0, 20, 20], "confidence": 0.9},
            {"box": [0, 0, 20, 20], "confidence": 0.8},
            {"box": [45, 45, 65, 65], "confidence": 0.7},
            {"box": [100, 100, 110, 110], "confidence": 0.6},
        ]
    }
    result = analyze(ground_truth, predictions, threshold=0.5)
    operating = result["operating"]
    assert operating["true_positives"] == 1
    assert operating["duplicate_or_competing_fp_iou50"] == 1
    assert operating["mislocalized_fp_iou10_50"] == 1
    assert operating["background_fp_iou_lt10"] == 1
    assert result["by_size"]["tiny_lt32px"]["operating_recall"] == 1.0


def test_mixed_domain_dataset_records_domain_and_exposure():
    source = [{"image_id": 1}, {"image_id": 2}]
    target = [{"image_id": 3}]
    mixed = MixedDomainDataset(source, target)
    assert len(mixed) == 3
    assert [mixed[index]["domain"] for index in range(3)] == ["source", "source", "target"]
    assert source[0].get("domain") is None


def test_source_replay_is_deterministic_and_sequence_balanced():
    replay_rows = [
        {"image_id": index, "file_name": f"{sequence}/img_{index}.jpg"}
        for index, sequence in enumerate(["045"] * 4 + ["046"] * 4 + ["047"] * 4)
    ]
    annotations = [
        {"image_id": row["image_id"], "pose": "standing", "visibility_level": 40}
        for row in replay_rows
    ]
    first = deterministic_replay_rows(replay_rows, annotations, 6, seed=9)
    second = deterministic_replay_rows(replay_rows, annotations, 6, seed=9)
    assert first == second
    assert {row["file_name"].split("/")[0] for row in first} == {"045", "046", "047"}
