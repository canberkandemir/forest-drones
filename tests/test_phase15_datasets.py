import json
from pathlib import Path

from PIL import Image
import pytest

from forestpersons.phase15_datasets import (
    assert_disjoint_scenes,
    pop_filename_metadata,
    sha256_file,
    validate_pop_coco,
)
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction, evaluate_custom_metrics


def _fixture(tmp_path: Path):
    image_dir = tmp_path / "images"; image_dir.mkdir()
    Image.new("L", (20, 10), 7).save(image_dir / "T1_0000_30.5.JPG")
    coco = {
        "images": [{"id": 1, "file_name": "T1_0000_30.5.JPG", "width": 20, "height": 10}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 3, 4, 5], "area": 1.1, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    return image_dir, coco


def test_pop_filename_metadata():
    assert pop_filename_metadata("F13_0042_70.125.JPG") == {"scene_id": "F13", "frame_index": 42, "altitude_m": 70.125}
    with pytest.raises(ValueError):
        pop_filename_metadata("unknown.jpg")


def test_pop_validation_recomputes_bad_area(tmp_path):
    image_dir, coco = _fixture(tmp_path)
    result = validate_pop_coco(coco, image_dir, expected_scenes={"T1"})
    assert result["valid"]
    assert result["stored_area_recomputed"] == 1
    assert result["annotations"] == 1


def test_pop_validation_rejects_out_of_bounds(tmp_path):
    image_dir, coco = _fixture(tmp_path)
    coco["annotations"][0]["bbox"] = [19, 0, 2, 2]
    result = validate_pop_coco(coco, image_dir)
    assert not result["valid"]
    assert result["out_of_bounds_boxes"] == [1]


def test_pop_validation_rejects_exact_duplicate_images(tmp_path):
    image_dir, coco = _fixture(tmp_path)
    duplicate = image_dir / "T1_0001_30.5.JPG"
    duplicate.write_bytes((image_dir / "T1_0000_30.5.JPG").read_bytes())
    coco["images"].append({"id": 2, "file_name": duplicate.name, "width": 20, "height": 10})
    result = validate_pop_coco(coco, image_dir)
    assert not result["valid"]
    assert result["exact_duplicate_groups"] == [["T1_0000_30.5.JPG", "T1_0001_30.5.JPG"]]


def test_sha256_file_supports_checkpoint_provenance(tmp_path):
    artifact = tmp_path / "checkpoint.pt"
    artifact.write_bytes(b"phase15")
    assert sha256_file(artifact) == "dde288b4eccd6c07ed29f9c1be6d8ea603f8bde756898b07bf152828309fbe48"


def test_phase15_config_requires_online_wandb():
    config_path = Path(__file__).parents[1] / "configs" / "phase15_cross_dataset_generalization_20261120.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["wandb"] == {
        "project": "logxy",
        "group": "phase15_cross_dataset_generalization",
        "mode": "online",
    }


def test_scene_disjointness():
    assert_disjoint_scenes({"F13", "F14"}, {"T1", "T2"})
    with pytest.raises(ValueError, match="Scene leakage"):
        assert_disjoint_scenes({"F13"}, {"F13", "T1"})


def test_operating_metrics_include_gt_without_visibility():
    gt = {1: [EvaluationGroundTruth(1, 1, [0, 0, 10, 10], visibility_level=None)]}
    predictions = {1: [EvaluationPrediction(1, [0, 0, 10, 10], 0.9)]}
    result = evaluate_custom_metrics(gt, predictions, [1], 0.5)
    assert result["overall"]["ground_truth"] == 1
    assert result["overall"]["true_positives"] == 1
    assert result["by_visibility"] == {}
    predictions[1].append(EvaluationPrediction(1, [10, 0, 20, 10], 0.8))
    result = evaluate_custom_metrics(gt, predictions, [1], 0.5)
    assert result["overall"]["false_positives"] == 1
    assert result["by_visibility"] == {}
