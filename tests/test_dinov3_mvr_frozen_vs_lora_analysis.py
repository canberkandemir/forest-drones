from scripts.analyze_dinov3_mvr_frozen_vs_lora import (
    best_candidate,
    build_per_gt_rows,
    miss_reason,
    load_ground_truth,
    per_image_rows,
)

import json


def _gt(annotation_id: int, box: list[float], visibility: int = 20) -> dict:
    return {
        "annotation_id": annotation_id,
        "image_id": 1,
        "box": box,
        "visibility_level": visibility,
        "pose": "standing",
        "width": box[2] - box[0],
        "height": box[3] - box[1],
        "area": (box[2] - box[0]) * (box[3] - box[1]),
    }


def test_best_candidate_uses_iou_not_score() -> None:
    gt = _gt(10, [0, 0, 10, 10])
    candidates = [
        {"source_index": 0, "box": [0, 0, 5, 5], "score": 0.99},
        {"source_index": 1, "box": [0, 0, 10, 10], "score": 0.20},
    ]
    result = best_candidate(gt, candidates)
    assert result is not None
    assert result["source_index"] == 1
    assert result["iou"] == 1.0


def test_miss_reason_categories() -> None:
    assert miss_reason(False, None, 0.5) == "no_useful_saved_post_nms_candidate"
    assert miss_reason(False, {"iou": 0.2, "score": 0.9}, 0.5) == "localization_below_iou50"
    assert miss_reason(False, {"iou": 0.7, "score": 0.4}, 0.5) == "confidence_below_threshold"
    assert miss_reason(False, {"iou": 0.7, "score": 0.8}, 0.5) == "one_to_one_competition"
    assert miss_reason(True, None, 0.5) == "detected"


def test_paired_outcomes_use_same_one_to_one_matching() -> None:
    ground_truth = {1: [_gt(10, [0, 0, 10, 10]), _gt(11, [20, 0, 30, 10], 40)]}
    frozen = {1: [{"source_index": 0, "box": [0, 0, 10, 10], "score": 0.8}]}
    lora = {1: [{"source_index": 1, "box": [20, 0, 30, 10], "score": 0.8}]}
    rows, _ = build_per_gt_rows(ground_truth, frozen, lora, 0.5, 0.5)
    assert [row["paired_outcome"] for row in rows] == ["frozen_only", "lora_only"]
    summary = per_image_rows(rows, {1: {"file_name": "scene/frame.jpg"}})
    assert summary[0]["frozen_true_positives"] == 1
    assert summary[0]["lora_true_positives"] == 1


def test_load_ground_truth_accepts_thermal_top_level_metadata(tmp_path) -> None:
    annotations = tmp_path / "annotations.json"
    manifest = tmp_path / "manifest.json"
    annotations.write_text(json.dumps({"annotations": [{
        "id": 7, "image_id": 3, "bbox": [1, 2, 4, 5],
        "visibility_level": 40, "pose": "lying",
    }]}))
    manifest.write_text(json.dumps({"images": [{"image_id": 3, "file_name": "frame.jpg"}]}))
    ground_truth, _ = load_ground_truth(annotations, manifest)
    assert ground_truth[3][0]["visibility_level"] == 40
    assert ground_truth[3][0]["pose"] == "lying"
