from __future__ import annotations

import numpy as np
import pytest
import json
from pathlib import Path

from forestpersons.forestbelongings_hard_negative import (
    TrainOnlyStandardizer,
    build_development_records,
    candidate_feature_vector,
    confidence_stratum,
    deduplicate_candidates,
    select_retention_threshold,
    stratified_review_sample,
)


def _annotations() -> dict:
    return {
        "images": [
            {"id": 1, "file_name": "001_20260101_Forest_AM_Team1_EO_Belongings_Spot1/a.jpg", "width": 100, "height": 80},
            {"id": 2, "file_name": "002_20260102_Forest_AM_Team1_EO_Belongings_Spot2/b.jpg", "width": 100, "height": 80},
            {"id": 3, "file_name": "003_20260103_Forest_AM_Team1_EO_Belongings_Spot3/c.jpg", "width": 100, "height": 80},
        ],
        "annotations": [],
        "categories": [],
    }


def test_development_records_are_group_disjoint_and_protected() -> None:
    groups = {
        "training": ["20260101_forest_am_team1_eo_belongings_spot1"],
        "calibration": ["20260102_forest_am_team1_eo_belongings_spot2"],
        "development_evaluation": ["20260103_forest_am_team1_eo_belongings_spot3"],
    }
    result = build_development_records(_annotations(), [], groups)
    assert {split: len(rows) for split, rows in result.items()} == {
        "training": 1, "calibration": 1, "development_evaluation": 1,
    }
    assert result["training"][0]["sample_key"] == "train:1"
    with pytest.raises(ValueError, match="overlap protected evaluation"):
        build_development_records(
            _annotations(), [{"acquisition_group": groups["training"][0],
                              "primary_evaluation_eligible": True}], groups,
        )


def test_candidate_features_are_inference_only_and_finite() -> None:
    features = candidate_feature_vector([10, 20, 30, 60], 0.75,
                                        image_width=100, image_height=80)
    assert features.shape == (5,)
    assert np.isfinite(features).all()
    assert features[0] == pytest.approx(0.75)


def test_standardizer_uses_fitted_training_statistics_only() -> None:
    train = np.asarray([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
    evaluation = np.asarray([[100.0, 200.0]], dtype=np.float32)
    standardizer = TrainOnlyStandardizer.fit(train)
    transformed = standardizer.transform(evaluation)
    assert standardizer.mean.tolist() == [1.0, 3.0]
    assert transformed[0, 0] == pytest.approx(99.0)


def test_candidate_deduplication_keeps_highest_score() -> None:
    rows = [
        {"model_id": "frozen", "sample_key": "train:1", "box_xyxy": [1, 2, 3, 4], "score": 0.5},
        {"model_id": "frozen", "sample_key": "train:1", "box_xyxy": [1, 2, 3, 4], "score": 0.8},
        {"model_id": "lora", "sample_key": "train:1", "box_xyxy": [1, 2, 3, 4], "score": 0.7},
    ]
    result = deduplicate_candidates(rows)
    assert len(result) == 2
    assert max(row["score"] for row in result if row["model_id"] == "frozen") == 0.8


def test_stratified_review_sampling_is_deterministic_and_size_bounded() -> None:
    rows = []
    for index, score in enumerate((0.01, 0.2, 0.7, 0.8), 1):
        rows.append({
            "detection_id": f"d{index}", "model_id": "frozen",
            "sample_key": f"train:{index}", "automatic_outcome": "person_tp",
            "belonging_category": None,
            "confidence_stratum": confidence_stratum("frozen", score),
            "detector_agreement": index % 2 == 0,
        })
    first = stratified_review_sample(rows, maximum=3)
    second = stratified_review_sample(reversed(rows), maximum=3)
    assert [row["detection_id"] for row in first] == [row["detection_id"] for row in second]
    assert len(first) == 3
    assert {row["confidence_stratum"] for row in first}.issubset(
        {"low", "medium", "high"}
    )


def test_calibration_selects_maximum_suppression_at_recall_floor() -> None:
    result = select_retention_threshold(
        [1, 1, 0, 0], [0.9, 0.8, 0.7, 0.1], minimum_person_recall=1.0
    )
    assert result["threshold"] == pytest.approx(0.8)
    assert result["person_recall"] == 1.0
    assert result["negative_suppression"] == 1.0


def test_phase10d_wandb_and_filter_gate_configuration() -> None:
    repository = Path(__file__).resolve().parents[1]
    config = json.loads(
        (repository / "configs/phase10d_forestbelongings_hard_negative_20261119.json").read_text()
    )
    assert config["wandb"]["project"] == "logxy"
    assert config["wandb"]["group"] == "phase10d_hard_negative_filtering"
    assert config["wandb"]["online_required_for_actual_inference_training_evaluation"] is True
    assert config["wandb"]["upload_media_or_artifacts"] is False
    assert config["filter"]["trained"] is False
    stratified_review_sample,
