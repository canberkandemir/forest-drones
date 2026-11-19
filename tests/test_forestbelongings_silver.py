from __future__ import annotations

import numpy as np
import pytest
import torch

from forestpersons.forestbelongings_silver import (
    LogisticFilter,
    Standardizer,
    fit_binary_filter,
    geometry_features,
    matched_person_candidates,
    person_probabilities,
    silver_belonging_negatives,
)


def test_person_candidates_use_one_to_one_gt_matching() -> None:
    predictions = [
        {"box_xyxy": [0, 0, 10, 10], "score": 0.9},
        {"box_xyxy": [0, 0, 10, 10], "score": 0.8},
    ]
    matched = matched_person_candidates(predictions, [[0, 0, 10, 10]])
    assert len(matched) == 1
    assert matched[0]["score"] == 0.9


def test_silver_negative_excludes_people_and_crowd_and_deduplicates_object() -> None:
    predictions = [
        {"box_xyxy": [20, 20, 30, 30], "score": 0.8},
        {"box_xyxy": [20, 20, 30, 30], "score": 0.7},
        {"box_xyxy": [0, 0, 10, 10], "score": 0.9},
        {"box_xyxy": [40, 40, 50, 50], "score": 0.9},
    ]
    rows = silver_belonging_negatives(
        predictions,
        person_boxes=[[0, 0, 10, 10]],
        belonging_rows=[{"box_xyxy": [20, 20, 30, 30], "annotation_id": 7, "category": "bag"}],
        ignore_boxes=[[40, 40, 50, 50]],
    )
    assert len(rows) == 1
    assert rows[0]["score"] == 0.8
    assert rows[0]["silver_label_provenance"].startswith("belonging_overlap")


def test_geometry_features_and_train_only_standardization_are_finite() -> None:
    values = np.stack([
        geometry_features([0, 0, 10, 20], image_width=100, image_height=100),
        geometry_features([0, 0, 20, 10], image_width=100, image_height=100),
    ])
    standardizer = Standardizer.fit(values)
    assert np.isfinite(standardizer.transform(values)).all()
    with pytest.raises(ValueError):
        geometry_features([0, 0, 0, 1], image_width=100, image_height=100)


def test_logistic_training_is_finite_and_deterministic() -> None:
    features = np.asarray([[-1.0], [-0.5], [0.5], [1.0]], dtype=np.float32)
    labels = [0, 0, 1, 1]
    first, second = LogisticFilter(1), LogisticFilter(1)
    torch.manual_seed(4); first = LogisticFilter(1)
    torch.manual_seed(4); second = LogisticFilter(1)
    loss_first = fit_binary_filter(first, features, labels, epochs=30, learning_rate=0.1,
                                   weight_decay=0.0, seed=5)
    loss_second = fit_binary_filter(second, features, labels, epochs=30, learning_rate=0.1,
                                    weight_decay=0.0, seed=5)
    assert loss_first == pytest.approx(loss_second)
    assert person_probabilities(first, features)[-1] > person_probabilities(first, features)[0]
