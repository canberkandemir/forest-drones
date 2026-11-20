from __future__ import annotations

from types import SimpleNamespace

from forestpersons.evaluation import EvaluationPrediction
from scripts.evaluate_phase13_frozen_label_efficiency import prediction_maps


def test_phase13_prediction_maps_preserve_empty_images() -> None:
    samples = [
        SimpleNamespace(image_id=1, annotations=[]),
        SimpleNamespace(image_id=2, annotations=[]),
    ]
    gt, pred, image_ids = prediction_maps(
        samples, [EvaluationPrediction(1, [0.0, 0.0, 2.0, 2.0], 0.5)]
    )
    assert image_ids == [1, 2]
    assert gt == {1: [], 2: []}
    assert len(pred[1]) == 1
    assert pred[2] == []
