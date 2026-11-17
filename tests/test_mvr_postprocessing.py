import numpy as np
import pytest
import torch

from forestpersons.dinov3_detector import PreprocessInfo, decode_fcos_predictions
from forestpersons.mvr_postprocessing import (
    PREDECLARED_CONFIGS,
    PostprocessConfig,
    candidate_scores,
    decode_raw_candidate_arrays,
    postprocess_all_grid_candidate_scores,
    postprocess_candidate_scores,
    postprocess_candidates,
)


def _info() -> PreprocessInfo:
    return PreprocessInfo(
        original_width=64, original_height=32, resized_width=64, resized_height=32,
        scale=1.0, grid_width=4, grid_height=2,
    )


def test_raw_decode_reconstructs_canonical_baseline() -> None:
    torch.manual_seed(4)
    logits = torch.randn(2, 4)
    raw_box = torch.randn(2, 4, 4)
    center = torch.randn(2, 4)
    raw = decode_raw_candidate_arrays(logits, raw_box, center, _info())
    result = postprocess_candidates(
        raw["boxes"], raw["class_scores"], raw["centerness_scores"], PREDECLARED_CONFIGS[0]
    )
    expected = decode_fcos_predictions(logits, raw_box, center, _info(), conf_threshold=0.001)
    assert len(result["scores"]) == len(expected)
    assert np.allclose(result["boxes"], np.asarray([row["box"] for row in expected]), atol=1e-5)
    assert np.allclose(result["scores"], np.asarray([row["confidence"] for row in expected]), atol=1e-6)


def test_all_grid_decode_reconstructs_topk_before_validity_filtering() -> None:
    logits = torch.tensor([[8.0, 6.0, 7.0]])
    center = torch.tensor([[8.0, 6.0, 7.0]])
    raw_box = torch.tensor([[[-20.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]])
    info = PreprocessInfo(
        original_width=16, original_height=16, resized_width=16, resized_height=16,
        scale=1.0, grid_width=3, grid_height=1,
    )
    raw = decode_raw_candidate_arrays(logits, raw_box, center, info, include_invalid=True)
    assert len(raw["boxes"]) == 3
    assert raw["nms_boxes"].shape == raw["boxes"].shape
    assert raw["valid_mask"].tolist() == [True, True, False]
    scores = np.sqrt(raw["class_scores"] * raw["centerness_scores"])
    result = postprocess_all_grid_candidate_scores(
        raw["boxes"], scores, raw["valid_mask"],
        PostprocessConfig("top2", topk=2, nms_iou=0.5),
        selection_boxes_array=raw["nms_boxes"],
    )
    expected = decode_fcos_predictions(
        logits, raw_box, center, info, conf_threshold=0.001, nms_threshold=0.5, topk=2,
    )
    assert result["topk_pre_valid_count"] == 2
    assert len(result["boxes"]) == len(expected) == 1
    assert np.allclose(result["boxes"], np.asarray([row["box"] for row in expected]))


def test_scoring_formulas_are_finite_and_change_ranking() -> None:
    boxes = torch.tensor([[0, 0, 5, 5], [0, 0, 6, 6]], dtype=torch.float32)
    cls = torch.tensor([0.9, 0.6])
    center = torch.tensor([0.1, 0.8])
    baseline = candidate_scores(boxes, cls, center, "sqrt_cls_center")
    class_only = candidate_scores(boxes, cls, center, "class_only")
    assert torch.isfinite(baseline).all() and torch.isfinite(class_only).all()
    assert int(torch.argmax(baseline)) != int(torch.argmax(class_only))


def test_all_predeclared_configs_return_valid_indices() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32)
    cls = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    center = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    for config in PREDECLARED_CONFIGS:
        result = postprocess_candidates(boxes, cls, center, config)
        assert len(result["boxes"]) == len(result["scores"]) == len(result["indices"])
        assert np.isfinite(result["scores"]).all()
        assert set(result["indices"].tolist()) <= {0, 1, 2}


def test_external_scores_preserve_canonical_nms_path() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32)
    cls = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    center = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    config = PREDECLARED_CONFIGS[0]
    expected = postprocess_candidates(boxes, cls, center, config)
    scores = np.sqrt(cls * center)
    observed = postprocess_candidate_scores(boxes, scores, config)
    assert np.array_equal(observed["indices"], expected["indices"])
    assert np.allclose(observed["scores"], expected["scores"])


def test_external_scores_reject_invalid_shapes_and_nonfinite_values() -> None:
    config = PREDECLARED_CONFIGS[0]
    boxes = np.asarray([[0, 0, 10, 10]], dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        postprocess_candidate_scores(boxes, np.asarray([[0.5]], dtype=np.float32), config)
    with pytest.raises(ValueError, match="non-finite"):
        postprocess_candidate_scores(boxes, np.asarray([np.nan], dtype=np.float32), config)
