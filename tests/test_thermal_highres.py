import torch

from forestpersons.dinov3_detector import (
    DINOv3FCOSHead,
    PreprocessInfo,
    build_fcos_targets,
    decode_fcos_predictions,
)
from forestpersons.thermal_highres import (
    ThermalHighResolutionFCOS,
    load_compatible_fcos_predictors,
)


def _info() -> PreprocessInfo:
    return PreprocessInfo(80, 64, 80, 64, 1.0, 5, 4)


def test_stride8_shapes_and_context_alignment() -> None:
    image = torch.randn(1, 3, 64, 80)
    context = torch.randn(4, 5, 384)
    for enabled in (False, True):
        model = ThermalHighResolutionFCOS(use_mvr_context=enabled)
        classification, boxes, centerness = model(image, context if enabled else None)
        assert classification.shape == (8, 10)
        assert boxes.shape == (8, 10, 4)
        assert centerness.shape == (8, 10)


def test_tiny_and_boundary_boxes_receive_valid_stride8_targets() -> None:
    targets = [
        {"box": [0.0, 0.0, 7.0, 11.0]},
        {"box": [71.0, 51.0, 80.0, 64.0]},
    ]
    classification, boxes, centerness, positive, stats = build_fcos_targets(
        targets, _info(), stride=8, grid_height=8, grid_width=10
    )
    assert stats["annotations_with_positive"] == 2
    assert int(positive.sum()) >= 2
    assert torch.isfinite(boxes[positive]).all()
    assert torch.isfinite(centerness[positive]).all()
    assert classification[positive].eq(1).all()


def test_stride8_decode_respects_original_coordinate_boundaries() -> None:
    logits = torch.full((8, 10), -20.0)
    logits[0, 0] = 20.0
    raw = torch.zeros((8, 10, 4))
    center = torch.full((8, 10), -20.0)
    center[0, 0] = 20.0
    rows = decode_fcos_predictions(logits, raw, center, _info(), 0.1, 0.5, 10, stride=8)
    assert len(rows) == 1
    x1, y1, x2, y2 = rows[0]["box"]
    assert 0 <= x1 < x2 <= 79
    assert 0 <= y1 < y2 <= 63


def test_gradients_reach_detail_context_and_detection_layers() -> None:
    model = ThermalHighResolutionFCOS(use_mvr_context=True)
    output = model(torch.randn(1, 3, 64, 80), torch.randn(4, 5, 384))
    sum(value.float().mean() for value in output).backward()
    groups = (model.detail, model.context_projection, model.fusion, model.fcos)
    assert all(any(p.grad is not None and torch.isfinite(p.grad).all() for p in group.parameters()) for group in groups)


def test_source_predictors_load_without_changing_new_projection() -> None:
    source = DINOv3FCOSHead()
    model = ThermalHighResolutionFCOS(use_mvr_context=False)
    report = load_compatible_fcos_predictors(model, source)
    assert "proj.weight" in report["new"]
    assert "classification.weight" in report["loaded"]
    assert torch.equal(model.fcos.classification.weight, source.classification.weight)
