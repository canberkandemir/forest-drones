import torch

from forestpersons.dinov3_detector import PreprocessInfo, build_fcos_targets
from forestpersons.thermal_highres import ThermalHighResolutionFCOS


def test_forestpersons_rgb_detail_context_alignment_and_gradients() -> None:
    model = ThermalHighResolutionFCOS(use_mvr_context=True)
    image = torch.randn(1, 3, 96, 128)
    context = torch.randn(6, 8, 384)
    outputs = model(image, context)
    assert outputs[0].shape == (12, 16)
    sum(value.float().mean() for value in outputs).backward()
    assert any(parameter.grad is not None for parameter in model.detail.parameters())
    assert any(parameter.grad is not None for parameter in model.context_projection.parameters())


def test_small_partially_visible_box_has_stride8_supervision() -> None:
    info = PreprocessInfo(128, 96, 128, 96, 1.0, 8, 6)
    gt = [{"box": [3.0, 4.0, 15.0, 24.0], "visibility_level": 20}]
    _, boxes, centerness, positive, stats = build_fcos_targets(
        gt, info, stride=8, grid_height=12, grid_width=16
    )
    assert stats["annotations_with_positive"] == 1
    assert positive.any()
    assert torch.isfinite(boxes[positive]).all()
    assert torch.isfinite(centerness[positive]).all()
