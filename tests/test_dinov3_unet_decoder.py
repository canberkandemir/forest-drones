from __future__ import annotations

import torch

from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    DINOv3UNetFeatureDecoder,
    DINOv3UNetMVRFCOSHead,
    PreprocessInfo,
    build_fcos_targets,
    decode_fcos_predictions,
)
from scripts.train_dinov3_mvr_fcos import initialize_from_mvr_checkpoint


def _layers(height: int = 6, width: int = 8) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(4, height, width, 384), dim=-1)


def test_unet_decoder_aligns_learned_skip_connections_at_stride8() -> None:
    layers = _layers()
    decoder = DINOv3UNetFeatureDecoder()
    output = decoder(layers, layers[-1])
    assert output.shape == (12, 16, 384)
    assert len(decoder.skip_projections) == 3
    assert all(
        any(isinstance(module, torch.nn.ConvTranspose2d) for module in skip.modules())
        for skip in decoder.skip_projections
    )


def test_unet_fcos_forward_backward_reaches_decoder_and_fcos() -> None:
    torch.manual_seed(41)
    model = DINOv3UNetMVRFCOSHead()
    logits, boxes, centerness = model(_layers())
    assert logits.shape == (12, 16)
    assert boxes.shape == (12, 16, 4)
    assert centerness.shape == (12, 16)
    loss = logits.square().mean() + boxes.square().mean() + centerness.square().mean()
    loss.backward()
    for parameter in (
        model.decoder.bottleneck[0].weight,
        model.decoder.skip_projections[0][0].weight,
        model.decoder.fusion[0].weight,
        model.fcos.classification.weight,
        model.fcos.box.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_unet_stride8_targets_and_decoding_use_same_coordinates() -> None:
    info = PreprocessInfo(128, 96, 128, 96, 1.0, 8, 6)
    gt = [{"box": [24.0, 16.0, 48.0, 56.0], "visibility": 20}]
    classification, boxes, centerness, positive, _ = build_fcos_targets(
        gt, info, stride=8
    )
    assert classification.shape == (12, 16)
    logits = torch.full_like(classification, -20.0)
    center_logits = torch.full_like(centerness, -20.0)
    raw = torch.full_like(boxes, -20.0)
    gy, gx = torch.nonzero(positive, as_tuple=False)[0].tolist()
    logits[gy, gx] = 20.0
    center_logits[gy, gx] = 20.0
    raw[gy, gx] = torch.log(torch.expm1(boxes[gy, gx]))
    decoded = decode_fcos_predictions(
        logits, raw, center_logits, info, conf_threshold=0.5, stride=8
    )
    assert decoded
    assert torch.allclose(torch.tensor(decoded[0]["box"]), torch.tensor(gt[0]["box"]), atol=1e-3)


def test_unet_initialization_reuses_trained_readout_and_fcos(tmp_path) -> None:
    torch.manual_seed(43)
    source = DINOv3MVRFCOSHead()
    checkpoint = tmp_path / "source.pt"
    torch.save(
        {"arm": "mvr", "tower_mode": "shared", "model_state": source.state_dict()},
        checkpoint,
    )
    target = DINOv3UNetMVRFCOSHead()
    initialize_from_mvr_checkpoint(target, checkpoint, "shared")
    for name, tensor in source.readout.state_dict().items():
        assert torch.equal(target.readout.state_dict()[name], tensor)
    for name, tensor in source.fcos.state_dict().items():
        assert torch.equal(target.fcos.state_dict()[name], tensor)


def test_unet_decoder_runs_on_available_accelerator() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = DINOv3UNetMVRFCOSHead().to(device)
    layers = _layers(3, 4).to(device)
    outputs = model(layers)
    assert all(torch.isfinite(output).all() for output in outputs)
