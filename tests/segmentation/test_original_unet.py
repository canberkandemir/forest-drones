import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from forestpersons.segmentation import (
    BoxSupervisedSegmentationLoss,
    BoxSupervisedThermalDataset,
    OriginalUNet,
    mask_probabilities_to_detections,
    verify_split_sequences,
)


def _fixture(root: Path, *, leaked: bool = False) -> None:
    for split, sequence in (
        ("train", "seq_train"),
        ("calibration", "seq_train" if leaked else "seq_cal"),
        ("val", "seq_val"),
    ):
        image_dir = root / "images" / sequence
        image_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.arange(48, dtype=np.uint8).reshape(6, 8)).save(
            image_dir / "image.jpg"
        )
        annotation_dir = root / "annotations"
        annotation_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "images": [
                {
                    "id": 1,
                    "file_name": f"{sequence}/image.jpg",
                    "width": 8,
                    "height": 6,
                    "sequence_id": sequence,
                }
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [2, 2, 4, 2],
                    "visibility_level": 20,
                    "pose": "lying",
                }
            ],
            "categories": [{"id": 1, "name": "person"}],
        }
        (annotation_dir / f"{split}.json").write_text(json.dumps(payload))


def test_original_unet_shapes_and_gradients() -> None:
    model = OriginalUNet(in_channels=1, widths=(4, 8, 16))
    inputs = torch.randn(2, 1, 31, 45)
    targets = torch.zeros(2, 1, 31, 45)
    targets[:, :, 4:20, 8:30] = 1
    logits = model(inputs)
    losses = BoxSupervisedSegmentationLoss()(logits, targets)
    losses["loss"].backward()
    assert logits.shape == targets.shape
    assert torch.isfinite(losses["loss"])
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert any(torch.count_nonzero(parameter.grad) for parameter in model.parameters())


def test_dataset_box_target_alignment_and_single_channel(tmp_path: Path) -> None:
    _fixture(tmp_path)
    dataset = BoxSupervisedThermalDataset(
        tmp_path, "train", image_size=(6, 8), training=False
    )
    item = dataset[0]
    assert item["image"].shape == (1, 6, 8)
    assert item["weak_mask"].shape == (1, 6, 8)
    assert item["weak_mask"][0, 2:4, 2:6].all()
    assert int(item["weak_mask"].sum()) == 8


def test_sequence_leakage_is_rejected(tmp_path: Path) -> None:
    _fixture(tmp_path, leaked=True)
    with pytest.raises(ValueError, match="Sequence leakage"):
        verify_split_sequences(tmp_path, ("train", "calibration", "val"))


def test_connected_components_and_coordinate_mapping() -> None:
    probabilities = np.zeros((6, 8), dtype=np.float32)
    probabilities[1:3, 2:5] = 0.8
    probabilities[5, 7] = 0.9
    detections = mask_probabilities_to_detections(
        probabilities,
        source_size=(80, 60),
        mask_threshold=0.5,
        minimum_area=2,
    )
    assert len(detections) == 1
    assert detections[0]["box"] == [20.0, 10.0, 50.0, 30.0]
    assert detections[0]["confidence"] == pytest.approx(0.8)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_original_unet_mps_forward_backward() -> None:
    device = torch.device("mps")
    model = OriginalUNet(in_channels=1, widths=(4, 8, 16)).to(device)
    inputs = torch.rand(1, 1, 32, 48, device=device)
    targets = torch.zeros_like(inputs)
    loss = BoxSupervisedSegmentationLoss()(model(inputs), targets)["loss"]
    loss.backward()
    torch.mps.synchronize()
    assert torch.isfinite(loss)
