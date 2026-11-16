from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from forestpersons.segmentation import (
    BinarySegmentationLoss,
    GenuineMaskDataset,
    OriginalUNet,
    SegmentationMetricAccumulator,
    efficient_hd95,
    validate_genuine_mask_dataset,
)
from forestpersons.segmentation.isic2016 import OFFICIAL_DIRECTORIES, prepare_isic2016
from scripts.segmentation.evaluate_isic2016_original_unet import load_isic_checkpoint


def _pair(root: Path, split: str, sample_id: str, *, sequence: str) -> dict[str, str]:
    image_path = root / "images" / split / f"{sample_id}.png"
    mask_path = root / "masks" / split / f"{sample_id}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:, :, 0] = int(sample_id) * 10
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[2:5, 3:7] = 1
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return {
        "id": sample_id,
        "image": str(image_path.relative_to(root)),
        "mask": str(mask_path.relative_to(root)),
        "sequence_id": sequence,
    }


def _manifest(root: Path, *, leaked_sequence: bool = False) -> Path:
    payload = {
        "format": "logxy_genuine_segmentation_v1",
        "dataset": "synthetic loader fixture",
        "classes": {"0": "background", "1": "human"},
        "ignore_index": 255,
        "splits": {
            "train": [_pair(root, "train", "1", sequence="train_sequence")],
            "val": [
                _pair(
                    root,
                    "val",
                    "2",
                    sequence="train_sequence" if leaked_sequence else "val_sequence",
                )
            ],
        },
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_genuine_mask_validation_and_loader_alignment(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    summary = validate_genuine_mask_dataset(tmp_path, manifest)
    assert summary["status"] == "validated_genuine_pixel_masks"
    assert summary["total_samples"] == 2
    assert summary["splits"]["train"]["dimensions"] == {"8x6": 1}
    dataset = GenuineMaskDataset(
        tmp_path, manifest, "train", image_size=(12, 16), training=True, seed=4
    )
    first = dataset[0]
    second = dataset[0]
    assert first["image"].shape == (3, 12, 16)
    assert first["mask"].shape == (12, 16)
    assert set(torch.unique(first["mask"]).tolist()) == {0, 1}
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])


def test_paired_flip_preserves_image_mask_alignment(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    data = json.loads(manifest.read_text())
    record = data["splits"]["train"][0]
    mask = np.asarray(Image.open(tmp_path / record["mask"]))
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:, :, 0] = mask * 255
    Image.fromarray(image).save(tmp_path / record["image"])
    dataset = GenuineMaskDataset(tmp_path, manifest, "train", training=True, seed=4)
    item = dataset[0]
    assert torch.equal(item["image"][0] > 0.5, item["mask"].bool())


def test_genuine_mask_validation_rejects_sequence_leakage(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, leaked_sequence=True)
    with pytest.raises(ValueError, match="Sequence leakage"):
        validate_genuine_mask_dataset(tmp_path, manifest)


def test_genuine_mask_validation_rejects_color_and_unknown_masks(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    data = json.loads(manifest.read_text())
    mask_path = tmp_path / data["splits"]["val"][0]["mask"]
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(mask_path)
    with pytest.raises(ValueError, match="single-channel"):
        validate_genuine_mask_dataset(tmp_path, manifest)
    Image.fromarray(np.full((6, 8), 7, dtype=np.uint8)).save(mask_path)
    with pytest.raises(ValueError, match="undeclared class IDs"):
        validate_genuine_mask_dataset(tmp_path, manifest)


def test_segmentation_metrics_include_per_class_and_hd95() -> None:
    target = np.zeros((6, 8), dtype=np.uint8)
    target[2:5, 3:7] = 1
    prediction = np.zeros_like(target)
    prediction[2:5, 4:8] = 1
    accumulator = SegmentationMetricAccumulator([0, 1], hd95_class_id=1)
    accumulator.update(prediction, target)
    metrics = accumulator.compute()
    assert metrics["images"] == 1
    assert metrics["classes"]["1"]["true_positive_pixels"] == 9
    assert metrics["classes"]["1"]["false_positive_pixels"] == 3
    assert metrics["classes"]["1"]["false_negative_pixels"] == 3
    assert metrics["classes"]["1"]["IoU"] == pytest.approx(0.6)
    assert metrics["classes"]["1"]["Dice"] == pytest.approx(0.75)
    assert metrics["HD95"] == pytest.approx(1.0)
    assert efficient_hd95(target, target) == 0.0
    assert efficient_hd95(np.zeros_like(target), target) is None


def test_segmentation_metrics_respect_ignore_index() -> None:
    target = np.array([[0, 1], [255, 1]], dtype=np.uint8)
    prediction = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    accumulator = SegmentationMetricAccumulator([0, 1], ignore_index=255)
    accumulator.update(prediction, target)
    metrics = accumulator.compute()
    assert metrics["classes"]["0"]["true_positive_pixels"] == 1
    assert metrics["classes"]["1"]["true_positive_pixels"] == 1
    assert metrics["classes"]["1"]["false_negative_pixels"] == 1


def _isic_pair(root: Path, split: str, sample_id: str, value: int) -> None:
    image_dir = root / OFFICIAL_DIRECTORIES[f"{split}_images"]
    mask_dir = root / OFFICIAL_DIRECTORIES[f"{split}_masks"]
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((8, 10, 3), value, dtype=np.uint8)
    mask = np.zeros((8, 10), dtype=np.uint8)
    mask[2:6, 3:8] = 255
    Image.fromarray(image).save(image_dir / f"{sample_id}.jpg", quality=95)
    Image.fromarray(mask).save(mask_dir / f"{sample_id}_Segmentation.png")


def test_isic_preparation_pairs_binary_masks_and_removes_leakage(tmp_path: Path) -> None:
    for sample_id, value in (("ISIC_0000001", 10), ("ISIC_0000002", 20), ("ISIC_0000003", 30)):
        _isic_pair(tmp_path, "train", sample_id, value)
    _isic_pair(tmp_path, "train", "ISIC_0000004", 40)
    _isic_pair(tmp_path, "train", "ISIC_0000005", 50)
    _isic_pair(tmp_path, "test", "ISIC_1000001", 60)
    _isic_pair(tmp_path, "test", "ISIC_1000002", 70)
    # Make one train image duplicate the locked test and one duplicate another train image.
    train_dir = tmp_path / OFFICIAL_DIRECTORIES["train_images"]
    test_dir = tmp_path / OFFICIAL_DIRECTORIES["test_images"]
    (train_dir / "ISIC_0000004.jpg").write_bytes((test_dir / "ISIC_1000001.jpg").read_bytes())
    (train_dir / "ISIC_0000005.jpg").write_bytes((train_dir / "ISIC_0000003.jpg").read_bytes())
    manifest = tmp_path / "processed" / "manifest.json"
    audit_path = tmp_path / "processed" / "audit.json"
    audit = prepare_isic2016(
        tmp_path,
        manifest,
        audit_path,
        calibration_size=1,
        expected_train_count=5,
        expected_test_count=2,
    )
    assert audit["prepared_split_counts"] == {"train": 2, "calibration": 1, "test": 2}
    assert len(audit["excluded_official_training_records"]) == 2
    payload = json.loads(manifest.read_text())
    for records in payload["splits"].values():
        for record in records:
            assert set(np.unique(Image.open(tmp_path / record["mask"]))) == {0, 1}


def test_genuine_original_unet_checkpoint_and_backward(tmp_path: Path) -> None:
    model = OriginalUNet(in_channels=3, widths=(4, 8, 16))
    inputs = torch.rand(2, 3, 32, 32)
    targets = torch.zeros(2, 1, 32, 32)
    targets[:, :, 8:24, 8:24] = 1
    loss = BinarySegmentationLoss()(model(inputs), targets)["loss"]
    loss.backward()
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "format": "logxy_isic2016_original_unet_v1",
            "model_state": model.state_dict(),
            "model": {"in_channels": 3, "out_channels": 1, "widths": [4, 8, 16]},
            "preprocessing": {"image_size": [32, 32]},
        },
        checkpoint,
    )
    loaded, metadata = load_isic_checkpoint(checkpoint, torch.device("cpu"))
    assert metadata["format"] == "logxy_isic2016_original_unet_v1"
    assert loaded(inputs).shape == targets.shape
    assert torch.isfinite(loss)
