"""Strict loaders and metrics for genuine pixel-level segmentation datasets."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import Dataset


MANIFEST_FORMAT = "logxy_genuine_segmentation_v1"


@dataclass(frozen=True)
class GenuineMaskRecord:
    sample_id: str
    image: str
    mask: str
    split: str
    sequence_id: str | None = None


def load_genuine_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"Expected manifest format {MANIFEST_FORMAT!r}")
    if not isinstance(data.get("classes"), dict) or not data["classes"]:
        raise ValueError("Manifest must define a non-empty class-id mapping")
    if not isinstance(data.get("splits"), dict) or not data["splits"]:
        raise ValueError("Manifest must define at least one split")
    return data


def records_for_split(manifest: dict[str, Any], split: str) -> list[GenuineMaskRecord]:
    items = manifest["splits"].get(split)
    if not isinstance(items, list) or not items:
        raise ValueError(f"Manifest split {split!r} is absent or empty")
    records = []
    for item in items:
        required = {"id", "image", "mask"}
        if not required.issubset(item):
            raise ValueError(f"Segmentation record is missing {sorted(required - set(item))}")
        records.append(
            GenuineMaskRecord(
                sample_id=str(item["id"]),
                image=str(item["image"]),
                mask=str(item["mask"]),
                split=split,
                sequence_id=(str(item["sequence_id"]) if item.get("sequence_id") else None),
            )
        )
    return records


def _safe_file(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Dataset path escapes its root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_class_id_mask(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        values = np.asarray(opened)
    if values.ndim != 2:
        raise ValueError(
            f"Mask {path} is not a single-channel class-id image; an explicit color map is required"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"Mask {path} does not contain integer class IDs")
    return values.astype(np.int64, copy=False)


def validate_genuine_mask_dataset(root: Path, manifest_path: Path) -> dict[str, Any]:
    """Validate alignment, labels, duplicates, and split leakage without mutation."""

    root = Path(root)
    manifest = load_genuine_manifest(manifest_path)
    class_ids = {int(value) for value in manifest["classes"]}
    ignore_index = manifest.get("ignore_index")
    allowed_ids = class_ids | ({int(ignore_index)} if ignore_index is not None else set())
    seen_ids: dict[str, str] = {}
    image_hashes: dict[str, tuple[str, str]] = {}
    sequence_splits: dict[str, str] = {}
    summary: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "dataset": manifest.get("dataset"),
        "classes": manifest["classes"],
        "ignore_index": ignore_index,
        "splits": {},
    }
    for split in manifest["splits"]:
        records = records_for_split(manifest, split)
        dimensions: Counter[str] = Counter()
        labels: Counter[int] = Counter()
        for record in records:
            if record.sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample ID {record.sample_id!r} in {seen_ids[record.sample_id]} and {split}"
                )
            seen_ids[record.sample_id] = split
            if record.sequence_id:
                previous = sequence_splits.setdefault(record.sequence_id, split)
                if previous != split:
                    raise ValueError(
                        f"Sequence leakage for {record.sequence_id!r}: {previous} and {split}"
                    )
            image_path = _safe_file(root, record.image)
            mask_path = _safe_file(root, record.mask)
            image_hash = _sha256(image_path)
            if image_hash in image_hashes:
                other_id, other_split = image_hashes[image_hash]
                raise ValueError(
                    f"Exact image duplicate across records: {other_id}/{other_split} and "
                    f"{record.sample_id}/{split}"
                )
            image_hashes[image_hash] = (record.sample_id, split)
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                image_size = image.size
            mask = read_class_id_mask(mask_path)
            mask_size = (int(mask.shape[1]), int(mask.shape[0]))
            if image_size != mask_size:
                raise ValueError(
                    f"Image/mask size mismatch for {record.sample_id}: {image_size} vs {mask_size}"
                )
            unknown = set(map(int, np.unique(mask))) - allowed_ids
            if unknown:
                raise ValueError(f"Mask {record.mask} contains undeclared class IDs {sorted(unknown)}")
            dimensions[f"{image_size[0]}x{image_size[1]}"] += 1
            labels.update(map(int, np.unique(mask, return_counts=True)[0]))
        summary["splits"][split] = {
            "samples": len(records),
            "dimensions": dict(sorted(dimensions.items())),
            "observed_class_ids": sorted(labels),
        }
    summary["total_samples"] = len(seen_ids)
    summary["sequence_ids"] = len(sequence_splits)
    summary["exact_duplicate_images"] = 0
    summary["status"] = "validated_genuine_pixel_masks"
    return summary


class GenuineMaskDataset(Dataset[dict[str, Any]]):
    """Manifest-driven semantic segmentation loader with paired augmentation."""

    def __init__(
        self,
        root: Path,
        manifest_path: Path,
        split: str,
        image_size: tuple[int, int] | None = None,
        training: bool = False,
        seed: int = 20261116,
        image_mode: str = "RGB",
    ) -> None:
        self.root = Path(root)
        self.manifest = load_genuine_manifest(manifest_path)
        self.records = records_for_split(self.manifest, split)
        self.image_size = tuple(map(int, image_size)) if image_size is not None else None
        self.training = bool(training)
        self.seed = int(seed)
        self.image_mode = image_mode
        self.epoch = 0
        if image_mode not in {"RGB", "L"}:
            raise ValueError("image_mode must be 'RGB' or 'L'")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = _safe_file(self.root, record.image)
        mask_path = _safe_file(self.root, record.mask)
        with Image.open(image_path) as opened:
            image = opened.convert(self.image_mode)
            source_size = image.size
            if self.image_size is not None:
                height, width = self.image_size
                image = image.resize((width, height), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as opened:
            if np.asarray(opened).ndim != 2:
                raise ValueError("Genuine masks must be single-channel class-id images")
            mask_image = opened.copy()
            if self.image_size is not None:
                mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        if image_array.ndim == 2:
            image_array = image_array[..., None]
        mask = np.asarray(mask_image, dtype=np.int64)
        generator = random.Random(self.seed + self.epoch * len(self) + index)
        flipped = self.training and generator.random() < 0.5
        if flipped:
            image_array = np.ascontiguousarray(image_array[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        return {
            "image": torch.from_numpy(image_array).permute(2, 0, 1),
            "mask": torch.from_numpy(mask),
            "sample_id": record.sample_id,
            "sequence_id": record.sequence_id or "",
            "source_width": source_size[0],
            "source_height": source_size[1],
            "flipped": flipped,
        }


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def efficient_hd95(prediction: np.ndarray, target: np.ndarray) -> float | None:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("HD95 expects equal 2D masks")
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return None
    pred_surface = _surface(prediction)
    target_surface = _surface(target)
    to_target = distance_transform_edt(~target_surface)[pred_surface]
    to_prediction = distance_transform_edt(~pred_surface)[target_surface]
    return float(np.percentile(np.concatenate((to_target, to_prediction)), 95))


class SegmentationMetricAccumulator:
    """Streaming confusion metrics plus optional per-image foreground HD95."""

    def __init__(
        self,
        class_ids: Iterable[int],
        ignore_index: int | None = None,
        hd95_class_id: int | None = None,
    ) -> None:
        self.class_ids = tuple(map(int, class_ids))
        if not self.class_ids:
            raise ValueError("At least one class ID is required")
        self.ignore_index = ignore_index
        self.hd95_class_id = hd95_class_id
        self.index = {class_id: index for index, class_id in enumerate(self.class_ids)}
        self.confusion = np.zeros((len(self.class_ids), len(self.class_ids)), dtype=np.int64)
        self.hd95_values: list[float] = []
        self.hd95_undefined = 0
        self.images = 0

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        prediction = np.asarray(prediction)
        target = np.asarray(target)
        if prediction.shape != target.shape or prediction.ndim != 2:
            raise ValueError("Predictions and targets must be equal 2D class-id masks")
        valid = np.ones(target.shape, dtype=bool)
        if self.ignore_index is not None:
            valid &= target != self.ignore_index
        unknown_target = set(map(int, np.unique(target[valid]))) - set(self.class_ids)
        unknown_prediction = set(map(int, np.unique(prediction[valid]))) - set(self.class_ids)
        if unknown_target or unknown_prediction:
            raise ValueError(
                f"Unknown class IDs: target={sorted(unknown_target)}, "
                f"prediction={sorted(unknown_prediction)}"
            )
        if valid.any():
            target_indices = np.vectorize(self.index.__getitem__)(target[valid])
            prediction_indices = np.vectorize(self.index.__getitem__)(prediction[valid])
            encoded = target_indices * len(self.class_ids) + prediction_indices
            self.confusion += np.bincount(
                encoded, minlength=len(self.class_ids) ** 2
            ).reshape(self.confusion.shape)
        if self.hd95_class_id is not None:
            value = efficient_hd95(
                prediction == self.hd95_class_id, target == self.hd95_class_id
            )
            if value is None:
                self.hd95_undefined += 1
            else:
                self.hd95_values.append(value)
        self.images += 1

    def compute(self) -> dict[str, Any]:
        rows = {}
        ious = []
        dices = []
        for class_id, index in self.index.items():
            tp = int(self.confusion[index, index])
            fp = int(self.confusion[:, index].sum() - tp)
            fn = int(self.confusion[index, :].sum() - tp)
            union = tp + fp + fn
            denominator = 2 * tp + fp + fn
            iou = tp / union if union else None
            dice = 2 * tp / denominator if denominator else None
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn) if tp + fn else None
            rows[str(class_id)] = {
                "true_positive_pixels": tp,
                "false_positive_pixels": fp,
                "false_negative_pixels": fn,
                "IoU": iou,
                "Dice": dice,
                "precision": precision,
                "recall": recall,
            }
            if iou is not None:
                ious.append(iou)
            if dice is not None:
                dices.append(dice)
        return {
            "images": self.images,
            "classes": rows,
            "mIoU": float(np.mean(ious)) if ious else None,
            "mean_Dice": float(np.mean(dices)) if dices else None,
            "HD95": float(np.mean(self.hd95_values)) if self.hd95_values else None,
            "HD95_valid_images": len(self.hd95_values),
            "HD95_undefined_images": self.hd95_undefined,
        }
