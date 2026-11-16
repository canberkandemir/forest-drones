"""ForestPersonsIR loader for explicitly box-derived weak segmentation targets."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def load_coco_split(dataset_root: Path, split: str) -> dict[str, Any]:
    path = Path(dataset_root) / "annotations" / f"{split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not {"images", "annotations", "categories"}.issubset(data):
        raise ValueError(f"Invalid COCO annotation file: {path}")
    return data


def verify_split_sequences(dataset_root: Path, splits: tuple[str, ...]) -> dict[str, list[str]]:
    by_split: dict[str, set[str]] = {}
    for split in splits:
        data = load_coco_split(dataset_root, split)
        sequences = {
            str(image.get("sequence_id") or Path(image["file_name"]).parent.name)
            for image in data["images"]
        }
        if not sequences:
            raise ValueError(f"Split {split!r} has no sequence identifiers")
        by_split[split] = sequences
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            overlap = by_split[left] & by_split[right]
            if overlap:
                raise ValueError(f"Sequence leakage between {left} and {right}: {sorted(overlap)}")
    return {split: sorted(values) for split, values in by_split.items()}


def _box_mask(
    annotations: list[dict[str, Any]],
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    target_height, target_width = target_size
    mask = np.zeros((target_height, target_width), dtype=np.float32)
    scale_x = target_width / source_width
    scale_y = target_height / source_height
    for annotation in annotations:
        x, y, width, height = map(float, annotation["bbox"])
        if width <= 0 or height <= 0:
            continue
        left = max(0, min(target_width, math.floor(x * scale_x)))
        top = max(0, min(target_height, math.floor(y * scale_y)))
        right = max(0, min(target_width, math.ceil((x + width) * scale_x)))
        bottom = max(0, min(target_height, math.ceil((y + height) * scale_y)))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 1.0
    return mask


class BoxSupervisedThermalDataset(Dataset[dict[str, Any]]):
    """Thermal image dataset with rectangular box-union weak targets."""

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        image_size: tuple[int, int] = (240, 320),
        training: bool = False,
        seed: int = 20261116,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.image_size = tuple(map(int, image_size))
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        data = load_coco_split(self.dataset_root, split)
        self.images = sorted(data["images"], key=lambda item: int(item["id"]))
        self.annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in data["annotations"]:
            if float(annotation["bbox"][2]) > 0 and float(annotation["bbox"][3]) > 0:
                self.annotations[int(annotation["image_id"])].append(annotation)
        if not self.images:
            raise ValueError(f"Split {split!r} is empty")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_record = self.images[index]
        image_path = self.dataset_root / "images" / image_record["file_name"]
        with Image.open(image_path) as opened:
            thermal = opened.convert("L")
            source_size = thermal.size
            resized = thermal.resize(
                (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
            )
        image = np.asarray(resized, dtype=np.float32) / 255.0
        mask = _box_mask(
            self.annotations[int(image_record["id"])], source_size, self.image_size
        )
        generator = random.Random(self.seed + self.epoch * len(self) + index)
        flipped = self.training and generator.random() < 0.5
        if flipped:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "weak_mask": torch.from_numpy(mask).unsqueeze(0),
            "image_id": int(image_record["id"]),
            "file_name": str(image_record["file_name"]),
            "source_width": int(source_size[0]),
            "source_height": int(source_size[1]),
            "flipped": flipped,
        }
