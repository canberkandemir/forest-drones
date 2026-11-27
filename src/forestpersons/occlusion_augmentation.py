"""Deterministic, train-only image-space occlusion augmentation.

The transforms in this module operate on RGB pixels before DINOv3 feature
extraction. Bounding boxes are intentionally unchanged: the experiment models
foreground occlusion, not geometric image transforms.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class OcclusionConfig:
    strategy: str
    probability: float = 0.70
    min_fraction: float = 0.20
    max_fraction: float = 0.40
    minimum_visible_fraction: float = 0.55
    donor_alpha: float = 0.92
    seed: int = 20261012
    eligible_visibilities: tuple[int, ...] = (70, 100)
    random_min_image_fraction: float = 0.02
    random_max_image_fraction: float = 0.08
    maximum_target_coverage: float = 0.30
    mixed_random_probability: float = 0.50

    def validate(self) -> None:
        if self.strategy not in {"controlled", "vegetation", "random_erasing", "mixed"}:
            raise ValueError(f"Unsupported occlusion strategy: {self.strategy}")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if not 0.0 < self.min_fraction <= self.max_fraction < 1.0:
            raise ValueError("occlusion fractions must satisfy 0 < min <= max < 1")
        if self.max_fraction > 1.0 - self.minimum_visible_fraction:
            raise ValueError("max_fraction violates minimum_visible_fraction")
        if not 0.0 <= self.donor_alpha <= 1.0:
            raise ValueError("donor_alpha must be in [0, 1]")
        if not 0.0 < self.random_min_image_fraction <= self.random_max_image_fraction < 1.0:
            raise ValueError("random image fractions must satisfy 0 < min <= max < 1")
        if not 0.0 < self.maximum_target_coverage < 1.0:
            raise ValueError("maximum_target_coverage must be in (0, 1)")
        if not 0.0 <= self.mixed_random_probability <= 1.0:
            raise ValueError("mixed_random_probability must be in [0, 1]")
        if not self.eligible_visibilities or any(
            value not in {20, 40, 70, 100} for value in self.eligible_visibilities
        ):
            raise ValueError("eligible_visibilities must use ForestPersons visibility levels")


@dataclass(frozen=True)
class DonorRegion:
    file_name: str
    box: tuple[int, int, int, int]


DonorLoader = Callable[[DonorRegion, tuple[int, int]], Image.Image]


def stable_seed(seed: int, image_id: int | str, file_name: str) -> int:
    payload = f"{seed}\0{image_id}\0{file_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def annotation_xyxy(annotation: dict[str, Any], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    x, y, width, height = (float(value) for value in annotation["bbox"])
    image_width, image_height = image_size
    left = max(0, min(image_width, int(math.floor(x))))
    top = max(0, min(image_height, int(math.floor(y))))
    right = max(left + 1, min(image_width, int(math.ceil(x + width))))
    bottom = max(top + 1, min(image_height, int(math.ceil(y + height))))
    return left, top, right, bottom


def _intersection_area(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> int:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    return max(0, right - left) * max(0, bottom - top)


def _occluder_box(
    gt: tuple[int, int, int, int], fraction: float, rng: random.Random
) -> tuple[int, int, int, int]:
    left, top, right, bottom = gt
    width, height = right - left, bottom - top
    aspect = math.exp(rng.uniform(math.log(0.65), math.log(1.55)))
    occ_width = max(1, min(width, int(round(math.sqrt(width * height * fraction * aspect)))))
    occ_height = max(1, min(height, int(round(width * height * fraction / occ_width))))
    occ_width = min(width, occ_width)
    occ_height = min(height, occ_height)
    x0 = rng.randint(left, right - occ_width)
    y0 = rng.randint(top, bottom - occ_height)
    return x0, y0, x0 + occ_width, y0 + occ_height


def _ring_median(image: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    array = np.asarray(image)
    left, top, right, bottom = box
    margin = max(3, int(round(max(right - left, bottom - top) * 0.25)))
    x0, y0 = max(0, left - margin), max(0, top - margin)
    x1, y1 = min(image.width, right + margin), min(image.height, bottom + margin)
    region = array[y0:y1, x0:x1]
    if region.size == 0:
        return 0, 0, 0
    mask = np.ones(region.shape[:2], dtype=bool)
    mask[top - y0 : bottom - y0, left - x0 : right - x0] = False
    pixels = region[mask]
    if not pixels.size:
        pixels = region.reshape(-1, 3)
    return tuple(int(value) for value in np.median(pixels, axis=0))


def apply_occlusion(
    image: Image.Image,
    annotations: Sequence[dict[str, Any]],
    image_id: int | str,
    file_name: str,
    config: OcclusionConfig,
    donor_regions: Sequence[DonorRegion] = (),
    donor_loader: DonorLoader | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Return an augmented copy and a complete deterministic audit record."""

    config.validate()
    output = image.convert("RGB").copy()
    if config.strategy == "mixed":
        rng = random.Random(stable_seed(config.seed, image_id, f"{file_name}#mixed"))
        if rng.random() >= config.probability:
            return output, {
                "image_id": image_id,
                "file_name": file_name,
                "strategy": "mixed",
                "mixed_component": "original",
                "seed": stable_seed(config.seed, image_id, file_name),
                "annotation_count": len(annotations),
                "augmented": False,
                "augmentation_count": 0,
                "augmented_annotation_count": 0,
                "occlusions": [],
            }
        component = (
            "random_erasing" if rng.random() < config.mixed_random_probability else "controlled"
        )
        component_probability = 1.0 if component == "random_erasing" else 0.50
        augmented, record = apply_occlusion(
            output,
            annotations,
            image_id,
            file_name,
            replace(config, strategy=component, probability=component_probability),
            donor_regions=donor_regions,
            donor_loader=donor_loader,
        )
        record["strategy"] = "mixed"
        record["mixed_component"] = component if record["augmented"] else "original"
        return augmented, record

    if config.strategy == "random_erasing":
        rng = random.Random(stable_seed(config.seed, image_id, f"{file_name}#random-erasing"))
        if rng.random() >= config.probability:
            return output, {
                "image_id": image_id,
                "file_name": file_name,
                "strategy": config.strategy,
                "seed": stable_seed(config.seed, image_id, file_name),
                "annotation_count": len(annotations),
                "augmented": False,
                "augmentation_count": 0,
                "augmented_annotation_count": 0,
                "occlusions": [],
            }
        image_box = (0, 0, image.width, image.height)
        gt_boxes = [annotation_xyxy(annotation, image.size) for annotation in annotations]
        box = None
        image_fraction = None
        for _ in range(64):
            candidate_fraction = rng.uniform(
                config.random_min_image_fraction, config.random_max_image_fraction
            )
            candidate = _occluder_box(image_box, candidate_fraction, rng)
            coverages = [
                _intersection_area(candidate, gt)
                / max(1, (gt[2] - gt[0]) * (gt[3] - gt[1]))
                for gt in gt_boxes
            ]
            if max(coverages, default=0.0) <= config.maximum_target_coverage + 1e-6:
                box, image_fraction = candidate, candidate_fraction
                break
        if box is None:
            return output, {
                "image_id": image_id,
                "file_name": file_name,
                "strategy": config.strategy,
                "seed": stable_seed(config.seed, image_id, file_name),
                "annotation_count": len(annotations),
                "augmented": False,
                "augmentation_count": 0,
                "augmented_annotation_count": 0,
                "rejection_reason": "no_valid_mask_within_target_coverage_bound",
                "occlusions": [],
            }
        fill = _ring_median(output, box)
        ImageDraw.Draw(output).rectangle(box, fill=fill)
        overlaps = []
        for annotation, gt in zip(annotations, gt_boxes):
            coverage = _intersection_area(box, gt) / max(
                1, (gt[2] - gt[0]) * (gt[3] - gt[1])
            )
            if coverage > 0:
                overlaps.append(
                    {"annotation_id": annotation.get("id"), "synthetic_bbox_coverage": coverage}
                )
        record = {
            "occluder_xyxy": list(box),
            "image_area_fraction": (
                (box[2] - box[0]) * (box[3] - box[1]) / (image.width * image.height)
            ),
            "sampled_image_area_fraction": image_fraction,
            "fill_rgb": list(fill),
            "target_overlaps": overlaps,
            "maximum_target_coverage": max(
                (item["synthetic_bbox_coverage"] for item in overlaps), default=0.0
            ),
        }
        return output, {
            "image_id": image_id,
            "file_name": file_name,
            "strategy": config.strategy,
            "seed": stable_seed(config.seed, image_id, file_name),
            "annotation_count": len(annotations),
            "augmented": True,
            "augmentation_count": 1,
            "augmented_annotation_count": len(overlaps),
            "occlusions": [record],
        }

    records: list[dict[str, Any]] = []
    for annotation_index, annotation in enumerate(annotations):
        annotation_key = annotation.get("id", annotation_index)
        rng = random.Random(
            stable_seed(config.seed, image_id, f"{file_name}#annotation={annotation_key}")
        )
        metadata = annotation.get("metadata", {})
        visibility = metadata.get(
            "visibility_level",
            metadata.get("visibility", annotation.get("visibility_level", annotation.get("visibility"))),
        )
        try:
            visibility = int(visibility)
        except (TypeError, ValueError):
            visibility = None
        if visibility not in config.eligible_visibilities:
            continue
        if rng.random() >= config.probability:
            continue
        gt = annotation_xyxy(annotation, image.size)
        fraction = rng.uniform(config.min_fraction, config.max_fraction)
        box = _occluder_box(gt, fraction, rng)
        actual_fraction = _intersection_area(gt, box) / max(1, (gt[2] - gt[0]) * (gt[3] - gt[1]))
        if actual_fraction > 1.0 - config.minimum_visible_fraction + 1e-6:
            raise AssertionError("Occluder exceeded configured visibility bound")
        record: dict[str, Any] = {
            "annotation_id": annotation.get("id"),
            "visibility": visibility,
            "gt_xyxy": list(gt),
            "occluder_xyxy": list(box),
            "occluded_fraction": actual_fraction,
        }
        if config.strategy == "controlled":
            fill = _ring_median(output, gt)
            ImageDraw.Draw(output).rectangle(box, fill=fill)
            record["fill_rgb"] = list(fill)
        else:
            if donor_loader is None or not donor_regions:
                raise ValueError("Vegetation augmentation requires train-only donor regions")
            donor_rng = random.Random(
                stable_seed(config.seed, image_id, f"{file_name}#donor={annotation_key}")
            )
            donor = donor_regions[donor_rng.randrange(len(donor_regions))]
            size = (box[2] - box[0], box[3] - box[1])
            patch = donor_loader(donor, size).convert("RGB").resize(size, Image.Resampling.BICUBIC)
            # A softly feathered rectangular alpha mask avoids a synthetic hard border.
            mask = Image.new("L", size, 0)
            radius = max(1, min(size) // 12)
            points = []
            for point_index in range(16):
                angle = 2.0 * math.pi * point_index / 16.0
                radial = donor_rng.uniform(0.72, 1.0)
                x = (size[0] - 1) * (0.5 + 0.5 * radial * math.cos(angle))
                y = (size[1] - 1) * (0.5 + 0.5 * radial * math.sin(angle))
                points.append((int(round(x)), int(round(y))))
            ImageDraw.Draw(mask).polygon(
                points, fill=int(round(255 * config.donor_alpha))
            )
            mask = mask.filter(ImageFilter.GaussianBlur(radius=radius))
            output.paste(patch, box[:2], mask)
            record["donor_file_name"] = donor.file_name
            record["donor_xyxy"] = list(donor.box)
            record["mask_coverage_fraction"] = (
                float(np.asarray(mask, dtype=np.float32).mean() / 255.0)
                * (box[2] - box[0]) * (box[3] - box[1])
                / max(1, (gt[2] - gt[0]) * (gt[3] - gt[1]))
            )
        records.append(record)
    return output, {
        "image_id": image_id,
        "file_name": file_name,
        "strategy": config.strategy,
        "seed": stable_seed(config.seed, image_id, file_name),
        "annotation_count": len(annotations),
        "augmented": bool(records),
        "augmentation_count": len(records),
        "augmented_annotation_count": len(records),
        "occlusions": records,
    }


def build_train_background_donors(
    samples: Sequence[Any],
    patch_size: int = 128,
    margin: int = 16,
    seed: int = 20261012,
    candidates_per_image: int = 2,
) -> list[DonorRegion]:
    """Build deterministic person-free crop candidates from train samples.

    This geometric exclusion establishes only that crops do not overlap known
    person boxes. The caller should additionally restrict samples to official
    forest scenes; it does not prove botanical foreground semantics.
    """

    donors: list[DonorRegion] = []
    for sample in samples:
        width, height = int(sample.width or 0), int(sample.height or 0)
        if width < patch_size or height < patch_size:
            continue
        expanded = []
        for annotation in sample.annotations:
            left, top, right, bottom = annotation_xyxy(annotation, (width, height))
            expanded.append((left - margin, top - margin, right + margin, bottom + margin))
        rng = random.Random(stable_seed(seed, sample.image_id, sample.file_name))
        accepted = 0
        for _ in range(64):
            x0 = rng.randint(0, width - patch_size)
            y0 = rng.randint(0, height - patch_size)
            box = (x0, y0, x0 + patch_size, y0 + patch_size)
            if any(_intersection_area(box, person) > 0 for person in expanded):
                continue
            donors.append(DonorRegion(sample.file_name, box))
            accepted += 1
            if accepted >= candidates_per_image:
                break
    return donors


def load_donor_from_root(root: Path) -> DonorLoader:
    def load(region: DonorRegion, _size: tuple[int, int]) -> Image.Image:
        with Image.open(root / region.file_name) as image:
            return image.convert("RGB").crop(region.box)

    return load


def filter_vegetation_donors(
    donors: Sequence[DonorRegion],
    image_root: Path,
    minimum_green_fraction: float = 0.25,
    minimum_green_excess: float = 3.0,
) -> list[DonorRegion]:
    """Retain train-background crops with a simple reproducible green cue.

    This is a color heuristic, not semantic vegetation segmentation. It avoids
    presenting arbitrary sky/soil crops as vegetation while adding no model or
    external data dependency.
    """

    accepted = []
    current_file = None
    current_image = None
    try:
        for donor in donors:
            if donor.file_name != current_file:
                if current_image is not None:
                    current_image.close()
                current_image = Image.open(image_root / donor.file_name).convert("RGB")
                current_file = donor.file_name
            crop = current_image.crop(donor.box).resize((24, 24), Image.Resampling.BILINEAR)
            pixels = np.asarray(crop, dtype=np.float32)
            red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
            green_fraction = float(((green > red + 5.0) & (green > blue)).mean())
            green_excess = float((green - 0.5 * (red + blue)).mean())
            if green_fraction >= minimum_green_fraction and green_excess >= minimum_green_excess:
                accepted.append(donor)
    finally:
        if current_image is not None:
            current_image.close()
    return accepted
