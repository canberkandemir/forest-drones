#!/usr/bin/env python3
"""Audit ForestPersons VCPC supervision and build fixed train-only prototypes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import ImageDraw

from forestpersons.dinov3_detector import PATCH_SIZE, extract_patch_features, load_dinov3, resize_to_patch_grid
from forestpersons.vcpc import (
    LOW_VISIBILITIES,
    VALID_POSES,
    box_patch_mask,
    normalize_pose,
    prototype_embedding,
    safe_background_mask,
)
from scripts.train_dinov3_lora_fcos import OnlineForestPersonsDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--references-per-pose", type=int, default=64)
    parser.add_argument("--visualizations", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    visual_dir = args.output_dir / "patch_selection_examples"
    visual_dir.mkdir()
    dataset = OnlineForestPersonsDataset(args.root, "train", args.manifest)

    annotation_counts: Counter[tuple[int, str]] = Counter()
    image_counts: Counter[tuple[int, str]] = Counter()
    reference_plan: dict[int, list[dict]] = defaultdict(list)
    selected_per_pose = Counter()
    visualization_indices: list[int] = []
    for index, sample in enumerate(dataset.samples):
        seen: set[tuple[int, str]] = set()
        has_low = False
        for annotation in sample.annotations:
            metadata = annotation.get("metadata", {})
            pose = normalize_pose(metadata.get("pose"))
            visibility = int(metadata.get("visibility_level", -1))
            if pose is None:
                continue
            annotation_counts[(visibility, pose)] += 1
            seen.add((visibility, pose))
            has_low |= visibility in LOW_VISIBILITIES
            if visibility == 100 and selected_per_pose[pose] < args.references_per_pose:
                x, y, width, height = [float(value) for value in annotation["bbox"]]
                reference_plan[index].append(
                    {"pose": pose, "annotation_id": annotation.get("id"), "box": [x, y, x + width, y + height]}
                )
                selected_per_pose[pose] += 1
        image_counts.update(seen)
        if has_low and len(visualization_indices) < args.visualizations:
            visualization_indices.append(index)

    missing = [pose for pose in VALID_POSES if selected_per_pose[pose] < args.references_per_pose]
    if missing:
        raise RuntimeError(f"Insufficient visibility-100 references for {missing}")

    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor, model = load_dinov3(device)
    vectors: dict[str, list[torch.Tensor]] = defaultdict(list)
    reference_records: list[dict] = []
    for index in sorted(reference_plan):
        item = dataset[index]
        features, info = extract_patch_features(
            item["image"], processor, model, device, short_side=args.short_side
        )
        for reference in reference_plan[index]:
            embedding = prototype_embedding(features, reference["box"], info)
            if embedding is None:
                continue
            vectors[reference["pose"]].append(embedding.detach().cpu())
            reference_records.append(
                {
                    "image_id": item["image_id"],
                    "file_name": item["file_name"],
                    **reference,
                }
            )

    prototypes = {
        pose: torch.nn.functional.normalize(torch.stack(vectors[pose]).mean(dim=0), dim=0)
        for pose in VALID_POSES
    }
    if any(not torch.isfinite(vector).all() for vector in prototypes.values()):
        raise FloatingPointError("Non-finite prototype")

    for output_index, dataset_index in enumerate(visualization_indices):
        item = dataset[dataset_index]
        resized, info = resize_to_patch_grid(item["image"], short_side=args.short_side)
        image = resized.convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        safe = safe_background_mask(item["ground_truth"], info, safety_margin_resized_px=32)
        for gy, gx in torch.nonzero(safe, as_tuple=False).tolist()[::8]:
            draw.rectangle(
                [gx * PATCH_SIZE, gy * PATCH_SIZE, (gx + 1) * PATCH_SIZE, (gy + 1) * PATCH_SIZE],
                fill=(40, 120, 255, 35),
            )
        for gt in item["ground_truth"]:
            pose = normalize_pose(gt.get("pose"))
            if pose is None or int(gt["visibility_level"]) not in LOW_VISIBILITIES:
                continue
            mask = box_patch_mask(gt["box"], info)
            for gy, gx in torch.nonzero(mask, as_tuple=False).tolist():
                draw.rectangle(
                    [gx * PATCH_SIZE, gy * PATCH_SIZE, (gx + 1) * PATCH_SIZE, (gy + 1) * PATCH_SIZE],
                    fill=(255, 60, 40, 90), outline=(255, 20, 20, 220), width=2,
                )
        image.save(visual_dir / f"{output_index:02d}_{Path(item['file_name']).stem}.jpg", quality=90)

    audit = {
        "status": "feasible",
        "training_images": len(dataset),
        "short_side": args.short_side,
        "patch_size": PATCH_SIZE,
        "mapping": "resized-image patch centres inside xyxy boxes; nearest-token fallback for tiny boxes",
        "background_policy": "patch centres outside every GT box expanded by 32 resized pixels",
        "prototype_policy": "fixed normalized mean of center-weighted visibility-100 box embeddings from frozen pretrained DINOv3",
        "prototype_limit_per_pose": args.references_per_pose,
        "annotation_counts": {
            f"visibility{visibility}_{pose}": annotation_counts[(visibility, pose)]
            for visibility in (20, 40, 70, 100) for pose in VALID_POSES
        },
        "image_counts": {
            f"visibility{visibility}_{pose}": image_counts[(visibility, pose)]
            for visibility in (20, 40, 70, 100) for pose in VALID_POSES
        },
        "prototype_counts": {pose: len(vectors[pose]) for pose in VALID_POSES},
        "prototype_references": reference_records,
        "limitations": [
            "Rectangular visibility-100 boxes can contain background; center weighting reduces but does not remove contamination.",
            "Unannotated people may contaminate outside-box negatives despite the conservative margin.",
        ],
    }
    torch.save({"prototypes": prototypes, "audit": audit}, args.output_dir / "prototypes.pt")
    (args.output_dir / "feasibility_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: audit[k] for k in ("status", "training_images", "annotation_counts", "prototype_counts")}, indent=2))


if __name__ == "__main__":
    main()
