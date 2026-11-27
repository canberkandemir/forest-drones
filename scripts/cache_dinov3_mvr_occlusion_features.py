#!/usr/bin/env python3
"""Create train-only DINOv3 Full-MVR caches from occluded RGB images."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    cache_path_for_file,
    choose_device,
    extract_mvr_and_final_patch_features,
    load_dinov3,
    save_feature_cache,
    save_mvr_feature_cache,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.occlusion_augmentation import (
    OcclusionConfig,
    apply_occlusion,
    build_train_background_donors,
    filter_vegetation_donors,
    load_donor_from_root,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path, required=True)
    parser.add_argument("--examples-dir", type=Path, required=True)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--limit-per-visibility", type=int,
        help="Smoke-only deterministic prefix count from each 20/40/70/100 manifest stratum",
    )
    add_wandb_arguments(parser)
    args = parser.parse_args()

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    config = OcclusionConfig(**raw)
    config.validate()
    dataset = ForestPersonsDataset(args.root, split="train")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    samples = []
    for item in manifest:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        samples.append(sample)
    if args.limit is not None and args.limit_per_visibility is not None:
        raise ValueError("Use only one of --limit and --limit-per-visibility")
    if args.limit_per_visibility is not None:
        selected = []
        counts = {20: 0, 40: 0, 70: 0, 100: 0}
        for item, sample in zip(manifest, samples):
            visibility = int(item.get("target_visibility", -1))
            if visibility in counts and counts[visibility] < args.limit_per_visibility:
                selected.append(sample)
                counts[visibility] += 1
        if any(count != args.limit_per_visibility for count in counts.values()):
            raise ValueError(f"Insufficient stratified smoke samples: {counts}")
        samples = selected
    elif args.limit is not None:
        samples = samples[: args.limit]
    selected_ids = {int(sample.image_id) for sample in samples}
    selected_manifest = {
        "source_manifest": str(args.manifest.resolve()),
        "selection": "occlusion-cache smoke subset" if len(samples) < len(manifest) else "complete",
        "images": [item for item in manifest if int(item["image_id"]) in selected_ids],
    }

    # Only official train-manifest forest images may donate background crops.
    manifest_by_id = {int(item["image_id"]): item for item in manifest}
    donor_samples = [
        sample for sample in samples
        if str(manifest_by_id[int(sample.image_id)].get("place", "")).lower() == "forest"
    ]
    donors = []
    donor_candidates = 0
    if config.strategy == "vegetation":
        candidates = build_train_background_donors(donor_samples, seed=config.seed)
        donor_candidates = len(candidates)
        donors = filter_vegetation_donors(candidates, args.root / "images")
    if config.strategy == "vegetation" and not donors:
        raise ValueError("No non-overlapping train-forest donor regions were found")

    tracking = wandb_config_from_args(args)
    tracking = WandbConfig(
        mode=tracking.mode,
        project=tracking.project,
        entity=tracking.entity,
        run_name=tracking.run_name,
        group=tracking.group or "phase16a7_occlusion_aware_augmentation",
        tags=(*tracking.tags, "phase16a7", "feature-extraction", config.strategy),
        directory=tracking.directory,
    )
    tracker = ExperimentTracker.start(
        tracking,
        config={
            "phase": "16A.7",
            "operation": "augmented_feature_extraction",
            "strategy": config.strategy,
            "augmentation": asdict(config),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256(args.manifest),
            "images": len(samples),
            "short_side": args.short_side,
            "split": "train_only",
        },
        job_type="inference",
    )
    device = choose_device(args.device)
    processor, model = load_dinov3(device)
    args.final_cache_root.mkdir(parents=True, exist_ok=False)
    args.mvr_cache_root.mkdir(parents=True, exist_ok=False)
    args.examples_dir.mkdir(parents=True, exist_ok=False)
    donor_loader = load_donor_from_root(args.root / "images")
    records = []
    seconds = 0.0
    for index, sample in enumerate(samples, 1):
        with Image.open(sample.image_path) as opened:
            image = opened.convert("RGB")
        augmented, record = apply_occlusion(
            image, sample.annotations, sample.image_id, sample.file_name, config,
            donor_regions=donors, donor_loader=donor_loader,
        )
        started = time.perf_counter()
        intermediate, final, info = extract_mvr_and_final_patch_features(
            augmented, processor, model, device, short_side=args.short_side,
            layer_indices=(3, 6, 9),
        )
        if device.type == "mps":
            torch.mps.synchronize()
        seconds += time.perf_counter() - started
        save_mvr_feature_cache(
            cache_path_for_file(args.mvr_cache_root, sample.file_name), intermediate, info, (3, 6, 9)
        )
        save_feature_cache(
            cache_path_for_file(args.final_cache_root, sample.file_name), final, info
        )
        records.append(record)
        if index <= 12:
            original = image.copy()
            for annotation in sample.annotations:
                x, y, width, height = annotation["bbox"]
                ImageDraw.Draw(original).rectangle((x, y, x + width, y + height), outline="lime", width=3)
                ImageDraw.Draw(augmented).rectangle((x, y, x + width, y + height), outline="lime", width=3)
            canvas = Image.new("RGB", (image.width * 2, image.height))
            canvas.paste(original, (0, 0)); canvas.paste(augmented, (image.width, 0))
            canvas.thumbnail((1800, 900))
            canvas.save(args.examples_dir / f"{index:03d}_{Path(sample.file_name).stem}.jpg", quality=90)
            if sample.annotations:
                boxes = [annotation["bbox"] for annotation in sample.annotations]
                x0 = max(0, int(min(box[0] for box in boxes) - 100))
                y0 = max(0, int(min(box[1] for box in boxes) - 100))
                x1 = min(image.width, int(max(box[0] + box[2] for box in boxes) + 100))
                y1 = min(image.height, int(max(box[1] + box[3] for box in boxes) + 100))
                left_crop = original.crop((x0, y0, x1, y1)).resize((600, 600), Image.Resampling.BICUBIC)
                right_crop = augmented.crop((x0, y0, x1, y1)).resize((600, 600), Image.Resampling.BICUBIC)
                crop_canvas = Image.new("RGB", (1200, 600))
                crop_canvas.paste(left_crop, (0, 0)); crop_canvas.paste(right_crop, (600, 0))
                crop_canvas.save(
                    args.examples_dir / f"{index:03d}_{Path(sample.file_name).stem}_crop.jpg",
                    quality=92,
                )
        if index <= 5 or index % 50 == 0:
            print(f"{index:04d}/{len(samples)} {sample.file_name}", flush=True)

    summary = {
        "strategy": config.strategy,
        "config": asdict(config),
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "split": "train",
        "images": len(samples),
        "augmented_images": sum(bool(record.get("augmented")) for record in records),
        "unmodified_images": sum(not bool(record.get("augmented")) for record in records),
        "augmentation_operations": sum(int(record.get("augmentation_count", 0)) for record in records),
        "augmented_annotations": sum(record["augmented_annotation_count"] for record in records),
        "mixed_components": {
            name: sum(record.get("mixed_component") == name for record in records)
            for name in ("original", "random_erasing", "controlled")
        },
        "donor_regions": len(donors),
        "donor_candidates_before_color_filter": donor_candidates,
        "donor_scope": "same train manifest; official place=forest; no overlap with annotated boxes",
        "short_side": args.short_side,
        "device": str(device),
        "seconds": seconds,
        "seconds_per_image": seconds / max(1, len(samples)),
        "records": records,
        "wandb_run_id": tracker.run_id,
        "wandb_run_url": tracker.run_url,
    }
    for root in (args.final_cache_root, args.mvr_cache_root):
        (root / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.examples_dir / "augmentation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (args.examples_dir / "selected_manifest.json").write_text(
        json.dumps(selected_manifest, indent=2) + "\n"
    )
    tracker.log({
        "feature_extraction": {
            key: value for key, value in summary.items()
            if key in {
                "images", "augmented_images", "unmodified_images",
                "augmentation_operations", "augmented_annotations", "seconds",
                "seconds_per_image", "donor_regions",
            }
        }
    })
    tracker.update_summary({"feature_extraction": summary})
    tracker.finish()


if __name__ == "__main__":
    main()
