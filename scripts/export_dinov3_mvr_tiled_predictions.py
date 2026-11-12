#!/usr/bin/env python3
"""Export Full-MVR FCOS predictions from a fixed overlapping tile grid."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from forestpersons.dinov3_detector import decode_fcos_predictions
from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
from forestpersons.evaluation import EvaluationPrediction, predictions_to_coco_results
from forestpersons.mvr_tiling import grid_tiles, map_tile_box, suppress_duplicates
from scripts.evaluate_dinov3_lora_mvr_fcos import load_arm
from scripts.export_dinov3_mvr_raw_candidates import collect_samples
from scripts.train_dinov3_lora_mvr_fcos import MVR_LAYERS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(2, 3), required=True)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--candidate-floor", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--max-detections", type=int, default=300)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr":
        raise ValueError("Expected a Frozen-vs-LoRA Full-MVR checkpoint")
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    processor, backbone, head = load_arm(checkpoint, device)
    samples = collect_samples(args.root, args.manifest, args.max_images)
    short_side = int(checkpoint["training_config"]["short_side"])
    predictions: list[EvaluationPrediction] = []
    per_image: list[dict[str, Any]] = []
    total_seconds = 0.0
    total_tiles = 0
    total_before_nms = 0
    total_removed = 0
    scale_values: list[float] = []
    peak_mps = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0

    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            with Image.open(sample.image_path) as opened:
                image = opened.convert("RGB")
            tiles = grid_tiles(
                image.width, image.height, args.grid, args.grid,
                overlap_fraction=args.overlap,
            )
            mapped: list[dict[str, object]] = []
            started = time.perf_counter()
            for tile_index, tile in enumerate(tiles):
                crop = image.crop((tile.x0, tile.y0, tile.x1, tile.y1))
                scale_values.append(short_side / min(crop.size))
                features, info = extract_lora_multilayer_patch_features(
                    crop, processor, backbone, device,
                    short_side=short_side, layer_indices=MVR_LAYERS,
                )
                logits, raw_box, centerness = head(features)
                decoded = decode_fcos_predictions(
                    logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                    conf_threshold=args.candidate_floor,
                    nms_threshold=args.nms_iou,
                    topk=args.max_detections,
                )
                for item in decoded:
                    box = map_tile_box(item["box"], tile, image.width, image.height)
                    if box is not None:
                        mapped.append({
                            "box": box,
                            "confidence": float(item["confidence"]),
                            "tile_index": tile_index,
                        })
            final, removed = suppress_duplicates(
                mapped, nms_iou=args.nms_iou, max_detections=args.max_detections
            )
            if device.type == "mps":
                torch.mps.synchronize()
                peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
            elapsed = time.perf_counter() - started
            total_seconds += elapsed
            total_tiles += len(tiles)
            total_before_nms += len(mapped)
            total_removed += removed
            image_id = int(sample.image_id)
            predictions.extend(
                EvaluationPrediction(
                    image_id=image_id,
                    box=[float(value) for value in item["box"]],
                    confidence=float(item["confidence"]),
                )
                for item in final
            )
            per_image.append({
                "image_id": image_id,
                "file_name": sample.file_name,
                "width": image.width,
                "height": image.height,
                "tiles": len(tiles),
                "predictions_before_cross_tile_nms": len(mapped),
                "predictions_after_cross_tile_nms": len(final),
                "duplicates_removed": removed,
                "seconds": elapsed,
            })
            if index % 25 == 0 or index == len(samples):
                print(f"{checkpoint['arm']} grid{args.grid}: {index}/{len(samples)}", flush=True)

    (args.output_dir / "predictions_coco.json").write_text(
        json.dumps(predictions_to_coco_results(predictions)) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "per_image.csv", per_image)
    metadata = {
        "arm": checkpoint["arm"],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "images": len(samples),
        "grid": [args.grid, args.grid],
        "overlap_fraction": args.overlap,
        "short_side": short_side,
        "candidate_floor": args.candidate_floor,
        "local_nms_iou": args.nms_iou,
        "cross_tile_nms_iou": args.nms_iou,
        "local_and_global_max_detections": args.max_detections,
        "tiles_total": total_tiles,
        "tiles_per_image": total_tiles / len(samples),
        "predictions_before_cross_tile_nms": total_before_nms,
        "predictions_after_cross_tile_nms": len(predictions),
        "duplicates_removed": total_removed,
        "mean_tile_resize_scale_to_short_side": sum(scale_values) / len(scale_values),
        "seconds": total_seconds,
        "seconds_per_image": total_seconds / len(samples),
        "seconds_per_tile": total_seconds / total_tiles,
        "peak_mps_driver_bytes": peak_mps,
        "box_mapping": "tile-local XYXY translated to original image and clipped",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
