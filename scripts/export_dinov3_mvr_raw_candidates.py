#!/usr/bin/env python3
"""Export compact raw FCOS candidates from a completed Frozen/LoRA MVR arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import decode_fcos_predictions
from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
from forestpersons.evaluation import EvaluationPrediction, predictions_to_coco_results
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays
from scripts.evaluate_dinov3_lora_mvr_fcos import load_arm
from scripts.train_dinov3_lora_mvr_fcos import MVR_LAYERS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_samples(root: Path, manifest_path: Path, max_images: int | None) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    if max_images is not None:
        items = items[:max_images]
    samples = []
    for item in items:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        if not sample.image_path.is_file():
            raise FileNotFoundError(sample.image_path)
        samples.append(sample)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-images", type=int)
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
    image_ids: list[int] = []
    offsets = [0]
    boxes: list[np.ndarray] = []
    classes: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    flat_indices: list[np.ndarray] = []
    canonical: list[EvaluationPrediction] = []
    elapsed = 0.0
    peak_mps = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0
    short_side = int(checkpoint["training_config"]["short_side"])
    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            with Image.open(sample.image_path) as opened:
                image = opened.convert("RGB")
            started = time.perf_counter()
            features, info = extract_lora_multilayer_patch_features(
                image, processor, backbone, device,
                short_side=short_side, layer_indices=MVR_LAYERS,
            )
            logits, raw_box, centerness = head(features)
            raw = decode_raw_candidate_arrays(logits, raw_box, centerness, info)
            decoded = decode_fcos_predictions(
                logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                conf_threshold=0.001, nms_threshold=0.50, topk=300,
            )
            if device.type == "mps":
                torch.mps.synchronize()
                peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
            elapsed += time.perf_counter() - started
            image_id = int(sample.image_id)
            image_ids.append(image_id)
            boxes.append(raw["boxes"]); classes.append(raw["class_scores"])
            centers.append(raw["centerness_scores"]); flat_indices.append(raw["flat_indices"])
            offsets.append(offsets[-1] + len(raw["boxes"]))
            canonical.extend(
                EvaluationPrediction(image_id=image_id, box=item["box"], confidence=item["confidence"])
                for item in decoded
            )
            if index % 50 == 0 or index == len(samples):
                print(f"{checkpoint['arm']}: {index}/{len(samples)}", flush=True)
    np.savez_compressed(
        args.output_dir / "raw_candidates.npz",
        image_ids=np.asarray(image_ids, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=np.concatenate(boxes, axis=0),
        class_scores=np.concatenate(classes),
        centerness_scores=np.concatenate(centers),
        flat_indices=np.concatenate(flat_indices),
    )
    (args.output_dir / "canonical_predictions_coco.json").write_text(
        json.dumps(predictions_to_coco_results(canonical)) + "\n", encoding="utf-8"
    )
    metadata = {
        "arm": checkpoint["arm"], "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
        "images": len(samples), "raw_candidates": offsets[-1],
        "canonical_predictions": len(canonical), "short_side": short_side,
        "mvr_layers": list(MVR_LAYERS), "candidate_floor": 0.001,
        "topk": 300, "nms_iou": 0.50, "seconds": elapsed,
        "seconds_per_image": elapsed / len(samples), "peak_mps_driver_bytes": peak_mps,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
