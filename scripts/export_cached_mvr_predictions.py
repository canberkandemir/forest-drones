#!/usr/bin/env python3
"""Export canonical predictions from a frozen cached-feature MVR-FCOS head."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    cache_path_for_file,
    decode_fcos_predictions,
    load_feature_cache,
    load_mvr_feature_cache,
)
from forestpersons.evaluation import EvaluationPrediction, predictions_to_coco_results


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    dataset = ForestPersonsDataset(args.root, split=args.split)
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    items = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    samples = []
    for item in items:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        samples.append(sample)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "mvr":
        raise ValueError("Expected a frozen Full-MVR checkpoint")
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    model = DINOv3MVRFCOSHead().to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    predictions: list[EvaluationPrediction] = []
    elapsed = 0.0
    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            final, info = load_feature_cache(
                cache_path_for_file(args.final_cache_root, sample.file_name)
            )
            intermediate, mvr_info, layers = load_mvr_feature_cache(
                cache_path_for_file(args.mvr_cache_root, sample.file_name)
            )
            if info != mvr_info or layers != (3, 6, 9):
                raise ValueError(f"MVR cache mismatch for {sample.file_name}")
            features = torch.cat((intermediate, final.unsqueeze(0)), dim=0).to(device)
            started = time.perf_counter()
            logits, raw_box, centerness = model(features)
            decoded = decode_fcos_predictions(
                logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                conf_threshold=0.001, nms_threshold=0.50, topk=300,
            )
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed += time.perf_counter() - started
            predictions.extend(
                EvaluationPrediction(
                    image_id=int(sample.image_id),
                    box=[float(value) for value in item["box"]],
                    confidence=float(item["confidence"]),
                )
                for item in decoded
            )
            if index % 100 == 0 or index == len(samples):
                print(f"predictions: {index}/{len(samples)}", flush=True)

    output = predictions_to_coco_results(predictions)
    prediction_path = args.output_dir / "predictions_coco.json"
    prediction_path.write_text(json.dumps(output) + "\n", encoding="utf-8")
    metadata = {
        "split": args.split,
        "images": len(samples),
        "predictions": len(output),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": digest(args.manifest),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "candidate_floor": 0.001,
        "nms_iou": 0.50,
        "topk": 300,
        "seconds": elapsed,
        "seconds_per_image": elapsed / len(samples),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
