#!/usr/bin/env python3
"""Evaluate one frozen detector on canonical AOS integral images.

This intentionally selects one no-AHE canonical product per official scene.
Augmented focal-plane/rotation products are not treated as independent samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_custom_metrics,
    evaluate_pycocotools,
    predictions_to_coco_results,
)


SUFFIX = "_rot000_fpH0.00_rx0.0_ry0.0.png"
SPLITS = ("TRAIN", "VALID", "TEST")


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--integral-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("yolo", "dino"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--prediction-floor", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def labels(path: Path, image_id: str, width: int, height: int) -> list[EvaluationGroundTruth]:
    result = []
    for row, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or int(fields[0]) != 0:
            raise ValueError(f"Invalid AOS one-class label: {path}:{row}")
        xc, yc, bw, bh = map(float, fields[1:])
        if not all(0.0 <= value <= 1.0 for value in (xc, yc, bw, bh)):
            raise ValueError(f"Out-of-range AOS label: {path}:{row}")
        box = [(xc - bw / 2) * width, (yc - bh / 2) * height,
               (xc + bw / 2) * width, (yc + bh / 2) * height]
        if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid decoded AOS box: {path}:{row}: {box}")
        result.append(EvaluationGroundTruth(
            image_id=image_id, annotation_id=f"{image_id}:{row}", box=box,
            visibility_level=100, pose="AOS integral",
        ))
    return result


def discover(root: Path) -> tuple[list[dict], dict[str, list[EvaluationGroundTruth]]]:
    rgb_root = root / "SARAOS" / "AOS"
    samples = []
    gt_by_image = {}
    seen_stems = set()
    for split in SPLITS:
        for scene_dir in sorted((rgb_root / split).iterdir()):
            if not scene_dir.is_dir():
                continue
            images = sorted(scene_dir.glob(f"*{SUFFIX}"))
            if len(images) != 1:
                raise ValueError(f"Expected one canonical product for {split}/{scene_dir.name}, found {len(images)}")
            image = images[0]
            label = image.with_suffix(".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            with Image.open(image) as opened:
                opened.verify()
                width, height = opened.size
            if (width, height) != (512, 512):
                raise ValueError(f"Unexpected AOS size for {image}: {(width, height)}")
            stem_key = (split, scene_dir.name, image.stem)
            if stem_key in seen_stems:
                raise ValueError(f"Duplicate canonical sample: {stem_key}")
            seen_stems.add(stem_key)
            image_id = f"{split}:{scene_dir.name}"
            gt = labels(label, image_id, width, height)
            gt_by_image[image_id] = gt
            samples.append({"image_id": image_id, "split": split, "scene": scene_dir.name,
                            "image": image, "label": label, "width": width, "height": height,
                            "ground_truth": len(gt)})
    if len(samples) != 18 or sum(item["ground_truth"] for item in samples) != 99:
        raise ValueError("Canonical AOS inventory mismatch; expected 18 images and 99 people")
    return samples, gt_by_image


def run_yolo(samples, checkpoint: Path, args: argparse.Namespace):
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    predictions = {}
    start = time.perf_counter()
    results = model.predict([str(item["image"]) for item in samples], imgsz=args.yolo_imgsz,
                            conf=args.prediction_floor, iou=args.nms_iou, device=args.device,
                            verbose=False, stream=False)
    for item, result in zip(samples, results, strict=True):
        predictions[item["image_id"]] = [
            EvaluationPrediction(image_id=item["image_id"], box=list(map(float, box)),
                                 confidence=float(score))
            for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), strict=True)
        ]
    return predictions, time.perf_counter() - start


def run_dino(samples, checkpoint: Path, args: argparse.Namespace):
    import torch
    from forestpersons.dinov3_detector import choose_device, decode_fcos_predictions
    from forestpersons.dinov3_lora import extract_lora_patch_features, load_lora_fcos_checkpoint
    device = choose_device(args.device)
    processor, backbone, head, metadata = load_lora_fcos_checkpoint(checkpoint, device)
    backbone.eval(); head.eval()
    predictions = {}
    start = time.perf_counter()
    with torch.inference_mode():
        for item in samples:
            image = Image.open(item["image"]).convert("RGB")
            features, info = extract_lora_patch_features(image, processor, backbone, device, short_side=args.short_side)
            class_logits, box_raw, centerness = head(features)
            decoded = decode_fcos_predictions(class_logits.detach().cpu(), box_raw.detach().cpu(),
                                              centerness.detach().cpu(), info,
                                              conf_threshold=args.prediction_floor, nms_threshold=args.nms_iou)
            predictions[item["image_id"]] = [EvaluationPrediction(image_id=item["image_id"], box=x["box"], confidence=float(x["confidence"])) for x in decoded]
    if device.type == "mps":
        torch.mps.synchronize()
    return predictions, time.perf_counter() - start


def main() -> None:
    parsed = args()
    if parsed.output_dir.exists() and any(parsed.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {parsed.output_dir}")
    parsed.output_dir.mkdir(parents=True)
    samples, gt_by_image = discover(parsed.integral_root)
    image_ids = [item["image_id"] for item in samples]
    predictions, seconds = run_yolo(samples, parsed.checkpoint, parsed) if parsed.model == "yolo" else run_dino(samples, parsed.checkpoint, parsed)
    gt = [item for values in gt_by_image.values() for item in values]
    flat = [item for values in predictions.values() for item in values]
    custom = evaluate_custom_metrics(gt_by_image, predictions, image_ids, parsed.confidence, iou_threshold=0.50)
    coco = evaluate_pycocotools(gt, flat, image_ids)
    if not coco.get("available"):
        raise RuntimeError(coco.get("error"))
    manifest = {"dataset": "official AOS canonical integral images", "canonical_suffix": SUFFIX,
                "selection": "one no-AHE product per scene; all official TRAIN/VALID/TEST scenes",
                "images": [{**item, "image": str(item["image"]), "label": str(item["label"])} for item in samples]}
    summary = {"model": parsed.model, "checkpoint": str(parsed.checkpoint.resolve()),
               "checkpoint_sha256": sha256(parsed.checkpoint), "images": len(samples),
               "ground_truth_people": len(gt), "resolution": [512, 512],
               "confidence": parsed.confidence, "prediction_floor": parsed.prediction_floor,
               "nms_iou": parsed.nms_iou, "custom_iou50": custom, "coco": coco,
               "timing_seconds": seconds, "seconds_per_image": seconds / len(samples),
               "zero_shot_cross_dataset": True,
               "note": "Canonical AOS integral coordinates; not raw-frame geometry."}
    (parsed.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (parsed.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (parsed.output_dir / "raw_predictions_xyxy.json").write_text(
        json.dumps({image_id: [
            {"box": prediction.box, "confidence": prediction.confidence}
            for prediction in values
        ] for image_id, values in predictions.items()}, indent=2) + "\n"
    )
    (parsed.output_dir / "predictions.json").write_text(json.dumps(predictions_to_coco_results(flat), indent=2) + "\n")
    print(json.dumps({"model": parsed.model, "images": len(samples), "gt": len(gt), "metrics": summary["custom_iou50"]["overall"]}, indent=2))


if __name__ == "__main__":
    main()
