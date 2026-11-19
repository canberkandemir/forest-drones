#!/usr/bin/env python3
"""Export unchanged person-detector predictions for ForestBelongings.

Only records marked eligible by the frozen Phase 10 manifest are processed by
default.  The script performs inference and writes COCO detection results; it
does not tune thresholds or upload images/checkpoints to W&B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
for path in (PROJECT / "src", PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.evaluation import EvaluationPrediction, predictions_to_coco_results  # noqa: E402
from forestpersons.experiment_tracking import (  # noqa: E402
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_selected_records(
    manifest: Path, image_root: Path, include_overlap_excluded: bool = False
) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    if not include_overlap_excluded:
        records = [row for row in records if bool(row["primary_evaluation_eligible"])]
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in records:
        image_id = int(row["image_id"])
        if image_id in seen:
            raise ValueError(f"duplicate image_id in manifest: {image_id}")
        seen.add(image_id)
        image_path = image_root / str(row["file_name"])
        if not image_path.is_file() or image_path.is_symlink():
            raise FileNotFoundError(f"missing or symlinked image: {image_path}")
        selected.append({**row, "image_path": image_path})
    if not selected:
        raise ValueError("manifest selection is empty")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model-kind", choices=("yolo", "mvr"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--candidate-floor", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--include-overlap-excluded", action="store_true")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--protocol-id", default="phase10b_forestbelongings_inference_v1")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_group is None:
        args.wandb_group = "phase10b_forestbelongings_inference"
    if args.wandb_run_name is None:
        args.wandb_run_name = f"phase10b_forestbelongings_{args.model_kind}"
    return args


def _mps_device(requested: str) -> torch.device:
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 10B inference requires online W&B tracking")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {args.output_dir}")
    checkpoint_hash = sha256(args.checkpoint)
    manifest_hash = sha256(args.manifest)
    records = load_selected_records(
        args.manifest, args.image_root, args.include_overlap_excluded
    )
    if args.max_images is not None:
        records = records[: args.max_images]
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "protocol": args.protocol_id,
            "dataset_revision": "380f4c82be633135bd73dcc477efa928d5738842",
            "manifest_sha256": manifest_hash,
            "primary_only": not args.include_overlap_excluded,
            "images": len(records),
            "model_kind": args.model_kind,
            "checkpoint_sha256": checkpoint_hash,
            "candidate_floor": args.candidate_floor,
            "nms_iou": args.nms_iou,
            "topk": args.topk,
            "uploads_media_or_checkpoints": False,
        },
        job_type="inference",
    )
    predictions: list[EvaluationPrediction] = []
    elapsed = 0.0
    peak_mps = 0
    model_name = args.model_kind
    try:
        if args.model_kind == "yolo":
            from ultralytics import YOLO

            model = YOLO(args.checkpoint)
            for index, record in enumerate(records, 1):
                started = time.perf_counter()
                result = model.predict(
                    source=str(record["image_path"]), conf=args.candidate_floor,
                    iou=args.nms_iou, imgsz=args.imgsz, device=args.device,
                    max_det=args.topk, verbose=False,
                )[0]
                if args.device == "mps":
                    torch.mps.synchronize()
                    peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
                elapsed += time.perf_counter() - started
                if result.boxes is not None:
                    for box in result.boxes:
                        if int(box.cls[0]) != 0:
                            continue
                        predictions.append(EvaluationPrediction(
                            image_id=int(record["image_id"]),
                            box=[float(value) for value in box.xyxy[0].cpu().tolist()],
                            confidence=float(box.conf[0]),
                        ))
                if index % 50 == 0 or index == len(records):
                    print(f"yolo: {index}/{len(records)}", flush=True)
        else:
            from forestpersons.dinov3_detector import decode_fcos_predictions
            from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
            from scripts.evaluate_dinov3_lora_mvr_fcos import load_arm
            from scripts.train_dinov3_lora_mvr_fcos import MVR_LAYERS

            device = _mps_device(args.device)
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr":
                raise ValueError("expected a frozen-vs-LoRA Full-MVR checkpoint")
            processor, backbone, head = load_arm(checkpoint, device)
            short_side = int(checkpoint["training_config"]["short_side"])
            model_name = f"mvr_{checkpoint['arm']}"
            with torch.inference_mode():
                for index, record in enumerate(records, 1):
                    with Image.open(record["image_path"]) as opened:
                        image = opened.convert("RGB")
                    started = time.perf_counter()
                    features, info = extract_lora_multilayer_patch_features(
                        image, processor, backbone, device,
                        short_side=short_side, layer_indices=MVR_LAYERS,
                    )
                    logits, raw_box, centerness = head(features)
                    decoded = decode_fcos_predictions(
                        logits.detach().cpu(), raw_box.detach().cpu(),
                        centerness.detach().cpu(), info,
                        conf_threshold=args.candidate_floor,
                        nms_threshold=args.nms_iou, topk=args.topk,
                    )
                    if device.type == "mps":
                        torch.mps.synchronize()
                        peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
                    elapsed += time.perf_counter() - started
                    predictions.extend(EvaluationPrediction(
                        image_id=int(record["image_id"]),
                        box=[float(value) for value in item["box"]],
                        confidence=float(item["confidence"]),
                    ) for item in decoded)
                    if index % 50 == 0 or index == len(records):
                        print(f"{model_name}: {index}/{len(records)}", flush=True)

        args.output_dir.mkdir(parents=True)
        output = predictions_to_coco_results(predictions)
        (args.output_dir / "predictions_coco.json").write_text(
            json.dumps(output) + "\n", encoding="utf-8"
        )
        metadata = {
            "protocol": args.protocol_id,
            "model": model_name,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_hash,
            "images": len(records),
            "predictions": len(output),
            "candidate_floor": args.candidate_floor,
            "nms_iou": args.nms_iou,
            "topk": args.topk,
            "seconds": elapsed,
            "seconds_per_image": elapsed / len(records),
            "peak_mps_driver_bytes": peak_mps,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        (args.output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        tracker.log({"inference": metadata})
        tracker.update_summary(metadata)
        print(json.dumps(metadata, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
