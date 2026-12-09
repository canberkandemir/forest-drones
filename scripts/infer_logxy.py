#!/usr/bin/env python3
"""Run portable single-image or folder inference with a verified LogXY checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from PIL import Image
import torch

from forestpersons.runtime import (
    DEVICE_HELP,
    autocast_context,
    select_device,
    validate_precision,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def images_from_input(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(path)


def load_mvr_predictor(
    checkpoint_path: Path, device: torch.device, short_side: int, precision: str
):
    from forestpersons.dinov3_detector import (
        DINOv3MVRFCOSHead,
        DINOv3NNUNetMVRFCOSHead,
        DINOv3UNetMVRFCOSHead,
        decode_fcos_predictions,
        extract_mvr_and_final_patch_features,
        load_dinov3,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("experiment") == "frozen_vs_lora_full_mvr":
        from forestpersons.dinov3_lora import (
            LoRAConfig,
            extract_lora_multilayer_patch_features,
            load_dinov3_with_lora,
            load_lora_state_dict,
        )
        arm = str(checkpoint["arm"])
        if arm == "lora":
            values = checkpoint["lora_config"]
            config = LoRAConfig(
                rank=int(values["rank"]), alpha=float(values["alpha"]),
                dropout=float(values["dropout"]), target_suffixes=tuple(values["target_suffixes"]),
            )
            processor, backbone, _ = load_dinov3_with_lora(
                device, config, model_id=str(checkpoint["backbone_model_id"])
            )
            load_lora_state_dict(backbone, checkpoint["lora_state"])
        elif arm == "frozen":
            processor, backbone = load_dinov3(device)
        else:
            raise ValueError(f"Unsupported online arm {arm!r}")
        head = DINOv3MVRFCOSHead().to(device)
        head.load_state_dict(checkpoint["head_state"], strict=True)
        canonical = bool(checkpoint["training_config"].get("canonical_final_layer", False))
        def extract(image: Image.Image):
            return extract_lora_multilayer_patch_features(
                image, processor, backbone, device, short_side=short_side,
                layer_indices=(3, 6, 9, 12), canonical_final_layer=canonical,
            )
        stride = 16
    else:
        arm = checkpoint.get("arm")
        constructors = {
            "mvr": DINOv3MVRFCOSHead,
            "unet": DINOv3UNetMVRFCOSHead,
            "nnunet": DINOv3NNUNetMVRFCOSHead,
        }
        if arm not in constructors:
            raise ValueError("Checkpoint is not a supported Full-MVR detector")
        processor, backbone = load_dinov3(device)
        head = constructors[arm]().to(device)
        head.load_state_dict(checkpoint["model_state"], strict=True)
        def extract(image: Image.Image):
            intermediate, final, info = extract_mvr_and_final_patch_features(
                image, processor, backbone, device, short_side=short_side,
                layer_indices=(3, 6, 9),
            )
            return torch.cat((intermediate, final.unsqueeze(0)), dim=0), info
        stride = 8 if arm in {"unet", "nnunet"} else 16
    head.eval(); backbone.eval()

    def predict(image: Image.Image, threshold: float, nms: float, topk: int) -> list[dict[str, Any]]:
        with torch.inference_mode(), autocast_context(precision, device):
            features, info = extract(image)
            logits, raw_box, centerness = head(features)
            return decode_fcos_predictions(
                logits.float().cpu(), raw_box.float().cpu(), centerness.float().cpu(), info,
                conf_threshold=threshold, nms_threshold=nms, topk=topk, stride=stride,
            )
    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mvr", "yolo11s"), required=True)
    parser.add_argument("--modality", choices=("rgb", "thermal"), default="rgb")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image or non-recursive image folder")
    parser.add_argument("--output", type=Path, required=True, help="JSON output; must not already exist")
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument(
        "--precision", choices=("fp32", "fp16", "bf16"), default="fp32",
        help="Explicit inference precision; reduced precision is CUDA-only",
    )
    parser.add_argument("--threshold", type=float, required=True, help="Calibration-selected threshold")
    parser.add_argument("--nms-threshold", type=float, default=0.50)
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    paths = images_from_input(args.input)
    if not paths:
        raise ValueError(f"No supported images found in {args.input}")
    device = select_device(args.device)
    validate_precision(args.precision, device)
    if args.model == "mvr":
        predictor: Callable[..., list[dict[str, Any]]] = load_mvr_predictor(
            args.checkpoint, device, args.short_side, args.precision
        )
    else:
        if args.precision == "bf16":
            raise ValueError("YOLO wrapper does not enable BF16; use fp32 or CUDA fp16")
        from ultralytics import YOLO
        yolo = YOLO(args.checkpoint)
    rows = []
    for path in paths:
        with Image.open(path) as opened:
            image = opened.convert("L").convert("RGB") if args.modality == "thermal" else opened.convert("RGB")
        if args.model == "mvr":
            detections = predictor(image, args.threshold, args.nms_threshold, args.topk)
        else:
            result = yolo.predict(
                source=image, conf=args.threshold, iou=args.nms_threshold,
                imgsz=args.yolo_imgsz, device=str(device),
                half=args.precision == "fp16", verbose=False,
            )[0]
            detections = [] if result.boxes is None else [
                {"box": [float(v) for v in box.xyxy[0].cpu()], "confidence": float(box.conf[0])}
                for box in result.boxes if int(box.cls[0]) == 0
            ]
        rows.append({"image": str(path), "detections": detections})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "images": len(rows), "output": str(args.output),
        "device": str(device), "precision": args.precision,
    }))


if __name__ == "__main__":
    main()
