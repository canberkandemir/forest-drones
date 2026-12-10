#!/usr/bin/env python3
"""Run portable single-image or folder inference with a verified LogXY checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
import torch

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import (
    DEVICE_HELP,
    autocast_context,
    peak_memory_bytes,
    select_device,
    synchronize,
    validate_precision,
)
from forestpersons.thermal_sahi import (
    build_tile_boxes,
    map_tile_detections,
    merge_detections_nms,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def images_from_input(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(path)


def render_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    output_path: Path,
) -> None:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        score = float(det["confidence"])
        draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64), width=2)
        draw.text((max(0.0, x1 + 2.0), max(0.0, y1 + 2.0)), f"{score:.2f}", fill=(255, 255, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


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
        mvr_layers = tuple(int(v) for v in checkpoint.get("mvr_layers", (3, 6, 9, 12)))
        mvr_branch_dim = checkpoint.get("mvr_branch_dim")
        if arm == "mvr" and (mvr_layers != (3, 6, 9, 12) or mvr_branch_dim is not None):
            head = DINOv3MVRFCOSHead(
                layer_count=len(mvr_layers),
                branch_dim=int(mvr_branch_dim or 64),
                tower_mode=str(checkpoint.get("tower_mode", "shared")),
            ).to(device)
        else:
            head = constructors[arm]().to(device)
        head.load_state_dict(checkpoint["model_state"], strict=True)
        def extract(image: Image.Image):
            intermediate, final, info = extract_mvr_and_final_patch_features(
                image, processor, backbone, device, short_side=short_side,
                layer_indices=(3, 6, 9),
            )
            if mvr_layers == (3, 6, 9, 12):
                return torch.cat((intermediate, final.unsqueeze(0)), dim=0), info
            from forestpersons.dinov3_detector import select_cached_mvr_layers
            return select_cached_mvr_layers(intermediate, final, (3, 6, 9), mvr_layers), info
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


def load_dino_unet_predictor(
    checkpoint_path: Path,
    device: torch.device,
    image_size: tuple[int, int],
    precision: str,
    *,
    mask_threshold: float = 0.50,
    min_area: int = 8,
    local_files_only: bool = False,
):
    from forestpersons.segmentation import (
        load_dino_unet_inspired,
        mask_probabilities_to_detections,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("trainable_state") or checkpoint.get("model_state")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint does not contain a DinoUNetInspired trainable_state: {checkpoint_path}")
    saved_size = checkpoint.get("image_size")
    resolved_size = tuple(int(v) for v in saved_size) if saved_size else tuple(int(v) for v in image_size)
    if resolved_size[0] % 16 != 0 or resolved_size[1] % 16 != 0:
        raise ValueError(f"DinoUNetInspired image size must be divisible by 16, got {resolved_size}")

    model_id = str(checkpoint.get("backbone_model_id", "facebook/dinov3-vits16-pretrain-lvd1689m"))
    model = load_dino_unet_inspired(model_id=model_id, local_files_only=local_files_only)
    model.load_trainable_state_dict(state)
    model = model.to(device)
    model.eval()

    def predict(image: Image.Image, threshold: float, nms: float, topk: int) -> list[dict[str, Any]]:
        source_size = image.size  # (width, height)
        resized = image.resize((resolved_size[1], resolved_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.inference_mode(), autocast_context(precision, device):
            prob_map = torch.sigmoid(model(tensor)).squeeze(0).squeeze(0).float().cpu().numpy()
        dets = mask_probabilities_to_detections(
            prob_map,
            source_size=source_size,
            mask_threshold=mask_threshold,
            minimum_area=min_area,
        )
        filtered = [d for d in dets if float(d["confidence"]) >= threshold]
        if nms < 1.0 and filtered:
            return merge_detections_nms(filtered, iou_threshold=nms, topk=topk)
        return filtered[:topk]

    return predict


def predict_with_optional_sahi(
    image: Image.Image,
    predict_fn: Callable[[Image.Image, float, float, int], list[dict[str, Any]]],
    *,
    threshold: float,
    nms_threshold: float,
    topk: int,
    sahi_tiles: str,
    sahi_overlap: float,
) -> list[dict[str, Any]]:
    if sahi_tiles == "none":
        return predict_fn(image, threshold, nms_threshold, topk)
    width, height = image.size
    tile_boxes = build_tile_boxes(width, height, grid_x=2, grid_y=2, overlap=sahi_overlap)
    collected: list[dict[str, Any]] = []
    if sahi_tiles == "full+2x2":
        collected.extend(predict_fn(image, threshold, nms_threshold, topk))
    for tile_box in tile_boxes:
        crop = image.crop(tile_box)
        local_dets = predict_fn(crop, threshold, nms_threshold, topk)
        collected.extend(map_tile_detections(local_dets, tile_box, width, height))
    return merge_detections_nms(collected, iou_threshold=nms_threshold, topk=topk)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mvr", "yolo11s", "dino_unet"), required=True)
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
    parser.add_argument("--mask-threshold", type=float, default=0.50, help="Binary mask threshold for --model dino_unet")
    parser.add_argument("--min-area", type=int, default=8, help="Minimum connected-component pixel area for --model dino_unet")
    parser.add_argument(
        "--dino-unet-size", type=int, nargs=2, metavar=("H", "W"), default=(256, 320),
        help="Input (height, width) divisible by 16 for --model dino_unet (overridden if saved in checkpoint)",
    )
    parser.add_argument(
        "--local-files-only", action="store_true",
        help="Require pretrained Hugging Face backbone weights to be cached locally",
    )
    parser.add_argument(
        "--sahi-tiles", choices=("none", "2x2", "full+2x2"), default="none",
        help="Optional overlapping 2x2 tiled (SAHI) inference mode for small/high-altitude targets",
    )
    parser.add_argument("--sahi-overlap", type=float, default=0.20, help="Tile overlap fraction in [0, 0.5)")
    parser.add_argument(
        "--visualize-dir", type=Path, default=None,
        help="Optional directory to save bounding-box overlays (never uploaded to W&B)",
    )
    parser.add_argument(
        "--track-wandb", action="store_true",
        help="Initialize mandatory online W&B tracking and log aggregate inference metrics/latency",
    )
    add_wandb_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    paths = images_from_input(args.input)
    if not paths:
        raise ValueError(f"No supported images found in {args.input}")
    device = select_device(args.device)
    validate_precision(args.precision, device)

    tracker: ExperimentTracker | None = None
    if args.track_wandb:
        tracking = wandb_config_from_args(args)
        tracker = ExperimentTracker.start(
            WandbConfig(
                mode=tracking.mode,
                project=tracking.project,
                entity=tracking.entity,
                run_name=tracking.run_name or f"infer_{args.model}_{args.modality}_{args.sahi_tiles}",
                group=tracking.group or "logxy_inference",
                tags=(*tracking.tags, "inference", args.model, args.modality, f"sahi-{args.sahi_tiles}"),
                directory=tracking.directory,
                local_root=tracking.local_root,
                phase=tracking.phase or "inference",
            ),
            config={
                "model": args.model,
                "modality": args.modality,
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": sha256_file(args.checkpoint),
                "images": len(paths),
                "device": str(device),
                "precision": args.precision,
                "threshold": args.threshold,
                "nms_threshold": args.nms_threshold,
                "topk": args.topk,
                "short_side": args.short_side,
                "yolo_imgsz": args.yolo_imgsz,
                "mask_threshold": args.mask_threshold if args.model == "dino_unet" else None,
                "sahi_tiles": args.sahi_tiles,
                "sahi_overlap": args.sahi_overlap if args.sahi_tiles != "none" else None,
            },
            job_type="inference",
        )

    try:
        if args.model == "mvr":
            predictor: Callable[..., list[dict[str, Any]]] = load_mvr_predictor(
                args.checkpoint, device, args.short_side, args.precision
            )
        elif args.model == "dino_unet":
            predictor = load_dino_unet_predictor(
                args.checkpoint,
                device,
                (int(args.dino_unet_size[0]), int(args.dino_unet_size[1])),
                args.precision,
                mask_threshold=args.mask_threshold,
                min_area=args.min_area,
                local_files_only=args.local_files_only,
            )
        else:
            if args.precision == "bf16":
                raise ValueError("YOLO wrapper does not enable BF16; use fp32 or CUDA fp16")
            from ultralytics import YOLO, settings
            settings.update({"wandb": False})
            yolo = YOLO(args.checkpoint)

            def predictor(image: Image.Image, threshold: float, nms: float, topk: int) -> list[dict[str, Any]]:
                result = yolo.predict(
                    source=image, conf=threshold, iou=nms, max_det=topk,
                    imgsz=args.yolo_imgsz, device=str(device),
                    half=args.precision == "fp16", verbose=False,
                )[0]
                return [] if result.boxes is None else [
                    {"box": [float(v) for v in box.xyxy[0].cpu()], "confidence": float(box.conf[0])}
                    for box in result.boxes if int(box.cls[0]) == 0
                ]

        rows = []
        total_detections = 0
        started = time.perf_counter()
        for path in paths:
            with Image.open(path) as opened:
                image = opened.convert("L").convert("RGB") if args.modality == "thermal" else opened.convert("RGB")
            detections = predict_with_optional_sahi(
                image,
                predictor,
                threshold=args.threshold,
                nms_threshold=args.nms_threshold,
                topk=args.topk,
                sahi_tiles=args.sahi_tiles,
                sahi_overlap=args.sahi_overlap,
            )
            total_detections += len(detections)
            rows.append({"image": str(path), "detections": detections})
            if args.visualize_dir is not None:
                render_detections(image, detections, args.visualize_dir / f"{path.stem}_pred.png")
        synchronize(device)
        wall_seconds = time.perf_counter() - started
        ms_per_image = (wall_seconds / max(1, len(rows))) * 1000.0
        peak_mem = peak_memory_bytes(device)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        summary: dict[str, Any] = {
            "images": len(rows),
            "total_detections": total_detections,
            "detections_per_image": total_detections / max(1, len(rows)),
            "output": str(args.output),
            "device": str(device),
            "precision": args.precision,
            "model": args.model,
            "modality": args.modality,
            "sahi_tiles": args.sahi_tiles,
            "wall_seconds": round(wall_seconds, 4),
            "ms_per_image": round(ms_per_image, 2),
            "peak_memory_bytes": peak_mem,
        }
        if tracker is not None:
            tracker.log({
                "inference/images": len(rows),
                "inference/total_detections": total_detections,
                "inference/detections_per_image": summary["detections_per_image"],
                "inference/wall_seconds": wall_seconds,
                "inference/ms_per_image": ms_per_image,
                "inference/peak_memory_bytes": peak_mem or 0,
            })
            tracker.update_summary({"inference": summary})
            summary["wandb_run_id"] = tracker.run_id
            summary["wandb_run_url"] = tracker.run_url
        print(json.dumps(summary))
    finally:
        if tracker is not None:
            tracker.finish()


if __name__ == "__main__":
    main()
