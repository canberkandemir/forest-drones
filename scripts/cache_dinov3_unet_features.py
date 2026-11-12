#!/usr/bin/env python3
"""Cache blocks 3/6/9 plus canonical block 12 in one frozen DINOv3 pass."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from forestpersons.dinov3_detector import (
    cache_path_for_file,
    choose_device,
    extract_mvr_and_final_patch_features,
    load_dinov3,
)
from forestpersons.forestpersons_ir import thermal_to_rgb


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def save_uncompressed_cache(
    path: Path,
    features: torch.Tensor,
    info: object,
    layer_indices: tuple[int, ...] | None = None,
) -> None:
    """Write loader-compatible FP16 NPZ without ineffective compression."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "features": features.detach().cpu().numpy().astype(np.float16),
        "original_width": info.original_width,
        "original_height": info.original_height,
        "resized_width": info.resized_width,
        "resized_height": info.resized_height,
        "scale": info.scale,
        "grid_width": info.grid_width,
        "grid_height": info.grid_height,
        "patch_size": 16,
    }
    if layer_indices is not None:
        payload["layer_indices"] = np.asarray(layer_indices, dtype=np.int16)
    np.savez(path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path, required=True)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--thermal-grayscale", action="store_true",
        help="Use the locked ForestPersonsIR L-to-RGB preprocessing",
    )
    args = parser.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        items = items[: args.limit]
    device = choose_device(args.device)
    processor, backbone = load_dinov3(device)
    args.final_cache_root.mkdir(parents=True, exist_ok=True)
    args.mvr_cache_root.mkdir(parents=True, exist_ok=True)
    extracted = skipped = 0
    elapsed = 0.0
    for index, item in enumerate(items, start=1):
        final_path = cache_path_for_file(args.final_cache_root, item["file_name"])
        mvr_path = cache_path_for_file(args.mvr_cache_root, item["file_name"])
        if final_path.is_file() and mvr_path.is_file():
            skipped += 1
            continue
        image_path = args.image_root / item["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as opened:
            image = thermal_to_rgb(opened) if args.thermal_grayscale else opened.convert("RGB")
        started = time.perf_counter()
        intermediate, final, info = extract_mvr_and_final_patch_features(
            image,
            processor,
            backbone,
            device,
            short_side=args.short_side,
            layer_indices=(3, 6, 9),
        )
        synchronize(device)
        save_uncompressed_cache(final_path, final, info)
        save_uncompressed_cache(mvr_path, intermediate, info, (3, 6, 9))
        elapsed += time.perf_counter() - started
        extracted += 1
        if extracted <= 5 or index % 50 == 0:
            print(f"{index:04d}/{len(items)} cached {item['file_name']}", flush=True)
    summary = {
        "manifest": str(args.manifest.resolve()),
        "image_root": str(args.image_root.resolve()),
        "final_cache_root": str(args.final_cache_root.resolve()),
        "mvr_cache_root": str(args.mvr_cache_root.resolve()),
        "layers": [3, 6, 9, 12],
        "short_side": args.short_side,
        "device": str(device),
        "thermal_grayscale": args.thermal_grayscale,
        "images": len(items),
        "extracted": extracted,
        "skipped": skipped,
        "seconds_new_extractions": elapsed,
        "seconds_per_new_extraction": elapsed / extracted if extracted else 0.0,
    }
    summary_path = args.mvr_cache_root / "cache_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
