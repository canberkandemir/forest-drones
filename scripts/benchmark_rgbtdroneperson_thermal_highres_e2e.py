#!/usr/bin/env python3
"""Measure uncached end-to-end thermal CNN+MVR inference on calibration images."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3MVRFCOSHead,
    decode_fcos_predictions,
    image_to_tensor,
    load_dinov3,
    resize_to_patch_grid,
)
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import _records_for_role  # noqa: E402


DEFAULT_PREPARED = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/prepared"
)
DEFAULT_CHECKPOINT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_highres_stride8_validation_seed20261105/training/cnn_mvr/head.pt"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_highres_stride8_validation_seed20261105/e2e_latency.json"
)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": float(np.percentile(values, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    records = _records_for_role(manifest, "calibration")[: args.warmup + args.images]
    processor, backbone = load_dinov3(device)
    mvr_payload = torch.load(manifest["mvr_checkpoint"], map_location="cpu", weights_only=False)
    full = DINOv3MVRFCOSHead(); full.load_state_dict(mvr_payload["model_state"], strict=True)
    readout = full.readout.to(device).eval()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    stages = {name: [] for name in ("preprocess", "dinov3", "full_mvr", "detail_cnn", "fusion_fcos", "decode_nms", "total")}
    with torch.inference_mode():
        for index, record in enumerate(records):
            total_start = time.perf_counter()
            start = time.perf_counter()
            with Image.open(record["thermal_path"]) as opened:
                image = opened.convert("L").convert("RGB")
            resized, info = resize_to_patch_grid(image, short_side=672)
            tensor = image_to_tensor(resized, processor, device)
            _sync(device); preprocess = time.perf_counter() - start

            start = time.perf_counter()
            outputs = backbone(pixel_values=tensor, output_hidden_states=True)
            count = info.grid_height * info.grid_width
            layers = []
            for layer in (3, 6, 9):
                patches = outputs.hidden_states[layer][0, -count:].reshape(info.grid_height, info.grid_width, -1)
                layers.append(F.normalize(patches.float(), dim=-1))
            final = outputs.last_hidden_state[0, -count:].reshape(info.grid_height, info.grid_width, -1)
            layers.append(F.normalize(final.float(), dim=-1))
            layer_tensor = torch.stack(layers)
            _sync(device); dinov3 = time.perf_counter() - start

            start = time.perf_counter(); context = readout(layer_tensor); _sync(device)
            full_mvr = time.perf_counter() - start
            start = time.perf_counter(); detail = model.detail(tensor); _sync(device)
            detail_time = time.perf_counter() - start
            start = time.perf_counter()
            projected = model.context_projection(context.permute(2, 0, 1).unsqueeze(0))
            projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
            fused = model.fusion(torch.cat((detail, projected), dim=1))
            head_outputs = model.fcos(fused.squeeze(0).permute(1, 2, 0))
            _sync(device); fusion_fcos = time.perf_counter() - start
            start = time.perf_counter()
            decode_fcos_predictions(*head_outputs, info, 0.001, 0.5, 300, stride=8)
            _sync(device); decode = time.perf_counter() - start
            total = time.perf_counter() - total_start
            if index >= args.warmup:
                for name, value in (
                    ("preprocess", preprocess), ("dinov3", dinov3),
                    ("full_mvr", full_mvr), ("detail_cnn", detail_time),
                    ("fusion_fcos", fusion_fcos), ("decode_nms", decode), ("total", total),
                ):
                    stages[name].append(value)
    result = {
        "device": str(device), "measured_images": args.images, "warmup_images": args.warmup,
        "source": "train-derived calibration images; no feature cache",
        "checkpoint": str(args.checkpoint.resolve()),
        "stages": {name: _summary(values) for name, values in stages.items()},
        "throughput_images_per_second": 1.0 / statistics.mean(stages["total"]),
        "mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
