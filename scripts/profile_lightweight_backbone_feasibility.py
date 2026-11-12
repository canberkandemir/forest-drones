#!/usr/bin/env python3
"""Bounded FP32 MPS profiling for truncated local DINOv3 ViT-S backbones."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys

for candidate in (ROOT / "src", ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from forestpersons.dinov3_detector import (  # noqa: E402
    image_to_tensor,
    load_dinov3,
    resize_to_patch_grid,
)
from scripts.evaluate_dinov3_mvr_fcos import collect_samples  # noqa: E402
from scripts.evaluate_dinov3_mvr_tood_pilot import DEFAULT_VAL600  # noqa: E402
from scripts.profile_phase5_inference import DEFAULT_ROOT, THERMAL_BASE, synchronize  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import _records_for_role  # noqa: E402


def truncate_encoder(model: torch.nn.Module, depth: int) -> None:
    layers = model.model.layer
    if depth < 1 or depth > len(layers):
        raise ValueError(f"depth must be in [1, {len(layers)}], got {depth}")
    model.model.layer = torch.nn.ModuleList(list(layers[:depth]))
    model.config.num_hidden_layers = depth


def parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64) * 1000.0
    return {
        "count": len(values),
        "median_ms": float(np.median(array)),
        "p90_ms": float(np.percentile(array, 90)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(array.mean()),
    }


def _image(pipeline: str) -> tuple[Image.Image, dict[str, Any]]:
    if pipeline == "forest":
        sample = collect_samples(DEFAULT_ROOT, DEFAULT_VAL600)[0]
        path = sample.image_path
        metadata = {"image_id": int(sample.image_id), "path": str(path)}
        mode = "RGB"
    else:
        manifest = json.loads((THERMAL_BASE / "prepared/manifest.json").read_text())
        record = _records_for_role(manifest, "evaluation_filtered")[0]
        path = Path(record["thermal_path"])
        metadata = {"image_id": int(record["image_id"]), "path": str(path)}
        mode = "thermal_as_rgb"
    with Image.open(path) as opened:
        image = opened.convert("RGB") if mode == "RGB" else opened.convert("L").convert("RGB")
    return image, metadata


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    device = torch.device(args.device)
    # Truncate before the device transfer so peak MPS allocation does not
    # include layers that the reduced-depth model never executes or retains.
    processor, model = load_dinov3(torch.device("cpu"))
    original_depth = len(model.model.layer)
    truncate_encoder(model, args.depth)
    model.to(device).eval()
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    image, image_metadata = _image(args.pipeline)
    resized, info = resize_to_patch_grid(image, short_side=672)
    tensor = image_to_tensor(resized, processor, device)

    def forward():
        return model(pixel_values=tensor, output_hidden_states=True)

    with torch.inference_mode():
        for _ in range(args.warmup):
            outputs = forward()
            synchronize(device)
        timings = []
        memory = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            outputs = forward()
            synchronize(device)
            timings.append(time.perf_counter() - started)
            if device.type == "mps":
                memory.append(int(torch.mps.driver_allocated_memory()))

    count = info.grid_height * info.grid_width
    patches = outputs.last_hidden_state[0, -count:]
    finite = bool(torch.isfinite(outputs.last_hidden_state).all().item())
    result = {
        "pipeline": args.pipeline,
        "device": str(device),
        "dtype": str(tensor.dtype),
        "original_depth": original_depth,
        "executed_depth": args.depth,
        "parameters": parameter_count(model),
        "parameter_bytes_fp32": parameter_count(model) * 4,
        "input": {
            **image_metadata,
            "original_size": list(image.size),
            "resized_size": [info.resized_width, info.resized_height],
            "patch_grid": [info.grid_height, info.grid_width],
        },
        "output": {
            "last_hidden_state_shape": list(outputs.last_hidden_state.shape),
            "patch_feature_shape": list(patches.shape),
            "hidden_state_count": len(outputs.hidden_states or ()),
            "finite": finite,
        },
        "backbone_latency": _summary(timings),
        "peak_mps_driver_bytes": max(memory) if memory else None,
        "full_mvr_checkpoint_compatible_without_retraining": args.depth == original_depth,
        "notes": (
            "Depth 12 is the current backbone. Shallower outputs preserve the 384-channel "
            "stride-16 grid but not the trained four-level 3/6/9/12 Full-MVR semantics."
        ),
    }
    if not finite:
        raise FloatingPointError("non-finite backbone output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=("forest", "thermal"), required=True)
    parser.add_argument("--depth", type=int, choices=(3, 6, 9, 12), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    payload = run(parse_args())
    print(json.dumps(payload, indent=2))
