#!/usr/bin/env python3
"""MR-18 Stage 18A: AOS Optical/Geometric Image-Formation Sensitivity Analysis.

Evaluates 4 source-locked thermal detectors (Thermal Frozen Full-MVR, Thermal LoRA
Full-MVR, Thermal YOLO11s, and DinoUNetInspired thermal pseudo-mask with Phase 16C.7
post-processing + controlled min_area diagnostic) on already-local Zenodo 6382373
SARAOS_thermal/AOS TRAIN and VALID integral images ONLY (TEST scenes strictly untouched).

Zero downloads, zero retraining, zero target threshold tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
    evaluate_pycocotools,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import load_dino_unet_inspired, mask_probabilities_to_detections
from forestpersons.segmentation.proposals import _components, aggregate_component_confidence
from forestpersons.thermal_preprocessing import preprocess_thermal


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SPLITS: tuple[str, ...] = ("TRAIN", "VALID")

FILENAME_PATTERN = re.compile(
    r"^(?P<site>[A-Za-z0-9]+)"
    r"_rot(?P<rot>\d{3})"
    r"_fpH(?P<fph>-?\d+\.\d+)"
    r"_rx(?P<rx>-?\d+\.\d+)"
    r"_ry(?P<ry>-?\d+\.\d+)"
    r"(?P<ahe>_conAHE)?\.png$"
)

# Verified against Schedl, Kurmi & Bimber (2020) arXiv:2009.08835v1 & Zenodo 6382373 README_v2.md
METADATA_UNITS_AND_CONVENTIONS = {
    "source_documentation": [
        "Zenodo 6382373 README_v2.md (doi:10.5281/zenodo.6382373)",
        "Schedl, Kurmi & Bimber (2020), Nature Machine Intelligence / arXiv:2009.08835v1",
    ],
    "fpH": "Focal-plane altitude offset in meters (±0.25 m) around the scene optimal ground focal plane (0.00 m).",
    "rx": "Focal-plane X-axis tilt in degrees (±2.0 deg) about the virtual camera horizontal axis.",
    "ry": "Focal-plane Y-axis tilt in degrees (±2.0 deg) about the virtual camera vertical axis.",
    "rot": "Virtual camera up-vector rotation in degrees (0..359 deg) about the 512x512 image center (000 = canonical).",
    "conAHE": "Boolean Adaptive Histogram Equalization contrast adjustment applied to single-precision integral images.",
    "labels": "Re-projected axis-aligned 2D YOLO bounding boxes derived from original 3D polygonal person contours in the 512x512 virtual frame.",
    "scientific_scope_note": (
        "Filename-based analysis evaluates detector sensitivity across pre-rendered official integral augmentations. "
        "It is NOT raw-image light-field reconstruction or closed-loop optical optimization."
    ),
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "thermal_frozen_full_mvr": {
        "checkpoint_id": "thermal_frozen_full_mvr_train1000",
        "expected_sha256": "62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt",
        "source_threshold": 0.61,
        "preprocessing": "identity_rgb_replicate_short672",
    },
    "thermal_lora_full_mvr": {
        "checkpoint_id": "thermal_lora_full_mvr_train3000",
        "expected_sha256": "1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt",
        "source_threshold": 0.58,
        "preprocessing": "identity_rgb_replicate_short672",
    },
    "thermal_yolo11s": {
        "checkpoint_id": "thermal_yolo11s_train1000",
        "expected_sha256": "92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245",
        "relative_output_path": "forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt",
        "source_threshold": 0.02,
        "preprocessing": "ultralytics_imgsz640_rgb",
    },
    "dino_unet_pseudo_mask_p16c7": {
        "checkpoint_id": "thermal_dino_unet_pseudo_mask",
        "expected_sha256": "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161",
        "relative_output_path": "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "source_threshold": 0.99,
        "mask_threshold": 0.30,
        "min_area": 64,
        "score_aggregation": "p90",
        "preprocessing": "grayscale_bilinear_256x320_rgb3ch_fp32",
    },
}

DINO_UNET_MIN_AREA_ABLATION: tuple[int, ...] = (8, 16, 24, 32, 48, 64)
FROC_FP_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.425, 0.50, 0.75, 1.0, 1.5, 2.0)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(path: Path, expected_sha256: str, name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {name} ({path}): expected {expected_sha256}, got {actual}")
    return actual


def process_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_val = usage if sys.platform == "darwin" else usage * 1024
    return float(bytes_val / (1024.0 * 1024.0))


def parse_aos_filename(filename: str) -> dict[str, Any]:
    """Parse and validate AOS Zenodo 6382373 integral-image filename metadata."""
    m = FILENAME_PATTERN.match(filename)
    if not m:
        raise ValueError(f"AOS filename does not match official convention: {filename!r}")
    rot = int(m.group("rot"))
    fph = float(m.group("fph"))
    rx = float(m.group("rx"))
    ry = float(m.group("ry"))
    ahe = bool(m.group("ahe"))
    if not (0 <= rot < 360):
        raise ValueError(f"Rotation out of [0, 359]: {rot} in {filename}")
    tilt_axes = int(rx != 0.0) + int(ry != 0.0)
    defocus_axes = int(fph != 0.0) + tilt_axes
    tilt_group = (
        "0_untilt" if tilt_axes == 0 else ("1_single_axis_2deg" if tilt_axes == 1 else "2_dual_axis_4deg")
    )
    defocus_group = {
        0: "0_optimal_fpH0_rx0_ry0",
        1: "1_mild_1param",
        2: "2_moderate_2params",
        3: "3_extreme_3params",
    }[defocus_axes]
    if rot == 0:
        rot_quadrant = "Q0_canonical_000"
    elif rot <= 90:
        rot_quadrant = "Q1_001_090"
    elif rot <= 180:
        rot_quadrant = "Q2_091_180"
    elif rot <= 270:
        rot_quadrant = "Q3_181_270"
    else:
        rot_quadrant = "Q4_271_359"

    return {
        "site_code": str(m.group("site")),
        "rot_deg": rot,
        "fpH_m": fph,
        "rx_deg": rx,
        "ry_deg": ry,
        "conAHE": ahe,
        "tilt_axes": tilt_axes,
        "tilt_group": tilt_group,
        "defocus_axes": defocus_axes,
        "defocus_group": defocus_group,
        "rot_quadrant": rot_quadrant,
        "is_rot000": rot == 0,
        "is_canonical_optics": (fph == 0.0 and rx == 0.0 and ry == 0.0),
    }


def decode_yolo_labels(
    label_path: Path,
    image_id: str,
    width: int = 512,
    height: int = 512,
) -> list[EvaluationGroundTruth]:
    gts: list[EvaluationGroundTruth] = []
    text = label_path.read_text(encoding="utf-8")
    for idx, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5 or int(fields[0]) != 0:
            raise ValueError(f"Invalid AOS YOLO label at {label_path}:{idx}: {line!r}")
        xc, yc, bw, bh = map(float, fields[1:])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate AOS box at {label_path}:{idx}")
        gts.append(
            EvaluationGroundTruth(
                image_id=image_id,
                annotation_id=f"{image_id}:{idx}",
                box=[x1, y1, x2, y2],
                visibility_level=None,
                pose="AOS_integral",
            )
        )
    return gts


def build_train_valid_manifest(
    aos_thermal_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[EvaluationGroundTruth]], dict[str, Any]]:
    """Discover TRAIN & VALID thermal integral images ONLY and construct orthogonal Slices A & B.

    Strictly forbids accessing TEST scenes.
    """
    records: list[dict[str, Any]] = []
    gt_by_image: dict[str, list[EvaluationGroundTruth]] = {}
    inventory_summary: dict[str, Any] = {
        "allowed_splits": list(ALLOWED_SPLITS),
        "test_split_accessed": False,
        "total_train_valid_files_verified_regex": 0,
        "scenes": {},
    }

    for split in ALLOWED_SPLITS:
        if split == "TEST":  # pragma: no cover - defensive guard
            raise RuntimeError("Refusing to access protected TEST split in MR-18 Stage 18A")
        split_dir = aos_thermal_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing AOS split directory: {split_dir}")
        for scene_dir in sorted(split_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene = scene_dir.name
            pngs = sorted(scene_dir.glob("*.png"))
            scene_rots: set[int] = set()
            scene_sites: set[str] = set()
            n_slice_a = 0
            n_slice_b = 0
            for png_path in pngs:
                meta = parse_aos_filename(png_path.name)
                inventory_summary["total_train_valid_files_verified_regex"] += 1
                scene_rots.add(meta["rot_deg"])
                scene_sites.add(meta["site_code"])

                in_slice_a = bool(meta["is_rot000"])
                in_slice_b = bool(meta["is_canonical_optics"])
                if not (in_slice_a or in_slice_b):
                    continue

                if in_slice_a:
                    n_slice_a += 1
                if in_slice_b:
                    n_slice_b += 1

                label_path = png_path.with_suffix(".txt")
                if not label_path.is_file():
                    raise FileNotFoundError(f"Missing YOLO label for {png_path}")
                image_id = f"{split}:{scene}:{png_path.stem}"
                gts = decode_yolo_labels(label_path, image_id, 512, 512)
                gt_by_image[image_id] = gts
                records.append(
                    {
                        "image_id": image_id,
                        "split": split,
                        "scene": scene,
                        "is_empty_scene": len(gts) == 0,
                        "gt_count": len(gts),
                        "image_path": str(png_path),
                        "label_path": str(label_path),
                        "filename": png_path.name,
                        "width": 512,
                        "height": 512,
                        "in_slice_a": in_slice_a,
                        "in_slice_b": in_slice_b,
                        **meta,
                    }
                )
            inventory_summary["scenes"][f"{split}/{scene}"] = {
                "total_pngs": len(pngs),
                "sites": sorted(scene_sites),
                "unique_rotations": sorted(scene_rots),
                "slice_a_images": n_slice_a,
                "slice_b_images": n_slice_b,
            }

    # Verify strict no-TEST invariant
    assert all(r["split"] in ALLOWED_SPLITS for r in records)
    inventory_summary["selected_unique_images"] = len(records)
    inventory_summary["slice_a_images"] = sum(1 for r in records if r["in_slice_a"])
    inventory_summary["slice_b_images"] = sum(1 for r in records if r["in_slice_b"])
    return records, gt_by_image, inventory_summary


class AOSDinoUNetDataset(Dataset[dict[str, Any]]):
    """Exact Phase 16C.6/16C.7 DinoUNetInspired preprocessing (grayscale bilinear 256x320 -> 3ch FP32)."""

    def __init__(self, records: list[dict[str, Any]], image_size: tuple[int, int] = (256, 320)) -> None:
        self.records = records
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        with Image.open(rec["image_path"]) as img:
            gray = img.convert("L")
            source_size = gray.size
            resized = gray.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
        gray_np = np.asarray(resized, dtype=np.float32) / 255.0
        rgb_np = np.stack([gray_np, gray_np, gray_np], axis=0)
        return {
            "image": torch.from_numpy(rgb_np),
            "image_id": rec["image_id"],
            "source_width": int(source_size[0]),
            "source_height": int(source_size[1]),
        }


def run_dinov3_mvr_inference(
    model_name: str,
    checkpoint_path: Path,
    records: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    from scripts.evaluate_phase15_pop import load_model

    _, infer = load_model(checkpoint_path, device)
    preds: dict[str, list[EvaluationPrediction]] = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    peak_bytes = 0
    t_start = time.perf_counter()
    with torch.inference_mode():
        for idx, rec in enumerate(records, start=1):
            with Image.open(rec["image_path"]) as im:
                proc = preprocess_thermal(im)
                decoded = infer(proc)
            preds[rec["image_id"]] = [
                EvaluationPrediction(rec["image_id"], list(d["box"]), float(d["confidence"]))
                for d in decoded
            ]
            if device.type == "mps":
                peak_bytes = max(peak_bytes, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                peak_bytes = max(peak_bytes, int(torch.cuda.max_memory_allocated(device)))
            if idx % 100 == 0 or idx == len(records):
                print(f"  [{model_name}] {idx}/{len(records)} images ({time.perf_counter()-t_start:.1f}s)", flush=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start
    return preds, {
        "model": model_name,
        "device": str(device),
        "num_images": len(records),
        "total_seconds": elapsed,
        "ms_per_image": (elapsed / max(1, len(records))) * 1000.0,
        "peak_device_memory_mib": peak_bytes / (1024.0 * 1024.0),
        "process_max_rss_mib": process_rss_mib(),
    }


def run_yolo_subprocess_inference(
    yolo_python: Path,
    checkpoint_path: Path,
    records: list[dict[str, Any]],
    device: str,
    work_dir: Path,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    """Run Ultralytics Thermal YOLO11s inside its isolated .venv-yolo environment."""
    manifest_in = work_dir / "yolo_input_manifest.json"
    out_json = work_dir / "yolo_raw_output.json"
    manifest_in.write_text(
        json.dumps([{"image_id": r["image_id"], "image_path": r["image_path"]} for r in records]),
        encoding="utf-8",
    )
    helper = """
import json, resource, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

ckpt, in_path, out_path, device = sys.argv[1:5]
rows = json.loads(Path(in_path).read_text(encoding="utf-8"))
model = YOLO(ckpt)
preds = {}
peak = 0
t0 = time.perf_counter()
for i, row in enumerate(rows, 1):
    with Image.open(row["image_path"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    res = model.predict(rgb, device=device, imgsz=640, conf=0.001, iou=0.50, max_det=300, verbose=False, save=False)[0].boxes
    preds[row["image_id"]] = [
        {"box": [float(v) for v in x[:4]], "confidence": float(x[4])}
        for x in res.data.cpu().tolist() if int(x[5]) == 0
    ]
    if device == "mps":
        peak = max(peak, int(torch.mps.driver_allocated_memory()))
    elif device.startswith("cuda"):
        peak = max(peak, int(torch.cuda.max_memory_allocated()))
if device == "mps":
    torch.mps.synchronize()
elif device.startswith("cuda"):
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mib = (rss if sys.platform == "darwin" else rss * 1024) / (1024.0 * 1024.0)
Path(out_path).write_text(json.dumps({
    "predictions": preds,
    "runtime": {
        "model": "thermal_yolo11s",
        "device": device,
        "num_images": len(rows),
        "total_seconds": elapsed,
        "ms_per_image": (elapsed / max(1, len(rows))) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": rss_mib,
    },
}), encoding="utf-8")
"""
    subprocess.run(
        [str(yolo_python), "-c", helper, str(checkpoint_path), str(manifest_in), str(out_json), str(device)],
        check=True,
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    preds = {
        iid: [EvaluationPrediction(iid, d["box"], float(d["confidence"])) for d in dets]
        for iid, dets in payload["predictions"].items()
    }
    return preds, payload["runtime"]


def run_dino_unet_cached_inference(
    checkpoint_path: Path,
    records: list[dict[str, Any]],
    device: torch.device,
    cache_path: Path,
    *,
    local_files_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = load_dino_unet_inspired(local_files_only=local_files_only)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    trainable = payload["trainable_state"] if "trainable_state" in payload else payload
    model.load_trainable_state_dict(trainable)
    model.to(device)
    model.eval()

    ds = AOSDinoUNetDataset(records)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    probs_list: list[np.ndarray] = []
    image_ids: list[str] = []
    source_sizes: list[tuple[int, int]] = []
    peak = 0
    elapsed = 0.0
    with torch.inference_mode():
        for batch in loader:
            imgs = batch["image"].to(device=device, dtype=torch.float32)
            t0 = time.perf_counter()
            probs = torch.sigmoid(model(imgs)).squeeze(1).cpu().numpy().astype(np.float32, copy=False)
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            elapsed += time.perf_counter() - t0
            for i in range(probs.shape[0]):
                probs_list.append(probs[i])
                image_ids.append(str(batch["image_id"][i]))
                source_sizes.append((int(batch["source_width"][i]), int(batch["source_height"][i])))

    prob_stack = np.stack(probs_list, axis=0).astype(np.float32, copy=False)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        probs=prob_stack,
        image_ids=np.asarray(image_ids),
    )
    items = [
        {"image_id": image_ids[i], "source_size": source_sizes[i], "prob": prob_stack[i]}
        for i in range(len(image_ids))
    ]
    return items, {
        "model": "dino_unet_pseudo_mask_p16c7",
        "device": str(device),
        "num_images": len(items),
        "forward_total_seconds": elapsed,
        "forward_ms_per_image": (elapsed / max(1, len(items))) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": process_rss_mib(),
        "cache_size_mib": cache_path.stat().st_size / (1024.0 * 1024.0),
    }


def dino_unet_probs_to_preds(
    prob_items: list[dict[str, Any]],
    *,
    mask_threshold: float,
    min_area: int,
    score_aggregation: str,
) -> tuple[dict[str, list[EvaluationPrediction]], float]:
    t0 = time.perf_counter()
    preds: dict[str, list[EvaluationPrediction]] = {}
    for item in prob_items:
        iid = item["image_id"]
        dets = mask_probabilities_to_detections(
            item["prob"],
            source_size=item["source_size"],
            mask_threshold=mask_threshold,
            minimum_area=min_area,
            score_aggregation=score_aggregation,
        )
        preds[iid] = [EvaluationPrediction(iid, list(d["box"]), float(d["confidence"])) for d in dets]
    post_ms = ((time.perf_counter() - t0) / max(1, len(prob_items))) * 1000.0
    return preds, post_ms


def analyze_dino_unet_component_areas(
    prob_items: list[dict[str, Any]],
    gt_by_image: dict[str, list[EvaluationGroundTruth]],
    slice_a_ids: set[str],
    *,
    mask_threshold: float = 0.30,
    score_aggregation: str = "p90",
    score_threshold: float = 0.99,
) -> dict[str, Any]:
    """Directly measure 256x320 connected-component pixel areas of TP vs FP candidates on AOS Slice A."""
    tp_areas_all: list[int] = []
    tp_areas_above_score: list[int] = []
    fp_areas_above_score: list[int] = []
    suppressed_tp_at_64 = 0
    suppressed_tp_details: list[dict[str, Any]] = []

    for item in prob_items:
        iid = item["image_id"]
        if iid not in slice_a_ids:
            continue
        prob = item["prob"]
        sw, sh = item["source_size"]
        h, w = prob.shape
        sx, sy = sw / w, sh / h
        gts = gt_by_image.get(iid, [])
        comps = []
        for c in _components(prob >= mask_threshold):
            area = int(len(c))
            if area < 4:
                continue
            rows, cols = c[:, 0], c[:, 1]
            box = [
                max(0.0, int(cols.min()) * sx),
                max(0.0, int(rows.min()) * sy),
                min(float(sw), (int(cols.max()) + 1) * sx),
                min(float(sh), (int(rows.max()) + 1) * sy),
            ]
            conf = aggregate_component_confidence(prob[rows, cols], score_aggregation)
            comps.append({"box": box, "area": area, "conf": conf})
        comps.sort(key=lambda x: x["conf"], reverse=True)

        # Match all components >= 4 px greedily to GT at IoU >= 0.50
        matched_gt: set[int] = set()
        for comp in comps:
            best_iou, best_gi = 0.0, -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = box_iou(gt.box, comp["box"])
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_gi >= 0 and best_iou >= 0.50:
                matched_gt.add(best_gi)
                tp_areas_all.append(comp["area"])
                if comp["conf"] >= score_threshold:
                    tp_areas_above_score.append(comp["area"])
                    if comp["area"] < 64:
                        suppressed_tp_at_64 += 1
                        gt_box = gts[best_gi].box
                        gt_area512 = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
                        suppressed_tp_details.append(
                            {"image_id": iid, "comp_area_256x320": comp["area"], "gt_area_512": gt_area512, "conf": comp["conf"]}
                        )
            else:
                if comp["conf"] >= score_threshold:
                    fp_areas_above_score.append(comp["area"])

    def _stats(vals: list[int]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "lt_64_count": 0, "lt_64_pct": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        lt64 = int((arr < 64).sum())
        return {
            "count": int(len(arr)),
            "min": float(arr.min()),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "max": float(arr.max()),
            "lt_64_count": lt64,
            "lt_64_pct": float(lt64 / len(arr) * 100.0),
        }

    return {
        "slice": "Slice_A_432_rot000",
        "mask_threshold": mask_threshold,
        "score_aggregation": score_aggregation,
        "score_threshold": score_threshold,
        "tp_component_area_all_scores": _stats(tp_areas_all),
        "tp_component_area_above_locked_score": _stats(tp_areas_above_score),
        "fp_component_area_above_locked_score": _stats(fp_areas_above_score),
        "suppressed_tp_count_at_min_area_64": suppressed_tp_at_64,
        "suppressed_tp_gt_median_area_512": (
            float(np.median([x["gt_area_512"] for x in suppressed_tp_details])) if suppressed_tp_details else None
        ),
    }


def compute_exact_froc(
    gt_map: dict[str, list[EvaluationGroundTruth]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    image_ids: list[str],
    iou_threshold: float,
    fp_targets: tuple[float, ...] = FROC_FP_GRID,
) -> dict[str, Any]:
    total_gt = sum(len(gt_map.get(iid, [])) for iid in image_ids)
    num_images = max(1, len(image_ids))
    events: list[tuple[float, int]] = []
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = sorted(preds_by_img.get(iid, []), key=lambda p: p.confidence, reverse=True)
        matched: set[int] = set()
        for pred in preds:
            best_iou, best_gi = 0.0, -1
            for gi, gt in enumerate(gts):
                if gi in matched:
                    continue
                iou = box_iou(gt.box, pred.box)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_gi >= 0 and best_iou >= iou_threshold:
                matched.add(best_gi)
                events.append((float(pred.confidence), 1))
            else:
                events.append((float(pred.confidence), 0))
    events.sort(key=lambda x: x[0], reverse=True)
    tp = fp = 0
    pts: list[tuple[float, float, float]] = []
    i, n = 0, len(events)
    while i < n:
        sc = events[i][0]
        while i < n and events[i][0] == sc:
            if events[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / num_images, tp / max(1, total_gt), sc))
    at_budgets: dict[str, dict[str, float | None]] = {}
    for target in fp_targets:
        elig = [pt for pt in pts if pt[0] <= target + 1e-12]
        if elig:
            best = max(elig, key=lambda pt: (pt[1], -pt[0]))
            at_budgets[str(target)] = {"recall": float(best[1]), "achieved_fp": float(best[0]), "score_thr": float(best[2])}
        else:
            at_budgets[str(target)] = {"recall": 0.0, "achieved_fp": 0.0, "score_thr": None}
    return {"iou_threshold": iou_threshold, "total_gt": total_gt, "at_fp_budgets": at_budgets}


def evaluate_size_bucket_recall(
    gt_map: dict[str, list[EvaluationGroundTruth]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    image_ids: list[str],
    threshold: float,
    median_area_512: float,
) -> dict[str, dict[str, Any]]:
    """Compute locked IoU50 and IoU75 recall across COCO area buckets and AOS median-area split."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "tp50": 0, "tp75": 0})
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = [
            p for p in sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
            if p.confidence >= threshold
        ]
        for iou_thr, key in ((0.50, "tp50"), (0.75, "tp75")):
            matched: set[int] = set()
            for pred in preds:
                best_iou, best_gi = 0.0, -1
                for gi, gt in enumerate(gts):
                    if gi in matched:
                        continue
                    iou = box_iou(gt.box, pred.box)
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_gi >= 0 and best_iou >= iou_thr:
                    matched.add(best_gi)
            for gi, gt in enumerate(gts):
                area = max(0.0, gt.box[2] - gt.box[0]) * max(0.0, gt.box[3] - gt.box[1])
                coco_b = "coco_small_lt1024" if area < 1024.0 else ("coco_medium_1024_9216" if area < 9216.0 else "coco_large_ge9216")
                med_b = "aos_smaller_half" if area <= median_area_512 else "aos_larger_half"
                for b in (coco_b, med_b):
                    if iou_thr == 0.50:
                        counts[b]["gt"] += 1
                    if gi in matched:
                        counts[b][key] += 1
    out: dict[str, dict[str, Any]] = {}
    for b, st in sorted(counts.items()):
        out[b] = {
            "gt": st["gt"],
            "tp50": st["tp50"],
            "recall_iou50": (st["tp50"] / st["gt"]) if st["gt"] > 0 else None,
            "tp75": st["tp75"],
            "recall_iou75": (st["tp75"] / st["gt"]) if st["gt"] > 0 else None,
        }
    return out


def evaluate_subset(
    image_ids: list[str],
    gt_by_image: dict[str, list[EvaluationGroundTruth]],
    preds_by_image: dict[str, list[EvaluationPrediction]],
    threshold: float,
    *,
    median_area_512: float,
    include_pycoco: bool = True,
) -> dict[str, Any]:
    """Compute ranked COCO AP (unthresholded), locked operating metrics, FROC, and size recall."""
    gt_flat = [g for iid in image_ids for g in gt_by_image.get(iid, [])]
    preds_flat = [p for iid in image_ids for p in preds_by_image.get(iid, [])]
    op50 = evaluate_custom_metrics(gt_by_image, preds_by_image, image_ids, threshold, 0.50)
    op75 = evaluate_custom_metrics(gt_by_image, preds_by_image, image_ids, threshold, 0.75)

    p = float(op50["overall"]["precision"])
    r = float(op50["overall"]["recall"])
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    if gt_flat:
        coco_local = evaluate_coco_style(gt_flat, preds_flat, image_ids)
        pycoco = evaluate_pycocotools(gt_flat, preds_flat, image_ids) if include_pycoco else {"available": False}
        ap = float(pycoco["AP"]) if pycoco.get("available") else float(coco_local["AP"])
        ap50 = float(pycoco["AP50"]) if pycoco.get("available") else float(coco_local["AP50"])
        ap75 = float(pycoco["AP75"]) if pycoco.get("available") else float(coco_local["AP75"])
        ar100 = float(pycoco["AR@100"]) if pycoco.get("available") else float(coco_local["AR_by_max_dets"]["100"])
        ap_small = float(pycoco["AP_small"]) if pycoco.get("available") else None
        ap_medium = float(pycoco["AP_medium"]) if pycoco.get("available") else None
        ap_large = float(pycoco["AP_large"]) if pycoco.get("available") else None
        froc50 = compute_exact_froc(gt_by_image, preds_by_image, image_ids, 0.50)
        froc75 = compute_exact_froc(gt_by_image, preds_by_image, image_ids, 0.75)
        froc50_0425 = float(froc50["at_fp_budgets"]["0.425"]["recall"])
        froc75_0425 = float(froc75["at_fp_budgets"]["0.425"]["recall"])
        froc50_030 = float(froc50["at_fp_budgets"]["0.3"]["recall"])
        froc75_030 = float(froc75["at_fp_budgets"]["0.3"]["recall"])
        size_rec = evaluate_size_bucket_recall(gt_by_image, preds_by_image, image_ids, threshold, median_area_512)
    else:
        ap = ap50 = ap75 = ar100 = None
        ap_small = ap_medium = ap_large = None
        froc50 = froc75 = None
        froc50_0425 = froc75_0425 = froc50_030 = froc75_030 = None
        size_rec = {}

    return {
        "num_images": len(image_ids),
        "gt_count": len(gt_flat),
        "unthresholded_predictions": len(preds_flat),
        "locked_predictions": int(op50["predictions"]),
        "AP": ap,
        "AP50": ap50,
        "AP75": ap75,
        "AR100": ar100,
        "AP_small": ap_small,
        "AP_medium": ap_medium,
        "AP_large": ap_large,
        "recall": r if gt_flat else None,
        "locked_iou75_recall": float(op75["overall"]["recall"]) if gt_flat else None,
        "precision": p if gt_flat else None,
        "F1": f1 if gt_flat else None,
        "fp_per_image": float(op50["false_positives_per_image"]),
        "true_positives": int(op50["overall"]["true_positives"]),
        "false_positives": int(op50["overall"]["false_positives"]),
        "false_negatives": int(op50["overall"]["false_negatives"]),
        "froc_iou50_at_0425": froc50_0425,
        "froc_iou75_at_0425": froc75_0425,
        "froc_iou50_at_030": froc50_030,
        "froc_iou75_at_030": froc75_030,
        "froc50_curve": froc50,
        "froc75_curve": froc75,
        "size_recall": size_rec,
    }


def make_charts(
    param_rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    min_area_rows: list[dict[str, Any]],
    slice_a_overall: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    models = list(MODEL_SPECS.keys())
    colors = {
        "thermal_frozen_full_mvr": "#0F766E",
        "thermal_lora_full_mvr": "#2563EB",
        "thermal_yolo11s": "#D97706",
        "dino_unet_pseudo_mask_p16c7": "#7C3AED",
    }
    short_labels = {
        "thermal_frozen_full_mvr": "Frozen MVR",
        "thermal_lora_full_mvr": "LoRA MVR",
        "thermal_yolo11s": "YOLO11s",
        "dino_unet_pseudo_mask_p16c7": "DinoUNet (16C.7)",
    }

    # 1. Parameter Sensitivity Plots (fpH, AHE, Tilt, Defocus, Rotation)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    panels = [
        (axes[0, 0], "fpH_m", ["-0.25", "0.0", "0.25"], "Focal-Plane Height fpH (m) — AP"),
        (axes[0, 1], "conAHE", ["False", "True"], "AHE Contrast Adjustment — AP"),
        (axes[0, 2], "tilt_group", ["0_untilt", "1_single_axis_2deg", "2_dual_axis_4deg"], "Focal-Plane Tilt Magnitude — AP"),
        (axes[1, 0], "defocus_group", ["0_optimal_fpH0_rx0_ry0", "1_mild_1param", "2_moderate_2params", "3_extreme_3params"], "Composite Defocus Level — AP"),
        (axes[1, 1], "rot_group", ["rot_000_canonical", "rot_nonzero"], "Rotation (Slice B, fpH=rx=ry=0) — AP"),
        (axes[1, 2], "conAHE", ["False", "True"], "AHE Contrast — Locked FP/image"),
    ]
    for ax, group_name, order, title in panels:
        metric = "fp_per_image" if "FP/image" in title else "AP"
        xs = np.arange(len(order))
        for m in models:
            sub = {str(r["group_value"]): r[metric] for r in param_rows if r["model"] == m and r["parameter"] == group_name}
            ys = [sub.get(k, np.nan) for k in order]
            ax.plot(xs, ys, marker="o", lw=1.8, label=short_labels[m], color=colors[m])
        if metric == "fp_per_image":
            ax.axhline(0.425, color="#DC2626", ls="--", lw=1.0, label="0.425 budget")
        ax.set_xticks(xs, [o.replace("_", "\n") for o in order], fontsize=7.5)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    axes[1, 2].legend(fontsize=7.5)
    fig.tight_layout()
    p1 = out_dir / "mr18a_parameter_sensitivity.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Per-Scene Heatmap (AP on positive O1-O6 & FP/img on all 8 scenes)
    scenes_pos = ["O1", "O2", "O3", "O4", "O5", "O6"]
    scenes_all = ["O1", "O2", "O3", "O4", "O5", "O6", "F8", "F10"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    ap_mat = np.zeros((len(models), len(scenes_pos)))
    fp_mat = np.zeros((len(models), len(scenes_all)))
    for mi, m in enumerate(models):
        for si, sc in enumerate(scenes_pos):
            row = next(r for r in scene_rows if r["model"] == m and r["scene"] == sc)
            ap_mat[mi, si] = row["AP"] if row["AP"] is not None else 0.0
        for si, sc in enumerate(scenes_all):
            row = next(r for r in scene_rows if r["model"] == m and r["scene"] == sc)
            fp_mat[mi, si] = row["fp_per_image"]

    im0 = axes[0].imshow(ap_mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=max(0.5, float(ap_mat.max())))
    axes[0].set_xticks(np.arange(len(scenes_pos)), scenes_pos)
    axes[0].set_yticks(np.arange(len(models)), [short_labels[m] for m in models])
    axes[0].set_title("Per-Scene Ranked AP (Slice A, rot=000)")
    for i in range(len(models)):
        for j in range(len(scenes_pos)):
            axes[0].text(j, i, f"{ap_mat[i, j]:.3f}", ha="center", va="center", color="white" if ap_mat[i, j] < 0.35 else "black", fontsize=8)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(fp_mat, cmap="magma_r", aspect="auto")
    axes[1].set_xticks(np.arange(len(scenes_all)), scenes_all)
    axes[1].set_yticks(np.arange(len(models)), [short_labels[m] for m in models])
    axes[1].set_title("Per-Scene Locked FP/image (incl. Empty F8/F10)")
    for i in range(len(models)):
        for j in range(len(scenes_all)):
            axes[1].text(j, i, f"{fp_mat[i, j]:.2f}", ha="center", va="center", color="black" if fp_mat[i, j] < fp_mat.max() * 0.6 else "white", fontsize=8)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    p2 = out_dir / "mr18a_per_scene_heatmap.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # 3. DinoUNetInspired min_area ablation on AOS Slice A
    p90_rows = [r for r in min_area_rows if r["variant"].startswith("p90_099_area")]
    areas = [r["min_area"] for r in p90_rows]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].plot(areas, [r["AP"] for r in p90_rows], marker="o", label="AP", color="#0F766E")
    axes[0].plot(areas, [r["AP75"] for r in p90_rows], marker="s", label="AP75", color="#2563EB")
    axes[0].axvline(64, color="#7C3AED", ls="--", lw=1.0, label="Phase 16C.7 (64)")
    axes[0].set_title("DinoUNet AOS Slice A: AP vs min_area")
    axes[0].set_xlabel("min_area (px @ 256x320)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(areas, [r["recall"] for r in p90_rows], marker="o", label="Overall Recall", color="#7C3AED")
    axes[1].plot(areas, [r["recall_coco_small"] for r in p90_rows], marker="^", label="COCO Small (<1024 px²)", color="#DC2626")
    axes[1].plot(areas, [r["recall_coco_medium"] for r in p90_rows], marker="s", label="COCO Medium", color="#059669")
    axes[1].set_title("DinoUNet Small-Target Recall vs min_area")
    axes[1].set_xlabel("min_area (px @ 256x320)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(areas, [r["fp_per_image"] for r in p90_rows], marker="o", color="#DC2626", label="Locked FP/img")
    axes[2].axhline(0.425, color="#DC2626", ls="--", lw=1.0, label="0.425 budget")
    axes[2].set_title("DinoUNet Locked FP/image vs min_area")
    axes[2].set_xlabel("min_area (px @ 256x320)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)
    fig.tight_layout()
    p3 = out_dir / "mr18a_dino_unet_min_area_ablation.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)

    # 4. Descriptive FROC curves (Slice A)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for m in models:
        ev = slice_a_overall[m]
        for ax, key, title in (
            (axes[0], "froc50_curve", "Slice A Descriptive FROC — IoU ≥ 0.50"),
            (axes[1], "froc75_curve", "Slice A Descriptive FROC — IoU ≥ 0.75"),
        ):
            bud = ev[key]["at_fp_budgets"]
            xs = [float(fp) for fp in FROC_FP_GRID]
            ys = [float(bud[str(fp)]["recall"]) for fp in FROC_FP_GRID]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.7, label=short_labels[m], color=colors[m])
            ax.axvline(0.425, color="#DC2626", ls="--", lw=0.9)
            ax.set_xlabel("False Positives / Image")
            ax.set_ylabel("Recall")
            ax.set_title(title)
            ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p4 = out_dir / "mr18a_froc_curves.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    return [str(p1), str(p2), str(p3), str(p4)]


def update_workbook(
    source_wb: Path | None,
    dest_wb: Path,
    overall_rows: list[dict[str, Any]],
    param_rows: list[dict[str, Any]],
    min_area_rows: list[dict[str, Any]],
) -> str | None:
    if source_wb is None or not source_wb.is_file():
        return None
    import openpyxl

    wb = openpyxl.load_workbook(source_wb)
    for name in ("MR18A AOS_ImgForm", "MR18A DinoUNet_Area"):
        if name in wb.sheetnames:
            del wb[name]

    ws1 = wb.create_sheet(title="MR18A AOS_ImgForm")
    cols1 = [
        "slice", "model", "source_threshold", "num_images", "gt_count",
        "AP", "AP50", "AP75", "AR100", "AP_small", "AP_medium",
        "recall", "locked_iou75_recall", "precision", "F1", "fp_per_image",
        "froc_iou50_at_0425", "froc_iou75_at_0425",
        "ms_per_image", "peak_device_memory_mib",
    ]
    ws1.append(cols1)
    for r in overall_rows:
        ws1.append([r.get(c) for c in cols1])
    ws1.append([])
    ws1.append(["Parameter Sensitivity Summary (Matched-Scene Factorial)"])
    pcols = [
        "slice", "parameter", "group_value", "model", "num_images", "gt_count",
        "AP", "AP50", "AP75", "AR100", "recall", "precision", "fp_per_image",
        "froc_iou50_at_0425", "froc_iou75_at_0425",
    ]
    ws1.append(pcols)
    for r in param_rows:
        ws1.append([r.get(c) for c in pcols])

    ws2 = wb.create_sheet(title="MR18A DinoUNet_Area")
    acols = [
        "variant", "mask_threshold", "min_area", "score_aggregation", "score_threshold",
        "AP", "AP50", "AP75", "AR100", "recall", "recall_coco_small", "recall_coco_medium",
        "precision", "F1", "fp_per_image", "froc_iou50_at_0425", "postproc_ms_per_image",
    ]
    ws2.append(acols)
    for r in min_area_rows:
        ws2.append([r.get(c) for c in acols])

    dest_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_wb)
    return str(dest_wb)


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aos-thermal-root",
        type=Path,
        default=default_paths.data / "aos/integral_images/Integral Images/data/SARAOS_thermal/AOS",
    )
    parser.add_argument("--outputs-root", type=Path, default=default_paths.outputs)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "mr18a_aos_image_formation_sensitivity",
    )
    parser.add_argument(
        "--yolo-python",
        type=Path,
        default=default_paths.outputs.parent / ".venv-yolo/bin/python",
    )
    parser.add_argument(
        "--source-workbook",
        type=Path,
        default=default_paths.outputs / "phase16c7_dino_unet_calibration/LogXY_Benchmark_20261211_phase16c7.xlsx",
    )
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--local-files-only", action="store_true")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")

    # 1. Verify all 4 checkpoints before loading or evaluating
    verified_ckpts: dict[str, dict[str, Any]] = {}
    for m_name, spec in MODEL_SPECS.items():
        ckpt_path = args.outputs_root / spec["relative_output_path"]
        sha = verify_checkpoint(ckpt_path, spec["expected_sha256"], m_name)
        verified_ckpts[m_name] = {**spec, "resolved_path": str(ckpt_path), "sha256": sha}

    # 2. Build TRAIN+VALID-only manifest (TEST strictly excluded)
    records, gt_by_image, inventory = build_train_valid_manifest(args.aos_thermal_root)
    device = select_device(args.device)

    slice_a_records = [r for r in records if r["in_slice_a"]]
    slice_b_records = [r for r in records if r["in_slice_b"]]
    slice_a_ids = [r["image_id"] for r in slice_a_records]
    slice_b_ids = [r["image_id"] for r in slice_b_records]

    # Compute exact GT box area median on Slice A canonical anchor for median-split size analysis
    canonical_gt_areas = []
    for r in slice_a_records:
        if r["is_canonical_optics"] and not r["conAHE"]:
            for gt in gt_by_image[r["image_id"]]:
                canonical_gt_areas.append((gt.box[2] - gt.box[0]) * (gt.box[3] - gt.box[1]))
    median_area_512 = float(np.median(canonical_gt_areas)) if canonical_gt_areas else 1024.0
    gt_size_audit = {
        "canonical_anchor_gt_count": len(canonical_gt_areas),
        "area_512_min": float(np.min(canonical_gt_areas)),
        "area_512_p25": float(np.percentile(canonical_gt_areas, 25)),
        "area_512_median": median_area_512,
        "area_512_p75": float(np.percentile(canonical_gt_areas, 75)),
        "area_512_max": float(np.max(canonical_gt_areas)),
        "coco_small_lt1024_count": int(sum(1 for a in canonical_gt_areas if a < 1024.0)),
        "coco_medium_1024_9216_count": int(sum(1 for a in canonical_gt_areas if 1024.0 <= a < 9216.0)),
        "coco_large_ge9216_count": int(sum(1 for a in canonical_gt_areas if a >= 9216.0)),
        "projected_256x320_area_min": float(np.min(canonical_gt_areas) * 0.3125),
        "projected_256x320_area_median": float(median_area_512 * 0.3125),
    }

    frozen_protocol = {
        "phase": "MR-18 Stage 18A",
        "date": "2026-12-11",
        "dataset": "Zenodo 6382373 SARAOS_thermal/AOS TRAIN + VALID ONLY (TEST strictly untouched)",
        "metadata_units_and_conventions": METADATA_UNITS_AND_CONVENTIONS,
        "inventory": inventory,
        "gt_size_audit": gt_size_audit,
        "prespecified_slices": {
            "Slice_A_optical_factorial": "rot=000 across all 8 TRAIN+VALID scenes x 3 fpH x 3 rx x 3 ry x 2 AHE = 432 images (exact balanced matched-scene factorial)",
            "Slice_B_rotation_sweep": "fpH=0.00, rx=0.0, ry=0.0 across all 8 TRAIN+VALID scenes x 9-10 rotations x 2 AHE = 158 images",
            "union_unique_images": len(records),
        },
        "models": {k: {fk: fv for fk, fv in v.items() if fk != "resolved_path"} for k, v in verified_ckpts.items()},
        "dino_unet_min_area_ablation": list(DINO_UNET_MIN_AREA_ABLATION),
        "zero_target_threshold_tuning": True,
        "zero_retraining": True,
        "device": str(device),
    }

    # 3. Mandatory online W&B tracking BEFORE any model execution
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr18a_aos_image_formation_sensitivity",
            group=tracking.group or "mr18a_aos_image_formation_sensitivity",
            tags=(*tracking.tags, "mr-18", "stage18a", "aos", "thermal", "image-formation", "sensitivity"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr18a_aos_image_formation_sensitivity",
        ),
        config=frozen_protocol,
        job_type="eval",
    )

    args.output_dir.mkdir(parents=True)
    (args.output_dir / "frozen_protocol.json").write_text(
        json.dumps(frozen_protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        mfields = [k for k in records[0].keys() if k not in ("image_path", "label_path")]
        w = csv.DictWriter(handle, fieldnames=mfields)
        w.writeheader()
        w.writerows([{k: r[k] for k in mfields} for r in records])

    print(
        f"Protocol frozen: {len(records)} unique TRAIN+VALID images "
        f"(Slice A={len(slice_a_records)}, Slice B={len(slice_b_records)}; 0 TEST accessed).",
        flush=True,
    )

    # 4. Run all 4 thermal detectors sequentially (zero target tuning)
    preds_by_model: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    runtime_by_model: dict[str, dict[str, Any]] = {}

    for m_name in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        print(f"=== Running {m_name} ===", flush=True)
        preds, rstats = run_dinov3_mvr_inference(
            m_name, Path(verified_ckpts[m_name]["resolved_path"]), records, device
        )
        preds_by_model[m_name] = preds
        runtime_by_model[m_name] = rstats

    print("=== Running thermal_yolo11s (isolated .venv-yolo) ===", flush=True)
    yolo_preds, yolo_rstats = run_yolo_subprocess_inference(
        args.yolo_python,
        Path(verified_ckpts["thermal_yolo11s"]["resolved_path"]),
        records,
        str(device),
        args.output_dir,
    )
    preds_by_model["thermal_yolo11s"] = yolo_preds
    runtime_by_model["thermal_yolo11s"] = yolo_rstats
    print(f"  [thermal_yolo11s] {yolo_rstats['ms_per_image']:.2f} ms/img, peak={yolo_rstats['peak_device_memory_mib']:.1f} MiB", flush=True)

    print("=== Running dino_unet_pseudo_mask_p16c7 (FP32 prob cache + min_area diagnostic) ===", flush=True)
    dino_probs, dino_fstats = run_dino_unet_cached_inference(
        Path(verified_ckpts["dino_unet_pseudo_mask_p16c7"]["resolved_path"]),
        records,
        device,
        args.output_dir / "prob_cache/dino_unet_pseudo_mask_aos_574_fp32.npz",
        local_files_only=args.local_files_only,
    )
    dino_p16c7_preds, dino_p16c7_post_ms = dino_unet_probs_to_preds(
        dino_probs, mask_threshold=0.30, min_area=64, score_aggregation="p90"
    )
    preds_by_model["dino_unet_pseudo_mask_p16c7"] = dino_p16c7_preds
    runtime_by_model["dino_unet_pseudo_mask_p16c7"] = {
        **dino_fstats,
        "postproc_ms_per_image": dino_p16c7_post_ms,
        "ms_per_image": dino_fstats["forward_ms_per_image"] + dino_p16c7_post_ms,
    }
    print(
        f"  [dino_unet_pseudo_mask_p16c7] fwd={dino_fstats['forward_ms_per_image']:.2f} + "
        f"post={dino_p16c7_post_ms:.2f} = {runtime_by_model['dino_unet_pseudo_mask_p16c7']['ms_per_image']:.2f} ms/img",
        flush=True,
    )

    # Save local unthresholded predictions (never committed or uploaded)
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for m_name, pmap in preds_by_model.items():
        flat = [p for r in records for p in pmap[r["image_id"]]]
        (pred_dir / f"{m_name}_predictions.json").write_text(
            json.dumps(predictions_to_coco_results(flat)), encoding="utf-8"
        )

    # 5. Evaluate overall slices (Slice A, Slice B, Canonical noAHE, Canonical conAHE, TRAIN, VALID O6, Empty F8+F10)
    slice_defs = [
        ("Slice_A_optical_432", slice_a_ids),
        ("Slice_B_rotation_158", slice_b_ids),
        ("Canonical_8_noAHE", [r["image_id"] for r in slice_a_records if r["is_canonical_optics"] and not r["conAHE"]]),
        ("Canonical_8_conAHE", [r["image_id"] for r in slice_a_records if r["is_canonical_optics"] and r["conAHE"]]),
        ("Slice_A_TRAIN_7scenes", [r["image_id"] for r in slice_a_records if r["split"] == "TRAIN"]),
        ("Slice_A_VALID_O6", [r["image_id"] for r in slice_a_records if r["split"] == "VALID"]),
        ("Slice_A_Empty_F8_F10", [r["image_id"] for r in slice_a_records if r["is_empty_scene"]]),
    ]
    overall_rows: list[dict[str, Any]] = []
    slice_a_overall_full: dict[str, dict[str, Any]] = {}
    for s_name, ids in slice_defs:
        for m_name, spec in MODEL_SPECS.items():
            ev = evaluate_subset(
                ids, gt_by_image, preds_by_model[m_name], spec["source_threshold"], median_area_512=median_area_512
            )
            if s_name == "Slice_A_optical_432":
                slice_a_overall_full[m_name] = ev
            row = {
                "slice": s_name,
                "model": m_name,
                "source_threshold": spec["source_threshold"],
                **{k: v for k, v in ev.items() if k not in ("froc50_curve", "froc75_curve", "size_recall")},
                "recall_coco_small": ev["size_recall"].get("coco_small_lt1024", {}).get("recall_iou50"),
                "recall_coco_medium": ev["size_recall"].get("coco_medium_1024_9216", {}).get("recall_iou50"),
                "recall_aos_smaller_half": ev["size_recall"].get("aos_smaller_half", {}).get("recall_iou50"),
                "recall_aos_larger_half": ev["size_recall"].get("aos_larger_half", {}).get("recall_iou50"),
                "ms_per_image": runtime_by_model[m_name]["ms_per_image"],
                "peak_device_memory_mib": runtime_by_model[m_name]["peak_device_memory_mib"],
            }
            overall_rows.append(row)

    # 6. Evaluate prespecified parameter sensitivity groups (matched-scene balanced factorial on Slice A + Slice B rotations)
    param_groups: list[tuple[str, str, list[tuple[str, list[str]]]]] = [
        ("Slice_A", "fpH_m", [(str(v), [r["image_id"] for r in slice_a_records if r["fpH_m"] == v]) for v in (-0.25, 0.0, 0.25)]),
        ("Slice_A_untilt", "fpH_m_untilt", [(str(v), [r["image_id"] for r in slice_a_records if r["fpH_m"] == v and r["tilt_axes"] == 0]) for v in (-0.25, 0.0, 0.25)]),
        ("Slice_A", "rx_deg", [(str(v), [r["image_id"] for r in slice_a_records if r["rx_deg"] == v]) for v in (-2.0, 0.0, 2.0)]),
        ("Slice_A", "ry_deg", [(str(v), [r["image_id"] for r in slice_a_records if r["ry_deg"] == v]) for v in (-2.0, 0.0, 2.0)]),
        ("Slice_A", "tilt_group", [(v, [r["image_id"] for r in slice_a_records if r["tilt_group"] == v]) for v in ("0_untilt", "1_single_axis_2deg", "2_dual_axis_4deg")]),
        ("Slice_A", "defocus_group", [(v, [r["image_id"] for r in slice_a_records if r["defocus_group"] == v]) for v in ("0_optimal_fpH0_rx0_ry0", "1_mild_1param", "2_moderate_2params", "3_extreme_3params")]),
        ("Slice_A", "conAHE", [(str(v), [r["image_id"] for r in slice_a_records if r["conAHE"] == v]) for v in (False, True)]),
        ("Slice_B", "rot_group", [
            ("rot_000_canonical", [r["image_id"] for r in slice_b_records if r["rot_deg"] == 0]),
            ("rot_nonzero", [r["image_id"] for r in slice_b_records if r["rot_deg"] != 0]),
        ]),
        ("Slice_B", "rot_quadrant", [(v, [r["image_id"] for r in slice_b_records if r["rot_quadrant"] == v]) for v in ("Q0_canonical_000", "Q1_001_090", "Q2_091_180", "Q3_181_270", "Q4_271_359")]),
    ]
    param_rows: list[dict[str, Any]] = []
    for sl_name, param_name, buckets in param_groups:
        for val_label, ids in buckets:
            for m_name, spec in MODEL_SPECS.items():
                ev = evaluate_subset(
                    ids, gt_by_image, preds_by_model[m_name], spec["source_threshold"], median_area_512=median_area_512
                )
                param_rows.append(
                    {
                        "slice": sl_name,
                        "parameter": param_name,
                        "group_value": val_label,
                        "model": m_name,
                        **{k: v for k, v in ev.items() if k not in ("froc50_curve", "froc75_curve", "size_recall")},
                    }
                )

    # 7. Per-scene breakdown + Matched-scene paired parameter contrasts (separating scene vs parameter effects)
    scene_rows: list[dict[str, Any]] = []
    paired_scene_contrasts: list[dict[str, Any]] = []
    all_scenes = sorted({(r["split"], r["scene"]) for r in slice_a_records})
    for split, scene in all_scenes:
        sc_a = [r for r in slice_a_records if r["scene"] == scene]
        sc_b = [r for r in slice_b_records if r["scene"] == scene]
        sc_a_ids = [r["image_id"] for r in sc_a]
        for m_name, spec in MODEL_SPECS.items():
            thr = spec["source_threshold"]
            ev = evaluate_subset(sc_a_ids, gt_by_image, preds_by_model[m_name], thr, median_area_512=median_area_512)
            scene_rows.append(
                {
                    "split": split,
                    "scene": scene,
                    "is_empty": sc_a[0]["is_empty_scene"],
                    "model": m_name,
                    **{k: v for k, v in ev.items() if k not in ("froc50_curve", "froc75_curve", "size_recall")},
                }
            )
            # Paired within-scene contrasts: conAHE vs noAHE, fpH!=0 vs fpH=0, tilt!=0 vs untilt, rot!=0 vs rot=0
            def _eval_pair(ids_ref: list[str], ids_alt: list[str], cname: str) -> None:
                e_ref = evaluate_subset(ids_ref, gt_by_image, preds_by_model[m_name], thr, median_area_512=median_area_512, include_pycoco=False)
                e_alt = evaluate_subset(ids_alt, gt_by_image, preds_by_model[m_name], thr, median_area_512=median_area_512, include_pycoco=False)
                paired_scene_contrasts.append(
                    {
                        "contrast": cname,
                        "split": split,
                        "scene": scene,
                        "is_empty": sc_a[0]["is_empty_scene"],
                        "model": m_name,
                        "ref_AP": e_ref["AP"],
                        "alt_AP": e_alt["AP"],
                        "delta_AP": (e_alt["AP"] - e_ref["AP"]) if (e_ref["AP"] is not None and e_alt["AP"] is not None) else None,
                        "ref_recall": e_ref["recall"],
                        "alt_recall": e_alt["recall"],
                        "delta_recall": (e_alt["recall"] - e_ref["recall"]) if (e_ref["recall"] is not None and e_alt["recall"] is not None) else None,
                        "ref_fp_per_image": e_ref["fp_per_image"],
                        "alt_fp_per_image": e_alt["fp_per_image"],
                        "delta_fp_per_image": e_alt["fp_per_image"] - e_ref["fp_per_image"],
                    }
                )

            _eval_pair(
                [r["image_id"] for r in sc_a if not r["conAHE"]],
                [r["image_id"] for r in sc_a if r["conAHE"]],
                "conAHE_minus_noAHE",
            )
            _eval_pair(
                [r["image_id"] for r in sc_a if r["fpH_m"] == 0.0],
                [r["image_id"] for r in sc_a if r["fpH_m"] != 0.0],
                "fpH_perturbed_minus_0m",
            )
            _eval_pair(
                [r["image_id"] for r in sc_a if r["tilt_axes"] == 0],
                [r["image_id"] for r in sc_a if r["tilt_axes"] == 2],
                "tilt_dual_4deg_minus_untilt",
            )
            _eval_pair(
                [r["image_id"] for r in sc_b if r["rot_deg"] == 0],
                [r["image_id"] for r in sc_b if r["rot_deg"] != 0],
                "rot_nonzero_minus_000",
            )

    # 8. Dedicated DinoUNetInspired min_area small-target suppression diagnostic on Slice A
    min_area_rows: list[dict[str, Any]] = []
    for area in DINO_UNET_MIN_AREA_ABLATION:
        pmap, post_ms = dino_unet_probs_to_preds(dino_probs, mask_threshold=0.30, min_area=area, score_aggregation="p90")
        ev = evaluate_subset(slice_a_ids, gt_by_image, pmap, 0.99, median_area_512=median_area_512)
        min_area_rows.append(
            {
                "variant": f"p90_099_area{area}",
                "mask_threshold": 0.30,
                "min_area": area,
                "score_aggregation": "p90",
                "score_threshold": 0.99,
                **{k: v for k, v in ev.items() if k not in ("froc50_curve", "froc75_curve", "size_recall")},
                "recall_coco_small": ev["size_recall"].get("coco_small_lt1024", {}).get("recall_iou50"),
                "recall_coco_medium": ev["size_recall"].get("coco_medium_1024_9216", {}).get("recall_iou50"),
                "recall_aos_smaller_half": ev["size_recall"].get("aos_smaller_half", {}).get("recall_iou50"),
                "recall_aos_larger_half": ev["size_recall"].get("aos_larger_half", {}).get("recall_iou50"),
                "postproc_ms_per_image": post_ms,
            }
        )
    # Also include Phase 16C.6 original (0.30 / 8 / mean / 0.60) as diagnostic reference
    pmap_orig, post_orig_ms = dino_unet_probs_to_preds(dino_probs, mask_threshold=0.30, min_area=8, score_aggregation="mean")
    ev_orig = evaluate_subset(slice_a_ids, gt_by_image, pmap_orig, 0.60, median_area_512=median_area_512)
    min_area_rows.append(
        {
            "variant": "p16c6_orig_mean_060_area8",
            "mask_threshold": 0.30,
            "min_area": 8,
            "score_aggregation": "mean",
            "score_threshold": 0.60,
            **{k: v for k, v in ev_orig.items() if k not in ("froc50_curve", "froc75_curve", "size_recall")},
            "recall_coco_small": ev_orig["size_recall"].get("coco_small_lt1024", {}).get("recall_iou50"),
            "recall_coco_medium": ev_orig["size_recall"].get("coco_medium_1024_9216", {}).get("recall_iou50"),
            "recall_aos_smaller_half": ev_orig["size_recall"].get("aos_smaller_half", {}).get("recall_iou50"),
            "recall_aos_larger_half": ev_orig["size_recall"].get("aos_larger_half", {}).get("recall_iou50"),
            "postproc_ms_per_image": post_orig_ms,
        }
    )
    component_area_audit = analyze_dino_unet_component_areas(
        dino_probs, gt_by_image, set(slice_a_ids), mask_threshold=0.30, score_aggregation="p90", score_threshold=0.99
    )

    # 9. Charts + Workbook + Mandatory Online W&B Tables & Native Charts
    charts = make_charts(param_rows, scene_rows, min_area_rows, slice_a_overall_full, args.output_dir)
    dest_wb = args.output_dir / "LogXY_Benchmark_20261211_mr18a.xlsx"
    workbook_path = update_workbook(args.source_workbook, dest_wb, overall_rows, param_rows, min_area_rows)

    slice_a_rows = [r for r in overall_rows if r["slice"] == "Slice_A_optical_432"]
    for r in slice_a_rows:
        m = r["model"]
        tracker.log(
            {
                f"slice_a/{m}/AP": r["AP"],
                f"slice_a/{m}/AP50": r["AP50"],
                f"slice_a/{m}/AP75": r["AP75"],
                f"slice_a/{m}/AR100": r["AR100"],
                f"slice_a/{m}/recall": r["recall"],
                f"slice_a/{m}/precision": r["precision"],
                f"slice_a/{m}/fp_per_image": r["fp_per_image"],
                f"slice_a/{m}/froc_iou50_at_0425": r["froc_iou50_at_0425"],
                f"slice_a/{m}/froc_iou75_at_0425": r["froc_iou75_at_0425"],
                f"slice_a/{m}/ms_per_image": r["ms_per_image"],
            }
        )

    ov_cols = list(overall_rows[0].keys())
    tbl_ov = tracker.log_table("mr18a_overall_slices", columns=ov_cols, rows=[[r[c] for c in ov_cols] for r in overall_rows])
    tbl_sa = tracker.log_table("mr18a_slice_a_models", columns=ov_cols, rows=[[r[c] for c in ov_cols] for r in slice_a_rows])
    tracker.log_native_bar("mr18a_slice_a_ap", tbl_sa, label="model", value="AP", title="MR-18A AOS Thermal Slice A (432 imgs) — Ranked AP")
    tracker.log_native_bar("mr18a_slice_a_ap75", tbl_sa, label="model", value="AP75", title="MR-18A AOS Thermal Slice A — Ranked AP75")
    tracker.log_native_bar("mr18a_slice_a_recall", tbl_sa, label="model", value="recall", title="MR-18A AOS Thermal Slice A — Source-Locked Recall")
    tracker.log_native_bar("mr18a_slice_a_fp", tbl_sa, label="model", value="fp_per_image", title="MR-18A AOS Thermal Slice A — Source-Locked FP/image")
    tracker.log_native_bar("mr18a_slice_a_froc50", tbl_sa, label="model", value="froc_iou50_at_0425", title="MR-18A Slice A — Descriptive FROC IoU50 @ 0.425 FP/img")

    p_cols = list(param_rows[0].keys())
    tracker.log_table("mr18a_parameter_sensitivity", columns=p_cols, rows=[[r[c] for c in p_cols] for r in param_rows])
    s_cols = list(scene_rows[0].keys())
    tracker.log_table("mr18a_per_scene_breakdown", columns=s_cols, rows=[[r[c] for c in s_cols] for r in scene_rows])
    c_cols = list(paired_scene_contrasts[0].keys())
    tracker.log_table("mr18a_paired_scene_contrasts", columns=c_cols, rows=[[r[c] for c in c_cols] for r in paired_scene_contrasts])
    a_cols = list(min_area_rows[0].keys())
    tbl_area = tracker.log_table("mr18a_dino_unet_min_area_ablation", columns=a_cols, rows=[[r[c] for c in a_cols] for r in min_area_rows])
    tracker.log_native_bar("mr18a_dino_unet_area_recall", tbl_area, label="variant", value="recall", title="MR-18A DinoUNet AOS Recall vs min_area")

    tracker.update_summary(
        {
            "slice_a_images": len(slice_a_ids),
            "slice_b_images": len(slice_b_ids),
            "test_split_accessed": False,
            "dino_unet_suppressed_tp_at_min_area_64": component_area_audit["suppressed_tp_count_at_min_area_64"],
            "best_slice_a_AP": max(r["AP"] for r in slice_a_rows if r["AP"] is not None),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    # 10. Export local JSON & CSV summaries
    aggregate = {
        "phase": "MR-18 Stage 18A",
        "date": "2026-12-11",
        "frozen_protocol": frozen_protocol,
        "runtime": runtime_by_model,
        "overall_slices": overall_rows,
        "parameter_sensitivity": param_rows,
        "per_scene_breakdown": scene_rows,
        "paired_scene_contrasts": paired_scene_contrasts,
        "dino_unet_min_area_ablation": min_area_rows,
        "dino_unet_component_area_audit": component_area_audit,
        "charts": charts,
        "workbook": workbook_path,
        "wandb": wandb_meta,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for fname, rows_list in (
        ("overall_slices.csv", overall_rows),
        ("parameter_sensitivity.csv", param_rows),
        ("per_scene_breakdown.csv", scene_rows),
        ("paired_scene_contrasts.csv", paired_scene_contrasts),
        ("dino_unet_min_area_ablation.csv", min_area_rows),
    ):
        with (args.output_dir / fname).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_list[0].keys()))
            writer.writeheader()
            writer.writerows(rows_list)

    print(
        json.dumps(
            {
                "wandb": wandb_meta,
                "workbook": workbook_path,
                "slice_a_overall": [
                    {k: r[k] for k in ("model", "AP", "AP50", "AP75", "AR100", "recall", "precision", "fp_per_image", "froc_iou50_at_0425", "ms_per_image")}
                    for r in slice_a_rows
                ],
                "dino_unet_component_area_audit": component_area_audit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
