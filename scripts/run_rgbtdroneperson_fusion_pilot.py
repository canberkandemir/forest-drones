#!/usr/bin/env python3
"""Prepare, train, and evaluate the bounded RGBTDronePerson Fusion pilot."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3FCOSHead,
    DINOv3MVRFCOSHead,
    PreprocessInfo,
    build_fcos_targets,
    choose_device,
    decode_fcos_predictions,
    extract_mvr_and_final_patch_features,
    load_dinov3,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.rgbt_fusion import (  # noqa: E402
    local_window_reference_fusion,
    window_covers_offset,
)


ARMS = ("thermal", "rgb_to_thermal", "local_window_fusion")
HUMAN_CATEGORIES = {0: "person", 1: "rider", 2: "crowd"}
UNCERTAIN_CATEGORY_ID = 3
DEFAULT_DATA = Path("/Users/canberk/Desktop/LogXY/data/rgbt_dronesperson")
DEFAULT_DATASET = DEFAULT_DATA / "extracted_20261104"
DEFAULT_VALIDATION = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/validation_20261104_rerun1"
)
DEFAULT_MVR_CHECKPOINT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/dinov3_mvr/"
    "train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104"
)
DEFAULT_THRESHOLDS = tuple(
    sorted({0.001, *np.linspace(0.01, 0.95, 189).round(5).tolist()})
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def phash(path: Path) -> int:
    with Image.open(path) as image:
        array = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    coefficients = dctn(array, type=2, norm="ortho")[:8, :8].reshape(-1)
    median = float(np.median(coefficients[1:]))
    result = 0
    for bit in coefficients > median:
        result = (result << 1) | int(bit)
    return result


def _pair_hash(record: dict[str, Any]) -> tuple[int, int]:
    return phash(Path(record["rgb_path"])), phash(Path(record["thermal_path"]))


def _combined_hamming(left: tuple[int, int], right: tuple[int, int]) -> int:
    return (left[0] ^ right[0]).bit_count() + (left[1] ^ right[1]).bit_count()


def _load_coco(path: Path, dataset_root: Path, split: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    categories = {int(row["id"]): str(row["name"]) for row in payload["categories"]}
    if categories != {0: "person", 1: "rider", 2: "crowd", 3: "uncertain"}:
        raise ValueError(f"Unexpected categories in {path}: {categories}")
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload["annotations"]:
        by_image[int(annotation["image_id"])].append(annotation)
    records = []
    for image in sorted(payload["images"], key=lambda row: str(row["file_name"])):
        filename = str(image["file_name"])
        rgb_path = dataset_root / split / "visible" / filename
        thermal_path = dataset_root / split / "thermal" / filename
        if not rgb_path.is_file() or not thermal_path.is_file():
            raise FileNotFoundError(filename)
        with Image.open(rgb_path) as rgb, Image.open(thermal_path) as thermal:
            if rgb.size != (640, 512) or thermal.size != (640, 512):
                raise ValueError(f"Unexpected image dimensions for {split}/{filename}")
        human_boxes = []
        ignore_boxes = []
        invalid = []
        for annotation in by_image.get(int(image["id"]), []):
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            if width <= 0 or height <= 0:
                invalid.append(int(annotation["id"]))
                continue
            box = [
                max(0.0, x),
                max(0.0, y),
                min(640.0, x + width),
                min(512.0, y + height),
            ]
            if box[2] <= box[0] or box[3] <= box[1]:
                invalid.append(int(annotation["id"]))
                continue
            category_id = int(annotation["category_id"])
            item = {
                "annotation_id": int(annotation["id"]),
                "box": box,
                "source_category_id": category_id,
                "source_category": categories[category_id],
            }
            if category_id in HUMAN_CATEGORIES:
                human_boxes.append(item)
            elif category_id == UNCERTAIN_CATEGORY_ID:
                ignore_boxes.append(item)
        records.append(
            {
                "uid": f"{split}:{filename}",
                "split": split,
                "source_image_id": int(image["id"]),
                "filename": filename,
                "rgb_path": str(rgb_path.resolve()),
                "thermal_path": str(thermal_path.resolve()),
                "width": 640,
                "height": 512,
                "annotation_canvas_width": int(image["width"]),
                "annotation_canvas_height": int(image["height"]),
                "human_boxes": human_boxes,
                "ignore_boxes": ignore_boxes,
                "invalid_annotation_ids": invalid,
            }
        )
    return records


def _strong_val_near_duplicates(path: Path) -> set[str]:
    excluded = set()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                int(row["combined_phash_hamming"]) <= 8
                and float(row["visible_thumbnail_correlation"]) >= 0.95
                and float(row["thermal_thumbnail_correlation"]) >= 0.95
            ):
                excluded.add(row["val_filename"])
    if len(excluded) != 53:
        raise ValueError(f"Expected 53 strong near-duplicate validation pairs, got {len(excluded)}")
    return excluded


def build_protocol(args: argparse.Namespace) -> dict[str, Any]:
    train = _load_coco(args.annotation_root / "train_thermal.json", args.dataset_root, "train")
    validation = _load_coco(args.annotation_root / "val_thermal.json", args.dataset_root, "val")
    if len(train) != 4900 or len(validation) != 1225:
        raise ValueError("Validated official pair counts changed")

    rng = random.Random(args.seed)
    calibration = rng.sample(train, args.calibration_count)
    calibration_names = {record["filename"] for record in calibration}
    calibration_hashes = [_pair_hash(record) for record in calibration]
    candidates = [record for record in train if record["filename"] not in calibration_names]
    rng.shuffle(candidates)
    pilot_train = []
    rejected_near_calibration = []
    for record in candidates:
        pair_hash = _pair_hash(record)
        if min(_combined_hamming(pair_hash, value) for value in calibration_hashes) <= 8:
            rejected_near_calibration.append(record["filename"])
            continue
        pilot_train.append(record)
        if len(pilot_train) == args.train_count:
            break
    if len(pilot_train) != args.train_count:
        raise RuntimeError("Could not construct requested training subset")

    excluded = _strong_val_near_duplicates(args.validation_root / "near_duplicate_diagnostic.csv")
    filtered_validation = [record for record in validation if record["filename"] not in excluded]
    if len(filtered_validation) != 1172:
        raise ValueError("Near-duplicate-filtered validation must contain 1172 images")

    all_selected = {record["uid"]: record for record in pilot_train + calibration + validation}
    for index, record in enumerate(sorted(all_selected.values(), key=lambda row: row["uid"]), start=1):
        record["image_id"] = index
        record["cache_path"] = str(
            (args.output_dir / "prepared" / "features" / record["split"] / f"{Path(record['filename']).stem}.pt").resolve()
        )
    role_uids = {
        "pilot_train": [record["uid"] for record in pilot_train],
        "calibration": [record["uid"] for record in calibration],
        "evaluation_filtered": [record["uid"] for record in filtered_validation],
        "official_validation_diagnostic": [record["uid"] for record in validation],
    }
    return {
        "protocol": "bounded RGBTDronePerson thermal-reference Full-MVR FCOS Fusion pilot",
        "seed": args.seed,
        "train_count": len(pilot_train),
        "calibration_count": len(calibration),
        "evaluation_filtered_count": len(filtered_validation),
        "official_validation_count": len(validation),
        "excluded_validation_near_duplicates": sorted(excluded),
        "train_candidates_rejected_near_calibration": rejected_near_calibration,
        "train_calibration_filename_overlap": sorted(
            set(role_uids["pilot_train"]) & set(role_uids["calibration"])
        ),
        "roles": role_uids,
        "records": sorted(all_selected.values(), key=lambda row: row["uid"]),
    }


def _info_dict(info: PreprocessInfo) -> dict[str, int | float]:
    return {name: getattr(info, name) for name in info.__dataclass_fields__}


def _info_from_dict(payload: dict[str, int | float]) -> PreprocessInfo:
    return PreprocessInfo(**payload)


def prepare(args: argparse.Namespace) -> None:
    prepared = args.output_dir / "prepared"
    manifest_path = prepared / "manifest.json"
    if manifest_path.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {manifest_path}")
    prepared.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else build_protocol(args)

    device = choose_device(args.device)
    processor, backbone = load_dinov3(device)
    checkpoint = torch.load(args.mvr_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "mvr":
        raise ValueError("Initialization checkpoint is not Full MVR")
    full_model = DINOv3MVRFCOSHead()
    full_model.load_state_dict(checkpoint["model_state"], strict=True)
    readout = full_model.readout.to(device).eval()
    for parameter in readout.parameters():
        parameter.requires_grad_(False)

    if not window_covers_offset(radius=args.window_radius, stride=16, offset_pixels=30.59):
        raise ValueError("Configured local window does not cover audited resized p95 offset")
    grid_height, grid_width, channels = 42, 52, 384
    projected = len(manifest["records"]) * len(ARMS) * grid_height * grid_width * channels * 2
    free = __import__("shutil").disk_usage(args.output_dir.parent).free
    if free - projected < 20 * 1024**3:
        raise RuntimeError("Projected cache would leave less than 20 GiB free")

    if device.type == "mps" and hasattr(torch.mps, "reset_peak_memory_stats"):
        torch.mps.reset_peak_memory_stats()
    started = time.perf_counter()
    fusion_weights = []
    for position, record in enumerate(manifest["records"], start=1):
        cache_path = Path(record["cache_path"])
        if cache_path.is_file() and args.resume:
            continue
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(record["rgb_path"]) as image:
            rgb_image = image.convert("RGB")
        with Image.open(record["thermal_path"]) as image:
            thermal_image = image.convert("L").convert("RGB")
        with torch.inference_mode():
            rgb_intermediate, rgb_final, rgb_info = extract_mvr_and_final_patch_features(
                rgb_image, processor, backbone, device, args.short_side, (3, 6, 9)
            )
            thermal_intermediate, thermal_final, thermal_info = extract_mvr_and_final_patch_features(
                thermal_image, processor, backbone, device, args.short_side, (3, 6, 9)
            )
            if rgb_info != thermal_info:
                raise ValueError(f"Preprocess mismatch for {record['uid']}")
            rgb_layers = torch.cat((rgb_intermediate, rgb_final.unsqueeze(0)), dim=0)
            thermal_layers = torch.cat((thermal_intermediate, thermal_final.unsqueeze(0)), dim=0)
            fused_layers, diagnostics = local_window_reference_fusion(
                rgb_layers,
                thermal_layers,
                radius=args.window_radius,
                max_rgb_weight=args.max_rgb_weight,
            )
            outputs = {
                "rgb_to_thermal": readout(rgb_layers),
                "thermal": readout(thermal_layers),
                "local_window_fusion": readout(fused_layers),
            }
        fusion_weights.append(float(diagnostics["rgb_weight"].mean().cpu()))
        torch.save(
            {
                **{name: value.half().cpu() for name, value in outputs.items()},
                "preprocess": _info_dict(rgb_info),
            },
            cache_path,
        )
        if position % 50 == 0:
            print(f"cached {position}/{len(manifest['records'])}", flush=True)
    elapsed = time.perf_counter() - started
    manifest.update(
        {
            "data_root": str(args.dataset_root.resolve()),
            "annotation_root": str(args.annotation_root.resolve()),
            "mvr_checkpoint": str(args.mvr_checkpoint.resolve()),
            "mvr_checkpoint_sha256": sha256_file(args.mvr_checkpoint),
            "fcos_initial_state_sha256": state_digest(full_model.fcos.state_dict()),
            "model_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
            "layers": [3, 6, 9, 12],
            "short_side": args.short_side,
            "window_radius_cells": args.window_radius,
            "window_span_resized_pixels": args.window_radius * 16,
            "audited_alignment_p95_resized_pixels": 30.59,
            "window_covers_audited_p95": True,
            "max_rgb_weight": args.max_rgb_weight,
            "coordinate_frame": "thermal reference; RGB arm predicts thermal-reference boxes",
            "annotation_policy": {
                "human_categories_merged": ["person", "rider", "crowd"],
                "uncertain": "classification ignore region",
                "invalid_zero_width_annotation_id": 562,
                "canvas_mismatches": ["00065.jpg", "00067.jpg", "00076.jpg"],
                "canvas_handling": "top-left coordinates retained on decoded 640x512 image; boxes clipped only to actual image bounds",
            },
            "prepare_seconds": elapsed,
            "seconds_per_pair": elapsed / max(1, len(manifest["records"])),
            "mean_rgb_fusion_weight": float(np.mean(fusion_weights)) if fusion_weights else None,
            "peak_mps_driver_bytes": (
                int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None
            ),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("train_count", "calibration_count", "evaluation_filtered_count", "prepare_seconds")}, indent=2))


def _load_cache(record: dict[str, Any], arm: str, device: torch.device) -> tuple[torch.Tensor, PreprocessInfo]:
    payload = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
    return payload[arm].float().to(device), _info_from_dict(payload["preprocess"])


def _ignore_grid(boxes: list[dict[str, Any]], info: PreprocessInfo) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        (torch.arange(info.grid_height) + 0.5) * 16,
        (torch.arange(info.grid_width) + 0.5) * 16,
        indexing="ij",
    )
    mask = torch.zeros((info.grid_height, info.grid_width), dtype=torch.bool)
    for item in boxes:
        x1, y1, x2, y2 = item["box"]
        mask |= (
            (xx >= x1 * info.scale_x)
            & (xx <= x2 * info.scale_x)
            & (yy >= y1 * info.scale_y)
            & (yy <= y2 * info.scale_y)
        )
    return mask


def _loss(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    valid_classification: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    class_logits, raw_box, center_logits = outputs
    classification, boxes, centerness, positive = targets
    bce = F.binary_cross_entropy_with_logits(class_logits, classification, reduction="none")
    probability = class_logits.sigmoid()
    p_t = probability * classification + (1 - probability) * (1 - classification)
    alpha_t = 0.75 * classification + 0.25 * (1 - classification)
    focal = alpha_t * (1 - p_t).pow(2.0) * bce
    classification_loss = focal[valid_classification].sum() / positive.sum().clamp(min=1)
    if positive.any():
        regression = F.smooth_l1_loss(
            torch.log1p(F.softplus(raw_box[positive])),
            torch.log1p(boxes[positive]),
            beta=0.25,
        )
        center = F.binary_cross_entropy_with_logits(center_logits[positive], centerness[positive])
    else:
        regression = raw_box.sum() * 0.0
        center = center_logits.sum() * 0.0
    total = classification_loss + 2.0 * regression + center
    return total, {"total": total, "classification": classification_loss, "regression": regression, "centerness": center}


def _records_for_role(manifest: dict[str, Any], role: str) -> list[dict[str, Any]]:
    by_uid = {record["uid"]: record for record in manifest["records"]}
    return [by_uid[uid] for uid in manifest["roles"][role]]


def _ground_truth(records: list[dict[str, Any]]) -> list[EvaluationGroundTruth]:
    result = []
    for record in records:
        for item in record["human_boxes"]:
            result.append(EvaluationGroundTruth(
                image_id=record["image_id"], annotation_id=item["annotation_id"],
                box=item["box"], visibility_level=100,
            ))
    return result


def _group(items: list[Any]) -> dict[int | str, list[Any]]:
    grouped: dict[int | str, list[Any]] = defaultdict(list)
    for item in items:
        grouped[item.image_id].append(item)
    return grouped


def _filter_ignore(
    predictions: list[EvaluationPrediction], records: list[dict[str, Any]]
) -> list[EvaluationPrediction]:
    by_id = {record["image_id"]: record for record in records}
    result = []
    for prediction in predictions:
        record = by_id[prediction.image_id]
        valid_iou = max((box_iou(prediction.box, item["box"]) for item in record["human_boxes"]), default=0.0)
        ignore_iou = max((box_iou(prediction.box, item["box"]) for item in record["ignore_boxes"]), default=0.0)
        if ignore_iou >= 0.5 and valid_iou < 0.5:
            continue
        result.append(prediction)
    return result


def _predict(
    head: DINOv3FCOSHead, records: list[dict[str, Any]], arm: str, device: torch.device
) -> tuple[list[EvaluationPrediction], float]:
    predictions = []
    started = time.perf_counter()
    head.eval()
    with torch.inference_mode():
        for record in records:
            features, info = _load_cache(record, arm, device)
            decoded = decode_fcos_predictions(
                *head(features), info, conf_threshold=0.001, nms_threshold=0.5, topk=300
            )
            predictions.extend(
                EvaluationPrediction(
                    image_id=record["image_id"], box=[float(v) for v in row["box"]],
                    confidence=float(row["confidence"]),
                )
                for row in decoded[:100]
            )
    elapsed = time.perf_counter() - started
    return _filter_ignore(predictions, records), elapsed


def train(args: argparse.Namespace) -> None:
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    output = args.output_dir
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    train_records = _records_for_role(manifest, "pilot_train")
    calibration_records = _records_for_role(manifest, "calibration")
    checkpoint = torch.load(Path(manifest["mvr_checkpoint"]), map_location="cpu", weights_only=False)
    source = DINOv3MVRFCOSHead()
    source.load_state_dict(checkpoint["model_state"], strict=True)
    initial_state = copy.deepcopy(source.fcos.state_dict())
    device = choose_device(args.device)
    if device.type == "mps" and hasattr(torch.mps, "reset_peak_memory_stats"):
        torch.mps.reset_peak_memory_stats()
    arm_summaries = []
    for arm in ARMS:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        head = DINOv3FCOSHead().to(device)
        head.load_state_dict(initial_state, strict=True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=1e-4)
        history = []
        started = time.perf_counter()
        steps = 0
        for epoch in range(args.epochs):
            order = list(range(len(train_records)))
            random.Random(args.seed + epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            totals = defaultdict(float)
            positives = 0
            for position, index in enumerate(order, start=1):
                record = train_records[index]
                features, info = _load_cache(record, arm, device)
                classification, boxes, centerness, positive, _stats = build_fcos_targets(record["human_boxes"], info)
                ignored = _ignore_grid(record["ignore_boxes"], info)
                valid_classification = (~ignored) | positive
                tensors = tuple(value.to(device) for value in (classification, boxes, centerness, positive))
                loss, parts = _loss(head(features), tensors, valid_classification.to(device))
                (loss / args.gradient_accumulation).backward()
                for name, value in parts.items():
                    totals[name] += float(value.detach().cpu())
                positives += int(positive.sum())
                if position % args.gradient_accumulation == 0 or position == len(order):
                    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f"Nonfinite gradient in {arm}")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
            history.append({
                "epoch": epoch + 1, "optimizer_steps": steps,
                "positive_locations": positives,
                **{name: value / len(order) for name, value in totals.items()},
            })
            print(f"{arm} epoch {epoch + 1}/{args.epochs} loss={history[-1]['total']:.5f}", flush=True)

        arm_dir = output / arm
        arm_dir.mkdir()
        checkpoint_path = arm_dir / "fcos_head.pt"
        torch.save({
            "arm": arm, "head_state_dict": head.state_dict(), "history": history,
            "initial_state_sha256": state_digest(initial_state), "seed": args.seed,
            "epochs": args.epochs, "train_count": len(train_records),
        }, checkpoint_path)
        calibration_predictions, calibration_seconds = _predict(head, calibration_records, arm, device)
        calibration_gt = _ground_truth(calibration_records)
        sweep = evaluate_confidence_sweep(
            _group(calibration_gt), _group(calibration_predictions),
            [record["image_id"] for record in calibration_records],
            confidence_thresholds=DEFAULT_THRESHOLDS, iou_threshold=0.5,
            fp_budgets=(args.fp_budget,),
        )
        operating = sweep["matched_false_positive_budgets"].get(str(args.fp_budget))
        if operating is None:
            operating = min(sweep["rows"], key=lambda row: row["false_positives_per_image"])
        summary = {
            "arm": arm, "checkpoint": str(checkpoint_path.resolve()), "history": history,
            "train_seconds": time.perf_counter() - started,
            "calibration_seconds": calibration_seconds,
            "calibration_threshold": operating["confidence_threshold"],
            "calibration_metrics": operating,
            "fp_budget_satisfied": operating["false_positives_per_image"] <= args.fp_budget,
            "optimizer_steps": steps,
        }
        (arm_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        arm_summaries.append(summary)
    (output / "matched_training_summary.json").write_text(json.dumps({
        "prepared_manifest": str((args.prepared_dir / "manifest.json").resolve()),
        "initial_state_sha256": state_digest(initial_state),
        "initialization": "same ForestPersons-trained Frozen Full-MVR FCOS weights; FCOS adapted independently in every arm; MVR readout frozen during cache creation",
        "arms": arm_summaries,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }, indent=2) + "\n")


def _category_recall(
    records: list[dict[str, Any]], predictions: list[EvaluationPrediction], threshold: float
) -> dict[str, dict[str, int | float]]:
    by_prediction = _group([item for item in predictions if item.confidence >= threshold])
    totals = defaultdict(int)
    matched = defaultdict(int)
    for record in records:
        gt = record["human_boxes"]
        used = set()
        for prediction in sorted(by_prediction.get(record["image_id"], []), key=lambda item: item.confidence, reverse=True):
            candidates = [(box_iou(prediction.box, item["box"]), index) for index, item in enumerate(gt) if index not in used]
            if candidates:
                iou, index = max(candidates)
                if iou >= 0.5:
                    used.add(index)
        for index, item in enumerate(gt):
            category = item["source_category"]
            totals[category] += 1
            matched[category] += int(index in used)
    return {
        name: {"gt": totals[name], "tp": matched[name], "recall": matched[name] / totals[name] if totals[name] else 0.0}
        for name in HUMAN_CATEGORIES.values()
    }


def _matched_annotation_ids(
    records: list[dict[str, Any]], predictions: list[EvaluationPrediction], threshold: float
) -> set[int]:
    by_prediction = _group([item for item in predictions if item.confidence >= threshold])
    result = set()
    for record in records:
        gt = record["human_boxes"]
        used = set()
        for prediction in sorted(by_prediction.get(record["image_id"], []), key=lambda item: item.confidence, reverse=True):
            candidates = [(box_iou(prediction.box, item["box"]), index) for index, item in enumerate(gt) if index not in used]
            if candidates:
                iou, index = max(candidates)
                if iou >= 0.5:
                    used.add(index)
                    result.add(int(gt[index]["annotation_id"]))
    return result


def evaluate(args: argparse.Namespace) -> None:
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    training = json.loads((args.training_dir / "matched_training_summary.json").read_text())
    thresholds = {item["arm"]: float(item["calibration_threshold"]) for item in training["arms"]}
    output = args.output_dir
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    device = choose_device(args.device)
    results = {}
    prediction_sets = {}
    for protocol in ("evaluation_filtered", "official_validation_diagnostic"):
        records = _records_for_role(manifest, protocol)
        gt = _ground_truth(records)
        image_ids = [record["image_id"] for record in records]
        protocol_rows = []
        prediction_sets[protocol] = {}
        for arm in ARMS:
            payload = torch.load(args.training_dir / arm / "fcos_head.pt", map_location="cpu", weights_only=False)
            head = DINOv3FCOSHead().to(device)
            head.load_state_dict(payload["head_state_dict"], strict=True)
            predictions, elapsed = _predict(head, records, arm, device)
            threshold = thresholds[arm]
            custom = evaluate_custom_metrics(_group(gt), _group(predictions), image_ids, threshold, 0.5)
            coco = evaluate_coco_style(gt, predictions, image_ids, max_dets=(1, 10, 100))
            row = {
                "protocol": protocol, "arm": arm, "images": len(records), "gt_human_regions": len(gt),
                "threshold_from_calibration": threshold,
                "ap": coco["AP"], "ap50": coco["AP50"], "ap75": coco["AP75"],
                "ar100": coco["AR_by_max_dets"]["100"],
                "recall": custom["overall"]["recall"], "precision": custom["overall"]["precision"],
                "tp": custom["overall"]["true_positives"], "fp": custom["overall"]["false_positives"],
                "fn": custom["overall"]["false_negatives"],
                "fp_per_image": custom["false_positives_per_image"],
                "fp_budget_satisfied": custom["false_positives_per_image"] <= args.fp_budget,
                "per_category": _category_recall(records, predictions, threshold),
                "cached_head_seconds": elapsed,
                "cached_head_seconds_per_image": elapsed / len(records),
            }
            protocol_rows.append(row)
            prediction_sets[protocol][arm] = _matched_annotation_ids(records, predictions, threshold)
            (output / f"{protocol}_{arm}_predictions.json").write_text(json.dumps([
                {"image_id": item.image_id, "bbox_xyxy": item.box, "score": item.confidence}
                for item in predictions
            ]) + "\n")
        results[protocol] = protocol_rows

    comparison = {}
    for protocol in results:
        thermal = prediction_sets[protocol]["thermal"]
        fusion = prediction_sets[protocol]["local_window_fusion"]
        comparison[protocol] = {
            "fusion_recovered_vs_thermal": len(fusion - thermal),
            "fusion_lost_vs_thermal": len(thermal - fusion),
            "net_matched_change": len(fusion) - len(thermal),
            "recovered_annotation_ids": sorted(fusion - thermal),
            "lost_annotation_ids": sorted(thermal - fusion),
        }
    payload = {
        "metrics": results, "thermal_vs_fusion": comparison,
        "threshold_source": "independent train-derived calibration subset only",
        "primary_protocol": "evaluation_filtered (53 strong train-near-duplicate validation pairs excluded; not verified scene-disjoint)",
        "official_validation": "diagnostic only",
    }
    (output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    flat = []
    for rows in results.values():
        for row in rows:
            flat.append({key: value for key, value in row.items() if key != "per_category"})
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("mps", "cpu", "auto"), default="mps")

    prepare_parser = sub.add_parser("prepare", parents=[common])
    prepare_parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    prepare_parser.add_argument("--annotation-root", type=Path, default=DEFAULT_DATA)
    prepare_parser.add_argument("--validation-root", type=Path, default=DEFAULT_VALIDATION)
    prepare_parser.add_argument("--mvr-checkpoint", type=Path, default=DEFAULT_MVR_CHECKPOINT)
    prepare_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    prepare_parser.add_argument("--train-count", type=int, default=400)
    prepare_parser.add_argument("--calibration-count", type=int, default=100)
    prepare_parser.add_argument("--short-side", type=int, default=672)
    prepare_parser.add_argument("--window-radius", type=int, default=2)
    prepare_parser.add_argument("--max-rgb-weight", type=float, default=0.5)
    prepare_parser.add_argument("--seed", type=int, default=20261104)
    prepare_parser.add_argument("--resume", action="store_true")
    prepare_parser.set_defaults(func=prepare)

    train_parser = sub.add_parser("train", parents=[common])
    train_parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_OUTPUT / "prepared")
    train_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "training")
    train_parser.add_argument("--epochs", type=int, default=2)
    train_parser.add_argument("--gradient-accumulation", type=int, default=4)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--seed", type=int, default=20261104)
    train_parser.add_argument("--fp-budget", type=float, default=0.425)
    train_parser.set_defaults(func=train)

    evaluate_parser = sub.add_parser("evaluate", parents=[common])
    evaluate_parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_OUTPUT / "prepared")
    evaluate_parser.add_argument("--training-dir", type=Path, default=DEFAULT_OUTPUT / "training")
    evaluate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "evaluation")
    evaluate_parser.add_argument("--fp-budget", type=float, default=0.425)
    evaluate_parser.set_defaults(func=evaluate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
