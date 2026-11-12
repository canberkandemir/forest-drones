#!/usr/bin/env python3
"""Bounded RGB-coordinate stride-8 CNN+Full-MVR pilot on the labeled subset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3MVRFCOSHead,
    build_fcos_targets,
    decode_fcos_predictions,
    image_to_tensor,
    load_dinov3,
    resize_to_patch_grid,
)
from forestpersons.evaluation import EvaluationPrediction, evaluate_confidence_sweep  # noqa: E402
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays  # noqa: E402
from forestpersons.rgbt_split import grouped_train_calibration_evaluation_split  # noqa: E402
from forestpersons.thermal_highres import ThermalHighResolutionFCOS, load_compatible_fcos_predictors  # noqa: E402
from forestpersons.tiny_object_tiling import object_size_bin, select_scored_candidates  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    DEFAULT_THRESHOLDS, _filter_ignore, _ground_truth, _group, _loss, phash,
)
from scripts.run_rgbtdroneperson_thermal_highres_pilot import _ignore_grid  # noqa: E402
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import _metrics  # noqa: E402


DATA = Path("/Users/canberk/Desktop/LogXY/data/rgbt_dronesperson")
DATASET = DATA / "extracted_20261104"
MVR_CHECKPOINT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/dinov3_mvr/"
    "train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt"
)
OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "rgb_highres_stride8_modality_pilot_20261104"
)
HUMAN = {0: "person", 1: "rider", 2: "crowd"}


def _records() -> list[dict[str, Any]]:
    payload = json.loads((DATA / "sub_train_visible.json").read_text())
    annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in payload["annotations"]:
        annotations[int(row["image_id"])].append(row)
    records = []
    for image in sorted(payload["images"], key=lambda row: row["file_name"]):
        humans, ignored = [], []
        for row in annotations[int(image["id"])]:
            x, y, width, height = map(float, row["bbox"])
            if width <= 0 or height <= 0:
                continue
            item = {
                "annotation_id": int(row["id"]),
                "box": [max(0.0, x), max(0.0, y), min(640.0, x + width), min(512.0, y + height)],
                "source_category": HUMAN.get(int(row["category_id"]), "uncertain"),
            }
            (humans if int(row["category_id"]) in HUMAN else ignored).append(item)
        filename = image["file_name"]
        records.append({
            "uid": f"visible-subtrain:{filename}", "filename": filename,
            "rgb_path": str((DATASET / "train" / "visible" / filename).resolve()),
            "thermal_path": str((DATASET / "train" / "thermal" / filename).resolve()),
            "human_boxes": humans, "ignore_boxes": ignored,
        })
    return records


def _near_duplicate_groups(records: list[dict[str, Any]]) -> list[list[str]]:
    hashes = [(phash(Path(row["rgb_path"])), phash(Path(row["thermal_path"]))) for row in records]
    parent = list(range(len(records)))
    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]; index = parent[index]
        return index
    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left
    for right in range(len(records)):
        for left in range(right):
            distance = (hashes[left][0] ^ hashes[right][0]).bit_count()
            distance += (hashes[left][1] ^ hashes[right][1]).bit_count()
            if distance <= 8:
                union(left, right)
    grouped: dict[int, list[str]] = defaultdict(list)
    for index, row in enumerate(records):
        grouped[find(index)].append(row["uid"])
    return list(grouped.values())


def prepare(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = _records()
    roles = grouped_train_calibration_evaluation_split(
        _near_duplicate_groups(records), train_count=400, calibration_count=100, seed=args.seed
    )
    for image_id, row in enumerate(records, 1):
        row["image_id"] = image_id
    payload = {
        "protocol": "RGB-coordinate modality-specific bounded pilot",
        "seed": args.seed, "records": records, "roles": roles,
        "near_duplicate_rule": "paired RGB+thermal pHash combined Hamming <=8; connected groups never cross roles",
        "scene_disjoint": False,
        "coordinate_frame": "visible/RGB; sub_train_visible annotations only",
        "limitations": "all roles originate from official train subset; no official RGB-coordinate validation labels",
        "mvr_checkpoint": str(MVR_CHECKPOINT.resolve()),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print({role: len(items) for role, items in roles.items()})


def _role(manifest: dict[str, Any], name: str) -> list[dict[str, Any]]:
    by_uid = {row["uid"]: row for row in manifest["records"]}
    return [by_uid[uid] for uid in manifest["roles"][name]]


def _extract(
    record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
    readout: torch.nn.Module, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    with Image.open(record["rgb_path"]) as opened:
        image = opened.convert("RGB")
    resized, info = resize_to_patch_grid(image, 672)
    tensor = image_to_tensor(resized, processor, device)
    # `no_grad` keeps the frozen encoder/readout out of autograd while
    # returning an ordinary tensor that a trainable context projection may
    # safely save for its backward pass. `inference_mode` tensors cannot do so.
    with torch.no_grad():
        output = backbone(pixel_values=tensor, output_hidden_states=True)
        count = info.grid_height * info.grid_width
        layers = []
        for layer in (3, 6, 9):
            value = output.hidden_states[layer][0, -count:].reshape(info.grid_height, info.grid_width, -1)
            layers.append(F.normalize(value.float(), dim=-1))
        final = output.last_hidden_state[0, -count:].reshape(info.grid_height, info.grid_width, -1)
        layers.append(F.normalize(final.float(), dim=-1))
        context = readout(torch.stack(layers))
    return tensor, context, info


def _load_frozen(device: torch.device) -> tuple[Any, torch.nn.Module, torch.nn.Module, Any]:
    processor, backbone = load_dinov3(device)
    payload = torch.load(MVR_CHECKPOINT, map_location="cpu", weights_only=False)
    full = DINOv3MVRFCOSHead(); full.load_state_dict(payload["model_state"], strict=True)
    readout = full.readout.to(device).eval()
    for parameter in readout.parameters(): parameter.requires_grad_(False)
    return processor, backbone, readout, full.fcos


def _predict(model, records, processor, backbone, readout, device, diagnostics=False):
    predictions, rows = [], []
    started = time.perf_counter(); model.eval()
    with torch.inference_mode():
        for record in records:
            image, context, info = _extract(record, processor, backbone, readout, device)
            output = model(image, context)
            decoded = decode_fcos_predictions(*output, info, 0.001, 0.5, 300, stride=8)[:100]
            predictions += [EvaluationPrediction(record["image_id"], item["box"], item["confidence"]) for item in decoded]
            if diagnostics:
                raw = decode_raw_candidate_arrays(*output, info, stride=8)
                boxes, _ = select_scored_candidates(raw, score_floor=0.001, topk=300)
                for gt in record["human_boxes"]:
                    rows.append({
                        "image_id": record["image_id"], "annotation_id": gt["annotation_id"],
                        "size_bin": object_size_bin(gt["box"]),
                        "pre_nms_best_iou": max((box_iou(gt["box"], box.tolist()) for box in boxes), default=0.0),
                    })
    if device.type == "mps": torch.mps.synchronize()
    return _filter_ignore(predictions, records), time.perf_counter() - started, rows


def train(args: argparse.Namespace) -> None:
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text()); train_rows = _role(manifest, "train"); calibration = _role(manifest, "calibration")
    device = torch.device("mps" if torch.backends.mps.is_available() and args.device == "mps" else "cpu")
    processor, backbone, readout, source_fcos = _load_frozen(device)
    torch.manual_seed(args.seed); random.seed(args.seed)
    model = ThermalHighResolutionFCOS(use_mvr_context=True).to(device)
    loading = load_compatible_fcos_predictors(model, source_fcos)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    history = []; started = time.perf_counter(); steps = 0
    for epoch in range(2):
        order = list(range(len(train_rows))); random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True); totals = defaultdict(float); positives = 0
        for position, index in enumerate(order, 1):
            record = train_rows[index]; image, context, info = _extract(record, processor, backbone, readout, device)
            output = model(image, context)
            classification, boxes, center, positive, stats = build_fcos_targets(
                record["human_boxes"], info, stride=8,
                grid_height=output[0].shape[0], grid_width=output[0].shape[1],
            )
            valid = (~_ignore_grid(record["ignore_boxes"], info)) | positive
            targets = tuple(value.to(device) for value in (classification, boxes, center, positive))
            loss, parts = _loss(output, targets, valid.to(device)); (loss / 4).backward()
            for name, value in parts.items(): totals[name] += float(value.detach().cpu())
            positives += stats["positive_cells"]
            if position % 4 == 0 or position == len(order):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(norm): raise FloatingPointError("nonfinite RGB gradients")
                optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1
        history.append({"epoch": epoch + 1, "steps": steps, "positive_cells": positives, **{k:v/len(order) for k,v in totals.items()}})
        print(f"RGB epoch {epoch+1}/2 loss={history[-1]['total']:.5f}", flush=True)
    checkpoint = args.output_dir / "head.pt"
    torch.save({"model_state": model.state_dict(), "seed": args.seed, "history": history}, checkpoint)
    predictions, cal_seconds, _ = _predict(model, calibration, processor, backbone, readout, device)
    sweep = evaluate_confidence_sweep(
        _group(_ground_truth(calibration)), _group(predictions), [row["image_id"] for row in calibration],
        confidence_thresholds=DEFAULT_THRESHOLDS, iou_threshold=0.5, fp_budgets=(0.425,),
    )
    operating = sweep["matched_false_positive_budgets"].get("0.425")
    if operating is None: operating = min(sweep["rows"], key=lambda row: row["false_positives_per_image"])
    summary = {
        "checkpoint": str(checkpoint.resolve()), "history": history,
        "threshold": operating["confidence_threshold"], "calibration_metrics": operating,
        "train_seconds": time.perf_counter()-started, "calibration_seconds": cal_seconds,
        "loading": loading, "steps": steps,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    (args.output_dir/"training_summary.json").write_text(json.dumps(summary, indent=2)+"\n")


def evaluate(args: argparse.Namespace) -> None:
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest=json.loads(args.manifest.read_text()); records=_role(manifest,"evaluation")
    training=json.loads((args.training_dir/"training_summary.json").read_text())
    device=torch.device("mps" if torch.backends.mps.is_available() and args.device=="mps" else "cpu")
    processor,backbone,readout,_=_load_frozen(device)
    model=ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval()
    model.load_state_dict(torch.load(args.training_dir/"head.pt",map_location="cpu",weights_only=False)["model_state"],strict=True)
    predictions,elapsed,diagnostics=_predict(model,records,processor,backbone,readout,device,True)
    metrics=_metrics(records,predictions,float(training["threshold"]))
    metrics.update({
        "pre_nms_iou50":sum(r["pre_nms_best_iou"]>=.5 for r in diagnostics)/len(diagnostics),
        "pre_nms_iou75":sum(r["pre_nms_best_iou"]>=.75 for r in diagnostics)/len(diagnostics),
        "seconds_per_image":elapsed/len(records), "fp_budget_satisfied":metrics["fp_per_image"]<=.425,
    })
    payload={"coordinate_frame":"RGB/visible only","directly_comparable_to_thermal":False,"metrics":metrics,"peak_mps_driver_bytes":int(torch.mps.driver_allocated_memory()) if device.type=="mps" else None}
    (args.output_dir/"metrics.json").write_text(json.dumps(payload,indent=2)+"\n")
    (args.output_dir/"predictions.json").write_text(json.dumps([{"image_id":p.image_id,"bbox_xyxy":p.box,"score":p.confidence} for p in predictions])+"\n")
    with (args.output_dir/"pre_nms.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
    print(json.dumps({"coordinate_frame":payload["coordinate_frame"],"metrics":{k:v for k,v in metrics.items() if k!="matched_annotation_ids"}},indent=2))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("--output",type=Path,default=OUTPUT/"manifest.json");p.add_argument("--seed",type=int,default=20261105);p.set_defaults(func=prepare)
    p=sub.add_parser("train");p.add_argument("--manifest",type=Path,default=OUTPUT/"manifest.json");p.add_argument("--output-dir",type=Path,default=OUTPUT/"training");p.add_argument("--seed",type=int,default=20261105);p.add_argument("--device",choices=("mps","cpu"),default="mps");p.set_defaults(func=train)
    p=sub.add_parser("evaluate");p.add_argument("--manifest",type=Path,default=OUTPUT/"manifest.json");p.add_argument("--training-dir",type=Path,default=OUTPUT/"training");p.add_argument("--output-dir",type=Path,default=OUTPUT/"evaluation");p.add_argument("--device",choices=("mps","cpu"),default="mps");p.set_defaults(func=evaluate)
    args=parser.parse_args();args.func(args)


if __name__=="__main__": main()
