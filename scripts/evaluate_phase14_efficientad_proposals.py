#!/usr/bin/env python3
"""Calibration-locked EfficientAD patch-map proposalization for Phase 14."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, evaluate_image_matches
from forestpersons.efficientad_masked import (
    PATCH_SIZE,
    annotations_to_ground_truth,
    patch_mean_scores,
    resize_to_patch_grid,
)
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from scripts.run_efficientad_masked_background import (
    calibrate_quantiles,
    make_model,
    tensor_from_pil,
)


def manifest_samples(root: Path, manifest_path: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    samples = [by_file[str(row["file_name"])] for row in rows]
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError("Manifest contains duplicate images")
    return samples


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    seen = np.zeros_like(mask, dtype=bool)
    components = []
    for y, x in zip(*np.where(mask)):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        cells = []
        while stack:
            current_y, current_x = stack.pop()
            cells.append((current_y, current_x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    next_y, next_x = current_y + dy, current_x + dx
                    if (
                        (dy or dx)
                        and 0 <= next_y < mask.shape[0]
                        and 0 <= next_x < mask.shape[1]
                        and mask[next_y, next_x]
                        and not seen[next_y, next_x]
                    ):
                        seen[next_y, next_x] = True
                        stack.append((next_y, next_x))
        components.append(np.asarray(cells, dtype=np.int32))
    return components


def patch_scores_to_proposals(
    scores: np.ndarray,
    info: Any,
    threshold: float,
    *,
    min_component_patches: int = 1,
    nms_threshold: float = 0.50,
    max_proposals: int = 100,
) -> list[dict[str, Any]]:
    if scores.shape != (info.grid_height, info.grid_width):
        raise ValueError("EfficientAD score grid and resize geometry differ")
    proposals = []
    for cells in connected_components(scores >= threshold):
        if len(cells) < min_component_patches:
            continue
        x1 = int(cells[:, 1].min()) * PATCH_SIZE
        y1 = int(cells[:, 0].min()) * PATCH_SIZE
        x2 = min(info.resized_width, (int(cells[:, 1].max()) + 1) * PATCH_SIZE)
        y2 = min(info.resized_height, (int(cells[:, 0].max()) + 1) * PATCH_SIZE)
        proposals.append(
            {
                "box": [x1 / info.scale_x, y1 / info.scale, x2 / info.scale_x, y2 / info.scale],
                "confidence": float(scores[cells[:, 0], cells[:, 1]].max()),
            }
        )
    kept = []
    for proposal in sorted(proposals, key=lambda row: -row["confidence"])[:max_proposals]:
        if all(box_iou(proposal["box"], other["box"]) < nms_threshold for other in kept):
            kept.append(proposal)
    return kept


def proposal_stats(samples: list[Any], proposals: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    total = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    visibility = {level: {"true_positives": 0, "false_negatives": 0} for level in (20, 40, 70, 100)}
    for sample in samples:
        ground_truth = annotations_to_ground_truth(sample.annotations)
        _, matched_gt, _, stats, _ = evaluate_image_matches(
            ground_truth, proposals.get(int(sample.image_id), []), 0.50
        )
        total["true_positives"] += len(matched_gt)
        total["false_positives"] += int(stats["false_positives"])
        total["false_negatives"] += len(ground_truth) - len(matched_gt)
        for index, target in enumerate(ground_truth):
            level = int(target["visibility_level"])
            visibility[level]["true_positives" if index in matched_gt else "false_negatives"] += 1
    gt_count = total["true_positives"] + total["false_negatives"]
    total["recall"] = total["true_positives"] / max(1, gt_count)
    total["precision"] = total["true_positives"] / max(
        1, total["true_positives"] + total["false_positives"]
    )
    total["false_positives_per_image"] = total["false_positives"] / max(1, len(samples))
    return {
        "overall": total,
        "by_visibility": {
            str(level): {
                **values,
                "recall": values["true_positives"]
                / max(1, values["true_positives"] + values["false_negatives"]),
            }
            for level, values in visibility.items()
        },
    }


def make_proposals(
    samples: list[Any],
    maps: dict[int, np.ndarray],
    threshold: float,
    infos: dict[int, Any] | None = None,
) -> dict[int, list[dict[str, Any]]]:
    result = {}
    for sample in samples:
        if infos is None:
            with Image.open(sample.image_path) as image:
                _, info = resize_to_patch_grid(image.convert("RGB"), short_side=672)
        else:
            info = infos[int(sample.image_id)]
        proposal_info = SimpleNamespace(
            grid_height=info.grid_height,
            grid_width=info.grid_width,
            resized_height=info.resized_height,
            resized_width=info.resized_width,
            scale_x=info.scale_x,
            scale=info.scale_y,
        )
        result[int(sample.image_id)] = patch_scores_to_proposals(
            maps[int(sample.image_id)],
            proposal_info,
            threshold,
            min_component_patches=1,
            nms_threshold=0.50,
            max_proposals=100,
        )
    return result


def select_threshold(
    samples: list[Any], maps: dict[int, np.ndarray], fp_budget: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores = np.concatenate([values.reshape(-1) for values in maps.values()])
    maximum = float(scores.max())
    thresholds = sorted(
        set(float(value) for value in np.quantile(scores, np.linspace(0.80, 0.9999, 81)))
        | {maximum + max(1.0, abs(maximum)) * 1e-6}
    )
    infos = {}
    for sample in samples:
        with Image.open(sample.image_path) as image:
            _, infos[int(sample.image_id)] = resize_to_patch_grid(
                image.convert("RGB"), short_side=672
            )
    rows = []
    for threshold in thresholds:
        stats = proposal_stats(samples, make_proposals(samples, maps, threshold, infos))["overall"]
        rows.append({"threshold": threshold, **stats})
    eligible = [row for row in rows if row["false_positives_per_image"] <= fp_budget]
    if not eligible:
        raise RuntimeError("No EfficientAD proposal threshold satisfies the FP budget")
    selected = max(
        eligible,
        key=lambda row: (
            row["recall"],
            -row["false_positives_per_image"],
            row["threshold"],
        ),
    )
    return selected, rows


@torch.no_grad()
def infer_patch_maps(
    model: torch.nn.Module, samples: list[Any], device: torch.device
) -> tuple[dict[int, np.ndarray], float]:
    maps = {}
    elapsed = 0.0
    model.eval()
    for sample in samples:
        with Image.open(sample.image_path) as image:
            resized, info = resize_to_patch_grid(image.convert("RGB"), short_side=672)
        tensor = tensor_from_pil(resized).unsqueeze(0).to(device)
        started = time.perf_counter()
        prediction = model(tensor, normalize=True)
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed += time.perf_counter() - started
        values = patch_mean_scores(
            prediction.anomaly_map[0, 0].detach().cpu().numpy(), patch_size=PATCH_SIZE
        )
        if values.shape != (info.grid_height, info.grid_width):
            raise RuntimeError("EfficientAD anomaly map and patch geometry differ")
        maps[int(sample.image_id)] = values.astype(np.float32)
    return maps, elapsed


def load_saved_maps(path: Path) -> dict[int, np.ndarray]:
    with np.load(path) as archive:
        return {int(key): archive[key].astype(np.float32) for key in archive.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--source-output-dir", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--saved-evaluation-maps", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--fp-budget", type=float, default=0.425)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    calibration = manifest_samples(args.root, args.calibration_manifest)
    evaluation = manifest_samples(args.root, args.evaluation_manifest)
    if {sample.file_name for sample in calibration} & {sample.file_name for sample in evaluation}:
        raise ValueError("Calibration and evaluation images overlap")

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase14_efficientad_proposalization",
            group=tracking.group or "phase14_alternative_detectors_efficientad",
            tags=(*tracking.tags, "phase14", "efficientad", "proposalization"),
            directory=tracking.directory,
        ),
        config={
            "phase": 14,
            "experiment": "masked-background EfficientAD adaptation proposalization",
            "calibration_images": len(calibration),
            "evaluation_images": len(evaluation),
            "fp_budget": args.fp_budget,
            "threshold_selection": "calibration200 only",
            "proposal_rule": "8-connected patch components; min1; NMS0.50; max100",
            "media_or_artifact_uploads": False,
        },
        job_type="evaluation",
    )
    try:
        device = torch.device(
            args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu"
        )
        model = make_model(args.teacher, device)
        checkpoint = torch.load(
            args.source_output_dir / "efficientad_masked_background.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        crop_manifest = json.loads(
            (args.source_output_dir / "crop_manifest.json").read_text(encoding="utf-8")
        )
        quantiles = calibrate_quantiles(model, crop_manifest["calibration"], 256, device)
        calibration_maps, calibration_seconds = infer_patch_maps(model, calibration, device)
        selected, sweep = select_threshold(calibration, calibration_maps, args.fp_budget)
        evaluation_maps = load_saved_maps(args.saved_evaluation_maps)
        missing = {int(sample.image_id) for sample in evaluation} - set(evaluation_maps)
        if missing:
            raise ValueError(f"Saved EfficientAD maps miss {len(missing)} evaluation images")
        proposals = make_proposals(evaluation, evaluation_maps, float(selected["threshold"]))
        evaluation_stats = proposal_stats(evaluation, proposals)
        ground_truth = [
            EvaluationGroundTruth(
                int(sample.image_id),
                target["annotation_id"],
                target["box"],
                target["visibility_level"],
                target.get("pose"),
            )
            for sample in evaluation
            for target in annotations_to_ground_truth(sample.annotations)
        ]
        predictions = [
            EvaluationPrediction(int(sample.image_id), item["box"], float(item["confidence"]))
            for sample in evaluation
            for item in proposals[int(sample.image_id)]
        ]
        coco = evaluate_coco_style(
            ground_truth, predictions, [int(sample.image_id) for sample in evaluation]
        )
        result = {
            "experiment": "masked-background EfficientAD adaptation proposalization",
            "protocol": {
                "calibration_images": len(calibration),
                "evaluation_images": len(evaluation),
                "threshold_selection": "calibration200 only",
                "fp_budget": args.fp_budget,
                "patch_size": 16,
                "short_side": 672,
                "proposal_rule": "8-connected thresholded patches, NMS0.50, max100",
                "evaluation_maps": "reused saved val600 maps; no val600 inference rerun",
            },
            "quantiles": quantiles,
            "selected_calibration": selected,
            "evaluation": evaluation_stats,
            "coco": {
                "AP": coco["AP"],
                "AP50": coco["AP50"],
                "AP75": coco["AP75"],
                "AR100": coco["AR_by_max_dets"]["100"],
            },
            "calibration_inference_seconds_per_image": calibration_seconds / len(calibration),
            "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory())
            if device.type == "mps"
            else None,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
            "limitations": [
                "Training crops exclude annotations but are not verified person-free.",
                "Connected components are a fixed proposal heuristic, not a learned person detector.",
                "Patch anomaly AP and bounding-box AP are distinct metric families.",
            ],
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "calibration_sweep.json").write_text(
            json.dumps(sweep, indent=2) + "\n", encoding="utf-8"
        )
        tracker.log({"evaluation": result})
        tracker.update_summary({"evaluation": result})
        print(json.dumps(result, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
