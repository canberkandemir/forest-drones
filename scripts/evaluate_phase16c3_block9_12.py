#!/usr/bin/env python3
"""Calibration-locked evaluation, paired folder bootstrap, FROC, and W&B summary for Phase 16C.3."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, evaluate_image_matches
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    balanced_mvr_branch_dim,
    cache_path_for_file,
    decode_fcos_predictions,
    load_feature_cache,
    load_mvr_feature_cache,
    select_cached_mvr_layers,
)
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.statistical_validation import (
    froc_curve,
    froc_operating_point,
    match_ranked_outcomes,
    paired_folder_samples,
    sha256_file,
    weighted_ap,
)


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))
FROC_BUDGETS = (0.15, 0.25, 0.35, 0.425)


def collect_samples(root: Path, split: str, manifest: Path) -> list[Any]:
    by_id = {
        int(sample.image_id): sample
        for sample in ForestPersonsDataset(root, split=split).samples
    }
    rows = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    samples = []
    for row in rows:
        sample = by_id[int(row["image_id"])]
        if sample.file_name != row["file_name"]:
            raise ValueError(f"Manifest mismatch for image {row['image_id']}")
        samples.append(sample)
    return samples


def validate_checkpoint_parity(checkpoints: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Verify matched training manifest, FCOS initialization, and trainable parameter count."""
    if not checkpoints:
        raise ValueError("At least one checkpoint is required")
    fcos_hashes = {label: ckpt.get("fcos_initial_sha256") for label, ckpt in checkpoints}
    manifest_hashes = {label: ckpt.get("manifest_sha256") for label, ckpt in checkpoints}
    param_counts = {
        label: int((ckpt.get("parameter_counts") or {}).get("trainable", -1))
        for label, ckpt in checkpoints
    }
    epochs = {label: int(ckpt.get("completed_epoch", -1)) for label, ckpt in checkpoints}
    if len(set(fcos_hashes.values())) != 1 or None in fcos_hashes.values():
        raise ValueError(f"Mismatched or missing fcos_initial_sha256 across arms: {fcos_hashes}")
    if len(set(manifest_hashes.values())) != 1 or None in manifest_hashes.values():
        raise ValueError(f"Mismatched or missing manifest_sha256 across arms: {manifest_hashes}")
    if len(set(param_counts.values())) != 1 or -1 in param_counts.values():
        raise ValueError(f"Trainable parameter count is not capacity-matched: {param_counts}")
    if len(set(epochs.values())) != 1:
        raise ValueError(f"Completed epochs differ across arms: {epochs}")
    return {
        "fcos_initial_sha256": next(iter(fcos_hashes.values())),
        "manifest_sha256": next(iter(manifest_hashes.values())),
        "trainable_parameters": next(iter(param_counts.values())),
        "completed_epoch": next(iter(epochs.values())),
    }


def compute_coverage(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    iou_threshold: float,
) -> dict[str, Any]:
    by_image: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for pred in predictions:
        by_image[pred.image_id].append(pred)
    covered = 0
    best_ious: list[float] = []
    for target in ground_truth:
        value = max(
            (box_iou(target.box, pred.box) for pred in by_image[target.image_id]),
            default=0.0,
        )
        best_ious.append(value)
        covered += int(value >= iou_threshold)
    return {
        "ground_truth": len(ground_truth),
        "covered": covered,
        "fraction": covered / len(ground_truth) if ground_truth else 0.0,
        "median_best_iou": statistics.median(best_ious) if best_ious else 0.0,
    }


def compute_size_recall(
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    threshold: float,
) -> dict[str, Any]:
    groups: dict[str, list[EvaluationGroundTruth]] = {"small": [], "medium": [], "large": []}
    for target in ground_truth:
        width = max(0.0, float(target.box[2]) - float(target.box[0]))
        height = max(0.0, float(target.box[3]) - float(target.box[1]))
        area = width * height
        key = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
        groups[key].append(target)
    selected = [pred for pred in predictions if pred.confidence >= threshold]
    return {
        name: {
            "ground_truth": len(targets),
            "recall": compute_coverage(targets, selected, 0.50)["fraction"] if targets else 0.0,
        }
        for name, targets in groups.items()
    }


def predict_cached_arm(
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    samples: list[Any],
    final_cache: Path,
    mvr_cache: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[EvaluationPrediction], list[EvaluationPrediction]]:
    layers = tuple(int(value) for value in checkpoint.get("mvr_layers", (3, 6, 9, 12)))
    branch_dim = int(checkpoint.get("mvr_branch_dim") or balanced_mvr_branch_dim(len(layers)))
    model = DINOv3MVRFCOSHead(layer_count=len(layers), branch_dim=branch_dim).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    post: list[EvaluationPrediction] = []
    raw: list[EvaluationPrediction] = []
    seconds = 0.0
    peak = 0
    with torch.inference_mode():
        for sample in samples:
            final, info = load_feature_cache(cache_path_for_file(final_cache, sample.file_name))
            intermediate, mvr_info, cached_layers = load_mvr_feature_cache(
                cache_path_for_file(mvr_cache, sample.file_name)
            )
            if info != mvr_info:
                raise ValueError(f"Cache geometry mismatch for {sample.file_name}")
            features = select_cached_mvr_layers(intermediate, final, cached_layers, layers).to(device)
            started = time.perf_counter()
            logits, boxes, centers = model(features)
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            seconds += time.perf_counter() - started
            post_decoded = decode_fcos_predictions(
                logits.cpu(), boxes.cpu(), centers.cpu(), info,
                conf_threshold=0.001, nms_threshold=0.50, topk=300,
            )
            raw_decoded = decode_fcos_predictions(
                logits.cpu(), boxes.cpu(), centers.cpu(), info,
                conf_threshold=0.001, nms_threshold=1.00, topk=300,
            )
            for destination, decoded in ((post, post_decoded), (raw, raw_decoded)):
                destination.extend(
                    EvaluationPrediction(
                        image_id=int(sample.image_id),
                        box=list(item["box"]),
                        confidence=float(item["confidence"]),
                    )
                    for item in decoded
                )
    return (
        {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "layers": list(layers),
            "branch_dim": branch_dim,
            "parameter_counts": checkpoint.get("parameter_counts"),
            "training_seconds": checkpoint.get("runtime_seconds"),
            "training_peak_mps_bytes": checkpoint.get("peak_mps_driver_bytes"),
            "training_wandb_run_id": checkpoint.get("wandb_run_id"),
            "head_seconds_per_image": seconds / len(samples),
            "evaluation_peak_memory_bytes": peak,
        },
        post,
        raw,
    )


def operating_point_matches(
    samples: list[Any],
    predictions: list[EvaluationPrediction],
    threshold: float,
) -> tuple[set[tuple[int, int | str | None]], dict[str, int]]:
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        if pred.confidence >= threshold:
            by_image[int(pred.image_id)].append(
                {"box": list(pred.box), "confidence": float(pred.confidence)}
            )
    matched_keys: set[tuple[int, int | str | None]] = set()
    duplicates = localization = background = 0
    for sample in samples:
        image_id = int(sample.image_id)
        gt = annotations_to_eval_ground_truth(image_id, sample.annotations)
        gt_rows = [{"box": row.box, "visibility_level": row.visibility_level} for row in gt]
        pred_rows = sorted(by_image.get(image_id, []), key=lambda row: row["confidence"], reverse=True)
        matches, _, matched_pred_indices, _, _ = evaluate_image_matches(gt_rows, pred_rows, 0.50)
        for match in matches:
            target = gt[match["gt_index"]]
            matched_keys.add((image_id, target.annotation_id))
        for idx, pred_row in enumerate(pred_rows):
            if idx in matched_pred_indices:
                continue
            best_iou = max((box_iou(pred_row["box"], target.box) for target in gt), default=0.0)
            if best_iou >= 0.50:
                duplicates += 1
            elif best_iou >= 0.10:
                localization += 1
            else:
                background += 1
    return matched_keys, {
        "duplicate": duplicates,
        "localization": localization,
        "background": background,
    }


def compute_paired_overlap(
    matched_by_arm: dict[str, set[tuple[int, int | str | None]]],
    pairs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    rows = []
    for arm_a, arm_b in pairs:
        set_a = matched_by_arm[arm_a]
        set_b = matched_by_arm[arm_b]
        rows.append(
            {
                "comparison": f"{arm_a}_vs_{arm_b}",
                "arm_a": arm_a,
                "arm_b": arm_b,
                "both": len(set_a & set_b),
                "arm_a_only": len(set_a - set_b),
                "arm_b_only": len(set_b - set_a),
                "net_gain_a_minus_b": len(set_a) - len(set_b),
                "arm_a_total": len(set_a),
                "arm_b_total": len(set_b),
            }
        )
    return rows


def compute_paired_folder_bootstrap(
    samples: list[Any],
    gt_by_image: dict[int, list[EvaluationGroundTruth]],
    preds_by_arm: dict[str, dict[int, list[EvaluationPrediction]]],
    thresholds_by_arm: dict[str, float],
    pairs: list[tuple[str, str]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    folders = sorted({Path(sample.file_name).parent.as_posix() for sample in samples})
    folder_to_idx = {name: idx for idx, name in enumerate(folders)}
    image_ids = [int(sample.image_id) for sample in samples]
    image_folder = {
        int(sample.image_id): folder_to_idx[Path(sample.file_name).parent.as_posix()]
        for sample in samples
    }
    images_by_folder = np.zeros(len(folders), dtype=np.float64)
    gt_by_folder = np.zeros(len(folders), dtype=np.float64)
    for sample in samples:
        fidx = image_folder[int(sample.image_id)]
        images_by_folder[fidx] += 1.0
        gt_by_folder[fidx] += len(gt_by_image[int(sample.image_id)])

    outcomes50: dict[str, list[Any]] = {}
    outcomes75: dict[str, list[Any]] = {}
    tp_by_folder: dict[str, np.ndarray] = {}
    fp_by_folder: dict[str, np.ndarray] = {}
    for arm, pred_map in preds_by_arm.items():
        outcomes50[arm] = match_ranked_outcomes(gt_by_image, pred_map, image_ids, image_folder, 0.50, 100)
        outcomes75[arm] = match_ranked_outcomes(gt_by_image, pred_map, image_ids, image_folder, 0.75, 100)
        tp_arr = np.zeros(len(folders), dtype=np.float64)
        fp_arr = np.zeros(len(folders), dtype=np.float64)
        thr = thresholds_by_arm[arm]
        for sample in samples:
            iid = int(sample.image_id)
            fidx = image_folder[iid]
            gt_rows = [{"box": r.box, "visibility_level": r.visibility_level} for r in gt_by_image[iid]]
            pred_rows = sorted(
                [{"box": p.box, "confidence": p.confidence} for p in pred_map.get(iid, []) if p.confidence >= thr],
                key=lambda r: r["confidence"],
                reverse=True,
            )
            matches, _, matched_p, _, _ = evaluate_image_matches(gt_rows, pred_rows, 0.50)
            tp_arr[fidx] += len(matches)
            fp_arr[fidx] += len(pred_rows) - len(matched_p)
        tp_by_folder[arm] = tp_arr
        fp_by_folder[arm] = fp_arr

    draws = paired_folder_samples(len(folders), resamples, seed)
    ap50_samples: dict[str, np.ndarray] = {arm: np.zeros(resamples) for arm in preds_by_arm}
    ap75_samples: dict[str, np.ndarray] = {arm: np.zeros(resamples) for arm in preds_by_arm}
    recall_samples: dict[str, np.ndarray] = {arm: np.zeros(resamples) for arm in preds_by_arm}
    fp_samples: dict[str, np.ndarray] = {arm: np.zeros(resamples) for arm in preds_by_arm}

    for idx in range(resamples):
        mult = draws[idx]
        total_gt = float(np.dot(mult, gt_by_folder))
        total_imgs = float(np.dot(mult, images_by_folder))
        for arm in preds_by_arm:
            ap50_samples[arm][idx], _ = weighted_ap(outcomes50[arm], mult, gt_by_folder)
            ap75_samples[arm][idx], _ = weighted_ap(outcomes75[arm], mult, gt_by_folder)
            recall_samples[arm][idx] = float(np.dot(mult, tp_by_folder[arm])) / total_gt if total_gt else 0.0
            fp_samples[arm][idx] = float(np.dot(mult, fp_by_folder[arm])) / total_imgs if total_imgs else 0.0

    ones = np.ones(len(folders), dtype=np.float64)
    total_gt_obs = float(gt_by_folder.sum())
    total_imgs_obs = float(images_by_folder.sum())

    def summarize(obs: float, arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {"point": float(obs), "ci95_low": float(lo), "ci95_high": float(hi)}

    arm_intervals = {}
    for arm in preds_by_arm:
        obs_ap50, _ = weighted_ap(outcomes50[arm], ones, gt_by_folder)
        obs_ap75, _ = weighted_ap(outcomes75[arm], ones, gt_by_folder)
        obs_rec = float(tp_by_folder[arm].sum()) / total_gt_obs if total_gt_obs else 0.0
        obs_fp = float(fp_by_folder[arm].sum()) / total_imgs_obs if total_imgs_obs else 0.0
        arm_intervals[arm] = {
            "AP50_weighted": summarize(obs_ap50, ap50_samples[arm]),
            "AP75_weighted": summarize(obs_ap75, ap75_samples[arm]),
            "locked_recall": summarize(obs_rec, recall_samples[arm]),
            "locked_fp_per_image": summarize(obs_fp, fp_samples[arm]),
        }

    paired_diffs = []
    for arm_a, arm_b in pairs:
        obs_ap50_a, _ = weighted_ap(outcomes50[arm_a], ones, gt_by_folder)
        obs_ap50_b, _ = weighted_ap(outcomes50[arm_b], ones, gt_by_folder)
        obs_ap75_a, _ = weighted_ap(outcomes75[arm_a], ones, gt_by_folder)
        obs_ap75_b, _ = weighted_ap(outcomes75[arm_b], ones, gt_by_folder)
        obs_rec_a = float(tp_by_folder[arm_a].sum()) / total_gt_obs if total_gt_obs else 0.0
        obs_rec_b = float(tp_by_folder[arm_b].sum()) / total_gt_obs if total_gt_obs else 0.0
        obs_fp_a = float(fp_by_folder[arm_a].sum()) / total_imgs_obs if total_imgs_obs else 0.0
        obs_fp_b = float(fp_by_folder[arm_b].sum()) / total_imgs_obs if total_imgs_obs else 0.0
        paired_diffs.append(
            {
                "comparison": f"{arm_a}_minus_{arm_b}",
                "arm_a": arm_a,
                "arm_b": arm_b,
                "delta_AP50": summarize(obs_ap50_a - obs_ap50_b, ap50_samples[arm_a] - ap50_samples[arm_b]),
                "delta_AP75": summarize(obs_ap75_a - obs_ap75_b, ap75_samples[arm_a] - ap75_samples[arm_b]),
                "delta_recall": summarize(obs_rec_a - obs_rec_b, recall_samples[arm_a] - recall_samples[arm_b]),
                "delta_fp_per_image": summarize(obs_fp_a - obs_fp_b, fp_samples[arm_a] - fp_samples[arm_b]),
            }
        )

    return {
        "folders": len(folders),
        "resamples": resamples,
        "seed": seed,
        "arm_intervals": arm_intervals,
        "paired_differences": paired_diffs,
    }


def make_charts(
    results: list[dict[str, Any]],
    froc_curves: dict[str, dict[float, list[dict[str, Any]]]],
    paired_overlap: list[dict[str, Any]],
    output_dir: Path,
) -> list[str]:
    colors = {"block9": "#2E86AB", "blocks9_12": "#0F766E", "full_mvr": "#7C3AED"}
    labels = [row["label"] for row in results]
    bar_colors = [colors.get(lbl, "#4B5563") for lbl in labels]
    saved: list[str] = []

    # 1. Core metrics comparison
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(labels))
    w = 0.25
    axes[0].bar(x - w, [r["AP"] for r in results], width=w, label="AP", color="#0F766E")
    axes[0].bar(x, [r["AP75"] for r in results], width=w, label="AP75", color="#2563EB")
    axes[0].bar(x + w, [r["AR100"] for r in results], width=w, label="AR@100", color="#9333EA")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, max(0.5, max(r["AR100"] for r in results) + 0.08))
    axes[0].set_title("Ranked Detection Quality (val600)")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w, [r["recall"] for r in results], width=w, label="Recall", color="#059669")
    axes[1].bar(x, [r["R20"] for r in results], width=w, label="R20", color="#D97706")
    axes[1].bar(x + w, [r["R40"] for r in results], width=w, label="R40", color="#0284C7")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Operating & Visibility Recall")
    axes[1].legend(fontsize=8)

    axes[2].bar(x, [r["false_positives_per_image"] for r in results], width=0.5, color=bar_colors)
    axes[2].axhline(0.425, color="#DC2626", ls="--", lw=1.2, label="Target 0.425")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylim(0, max(0.55, max(r["false_positives_per_image"] for r in results) + 0.08))
    axes[2].set_title("Transferred FP/image")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    p1 = output_dir / "metrics_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Descriptive FROC curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, iou in zip(axes, (0.50, 0.75)):
        for lbl in labels:
            pts = froc_curves[lbl][iou]
            xs = [pt["fp_per_image"] for pt in pts]
            ys = [pt["recall"] for pt in pts]
            ax.step(xs, ys, where="post", label=lbl, color=colors.get(lbl, "#374151"), lw=1.8)
        ax.axvline(0.425, color="#DC2626", ls="--", lw=1.1, label="0.425 budget")
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("FP / image")
        ax.set_ylabel("Recall")
        ax.set_title(f"Descriptive FROC (IoU ≥ {iou:.2f})")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = output_dir / "froc_comparison.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(str(p2))

    # 3. IoU75 coverage pipeline & latency
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(x - w, [r["raw_top300_iou75"]["fraction"] for r in results], width=w, label="Raw top-300", color="#3B82F6")
    axes[0].bar(x, [r["post_nms_iou75"]["fraction"] for r in results], width=w, label="Post-NMS", color="#10B981")
    axes[0].bar(x + w, [r["operating_iou75"]["fraction"] for r in results], width=w, label="Operating", color="#F59E0B")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_ylabel("GT fraction covered (IoU ≥ 0.75)")
    axes[0].set_title("High-IoU Candidate Coverage")
    axes[0].legend(fontsize=8)

    comp_labels = [row["comparison"].replace("_vs_", "\nvs\n") for row in paired_overlap]
    cx = np.arange(len(comp_labels))
    axes[1].bar(cx - 0.18, [r["arm_a_only"] for r in paired_overlap], width=0.35, label="Left-only GT", color="#0F766E")
    axes[1].bar(cx + 0.18, [r["arm_b_only"] for r in paired_overlap], width=0.35, label="Right-only GT", color="#7C3AED")
    axes[1].set_xticks(cx, comp_labels, fontsize=8)
    axes[1].set_ylabel("Exclusive matched GT count")
    axes[1].set_title("Paired Operating-Point Exclusive GT")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = output_dir / "coverage_and_overlap.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-split", default="val")
    parser.add_argument("--evaluation-split", default="val")
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--calibration-final-cache", type=Path, required=True)
    parser.add_argument("--calibration-mvr-cache", type=Path, required=True)
    parser.add_argument("--evaluation-final-cache", type=Path, required=True)
    parser.add_argument("--evaluation-mvr-cache", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, help="LABEL=CHECKPOINT")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261210)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {args.output_dir}")

    device = select_device(args.device)
    arm_specs: list[tuple[str, Path]] = []
    loaded_checkpoints: list[tuple[str, dict[str, Any]]] = []
    for item in args.arm:
        label, raw_path = item.split("=", 1)
        ckpt_path = Path(raw_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arm_specs.append((label, ckpt_path))
        loaded_checkpoints.append((label, ckpt))

    parity = validate_checkpoint_parity(loaded_checkpoints)
    calibration = collect_samples(args.root, args.calibration_split, args.calibration_manifest)
    evaluation = collect_samples(args.root, args.evaluation_split, args.evaluation_manifest)
    if {row.file_name for row in calibration} & {row.file_name for row in evaluation}:
        raise ValueError("Calibration and evaluation manifests overlap")

    cal_sha = sha256_file(args.calibration_manifest)
    eval_sha = sha256_file(args.evaluation_manifest)

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase16c3_block9_12_clean_b400_eval",
            group=tracking.group or "phase16c3_block9_12_fusion",
            tags=(*tracking.tags, "phase16c3", "block9_12", "clean_b400", "evaluation"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="phase16c3_block9_12_fusion",
        ),
        config={
            "phase": "16C.3",
            "arms": [label for label, _ in arm_specs],
            "parity": parity,
            "calibration_manifest_sha256": cal_sha,
            "evaluation_manifest_sha256": eval_sha,
            "fp_budget": args.fp_budget,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.bootstrap_seed,
            "device": str(device),
        },
        job_type="evaluation",
    )

    args.output_dir.mkdir(parents=True)
    cal_gt = [
        target
        for sample in calibration
        for target in annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
    ]
    cal_ids = [int(sample.image_id) for sample in calibration]
    cal_gt_map: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in cal_gt:
        cal_gt_map[int(row.image_id)].append(row)

    eval_gt = [
        target
        for sample in evaluation
        for target in annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
    ]
    eval_ids = [int(sample.image_id) for sample in evaluation]
    eval_gt_map: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in eval_gt:
        eval_gt_map[int(row.image_id)].append(row)

    # Folder maps for FROC curves
    eval_folders = sorted({Path(sample.file_name).parent.as_posix() for sample in evaluation})
    folder_idx_map = {name: idx for idx, name in enumerate(eval_folders)}
    image_folder_map = {
        int(sample.image_id): folder_idx_map[Path(sample.file_name).parent.as_posix()]
        for sample in evaluation
    }
    images_by_folder = np.zeros(len(eval_folders), dtype=np.float64)
    gt_by_folder = np.zeros(len(eval_folders), dtype=np.float64)
    vis_gt_by_folder: dict[int, np.ndarray] = {v: np.zeros(len(eval_folders), dtype=np.float64) for v in (20, 40, 70, 100)}
    for sample in evaluation:
        fidx = image_folder_map[int(sample.image_id)]
        images_by_folder[fidx] += 1.0
        for row in eval_gt_map[int(sample.image_id)]:
            gt_by_folder[fidx] += 1.0
            if row.visibility_level in vis_gt_by_folder:
                vis_gt_by_folder[row.visibility_level][fidx] += 1.0
    ones_folders = np.ones(len(eval_folders), dtype=np.float64)

    results: list[dict[str, Any]] = []
    froc_rows: list[dict[str, Any]] = []
    froc_curves: dict[str, dict[float, list[dict[str, Any]]]] = {}
    preds_by_arm: dict[str, dict[int, list[EvaluationPrediction]]] = {}
    thresholds_by_arm: dict[str, float] = {}
    matched_by_arm: dict[str, set[tuple[int, int | str | None]]] = {}

    for (label, ckpt_path), (_, ckpt) in zip(arm_specs, loaded_checkpoints, strict=True):
        _, cal_preds, _ = predict_cached_arm(
            ckpt_path, ckpt, calibration, args.calibration_final_cache, args.calibration_mvr_cache, device
        )
        cal_pred_map: dict[int, list[EvaluationPrediction]] = defaultdict(list)
        for row in cal_preds:
            cal_pred_map[int(row.image_id)].append(row)
        sweep = evaluate_confidence_sweep(
            cal_gt_map, cal_pred_map, cal_ids, THRESHOLDS, 0.50, (args.fp_budget,)
        )
        selected = sweep["matched_false_positive_budgets"][str(args.fp_budget)]
        if selected is None:
            raise RuntimeError(f"No calibration threshold meets FP/image <= {args.fp_budget} for {label}")
        threshold = float(selected["confidence_threshold"])
        thresholds_by_arm[label] = threshold

        provenance, eval_preds, raw_preds = predict_cached_arm(
            ckpt_path, ckpt, evaluation, args.evaluation_final_cache, args.evaluation_mvr_cache, device
        )
        eval_pred_map: dict[int, list[EvaluationPrediction]] = defaultdict(list)
        for row in eval_preds:
            eval_pred_map[int(row.image_id)].append(row)
        preds_by_arm[label] = eval_pred_map

        coco = evaluate_coco_style(eval_gt, eval_preds, eval_ids)
        operating = evaluate_custom_metrics(eval_gt_map, eval_pred_map, eval_ids, threshold, 0.50)
        selected_preds = [row for row in eval_preds if row.confidence >= threshold]
        matched_keys, fp_breakdown = operating_point_matches(evaluation, eval_preds, threshold)
        matched_by_arm[label] = matched_keys

        tp = int(operating["overall"]["true_positives"])
        fp = int(operating["overall"]["false_positives"])
        fn = int(operating["overall"]["false_negatives"])
        precision = float(operating["overall"]["precision"])
        recall = float(operating["overall"]["recall"])
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        row_result = {
            "label": label,
            **provenance,
            "images": len(eval_ids),
            "ground_truth": len(eval_gt),
            "AP": float(coco["AP"]),
            "AP50": float(coco["AP50"]),
            "AP75": float(coco["AP75"]),
            "AR100": float(coco["AR_by_max_dets"]["100"]),
            "confidence_threshold": threshold,
            "calibration_fp_per_image": float(selected["false_positives_per_image"]),
            "calibration_recall": float(selected["overall"]["recall"]),
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "R20": float(operating["by_visibility"].get("20", {}).get("recall", 0.0)),
            "R40": float(operating["by_visibility"].get("40", {}).get("recall", 0.0)),
            "R70": float(operating["by_visibility"].get("70", {}).get("recall", 0.0)),
            "R100": float(operating["by_visibility"].get("100", {}).get("recall", 0.0)),
            "visibility_denominators": {
                key: int(value.get("ground_truth", 0))
                for key, value in operating["by_visibility"].items()
            },
            "false_positives_per_image": float(operating["false_positives_per_image"]),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "fp_breakdown": fp_breakdown,
            "size_recall": compute_size_recall(eval_gt, eval_preds, threshold),
            "raw_top300_iou50": compute_coverage(eval_gt, raw_preds, 0.50),
            "raw_top300_iou75": compute_coverage(eval_gt, raw_preds, 0.75),
            "post_nms_iou50": compute_coverage(eval_gt, eval_preds, 0.50),
            "post_nms_iou75": compute_coverage(eval_gt, eval_preds, 0.75),
            "operating_iou75": compute_coverage(eval_gt, selected_preds, 0.75),
        }
        results.append(row_result)
        (args.output_dir / f"{label}_predictions.json").write_text(
            json.dumps(predictions_to_coco_results(eval_preds), indent=2) + "\n",
            encoding="utf-8",
        )
        tracker.log({f"evaluation/{label}": row_result})

        froc_curves[label] = {}
        for iou in (0.50, 0.75):
            outcomes = match_ranked_outcomes(eval_gt_map, eval_pred_map, eval_ids, image_folder_map, iou, 100)
            froc_curves[label][iou] = froc_curve(outcomes, ones_folders, images_by_folder, gt_by_folder, vis_gt_by_folder)
            for budget in FROC_BUDGETS:
                point = froc_operating_point(
                    outcomes, ones_folders, images_by_folder, gt_by_folder, vis_gt_by_folder, budget
                )
                froc_rows.append(
                    {
                        "label": label,
                        "iou": iou,
                        "fp_budget": budget,
                        "recall": point["recall"] if point else None,
                        "actual_fp_per_image": point["fp_per_image"] if point else None,
                        "R20": point["visibility_recall"].get("20") if point else None,
                        "R40": point["visibility_recall"].get("40") if point else None,
                    }
                )

    arm_labels = [label for label, _ in arm_specs]
    pairs: list[tuple[str, str]] = []
    if "blocks9_12" in arm_labels and "block9" in arm_labels:
        pairs.append(("blocks9_12", "block9"))
    if "blocks9_12" in arm_labels and "full_mvr" in arm_labels:
        pairs.append(("blocks9_12", "full_mvr"))
    if "block9" in arm_labels and "full_mvr" in arm_labels:
        pairs.append(("block9", "full_mvr"))
    if not pairs and len(arm_labels) >= 2:
        pairs.append((arm_labels[0], arm_labels[1]))

    paired_overlap = compute_paired_overlap(matched_by_arm, pairs)
    bootstrap = compute_paired_folder_bootstrap(
        evaluation,
        eval_gt_map,
        preds_by_arm,
        thresholds_by_arm,
        pairs,
        resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    charts = make_charts(results, froc_curves, paired_overlap, args.output_dir)

    # Log native W&B tables and charts (aggregate scalars only)
    bench_cols = [
        "label", "layers", "AP", "AP50", "AP75", "AR100", "precision", "recall", "F1",
        "R20", "R40", "R70", "R100", "false_positives_per_image", "confidence_threshold",
        "calibration_fp_per_image", "head_latency_ms", "trainable_parameters",
        "training_seconds", "training_peak_mps_bytes",
    ]
    bench_rows = [
        [
            r["label"],
            "+".join(map(str, r["layers"])),
            r["AP"],
            r["AP50"],
            r["AP75"],
            r["AR100"],
            r["precision"],
            r["recall"],
            r["F1"],
            r["R20"],
            r["R40"],
            r["R70"],
            r["R100"],
            r["false_positives_per_image"],
            r["confidence_threshold"],
            r["calibration_fp_per_image"],
            r["head_seconds_per_image"] * 1000.0,
            int(r["parameter_counts"]["trainable"]),
            r["training_seconds"],
            r["training_peak_mps_bytes"],
        ]
        for r in results
    ]
    bench_table = tracker.log_table("phase16c3_block9_12_benchmark", columns=bench_cols, rows=bench_rows)
    for col, title in (
        ("AP", "Phase 16C.3 AP by representation"),
        ("AP75", "Phase 16C.3 AP75 by representation"),
        ("recall", "Phase 16C.3 Locked Recall by representation"),
        ("R20", "Phase 16C.3 R20 by representation"),
        ("false_positives_per_image", "Phase 16C.3 FP/image by representation"),
        ("head_latency_ms", "Phase 16C.3 Cached head latency (ms/image)"),
    ):
        tracker.log_native_bar(f"phase16c3_{col.lower()}", bench_table, label="label", value=col, title=title)

    cov_cols = ("label", "raw_iou50", "raw_iou75", "post_nms_iou50", "post_nms_iou75", "operating_iou75")
    cov_rows = [
        (
            r["label"],
            r["raw_top300_iou50"]["fraction"],
            r["raw_top300_iou75"]["fraction"],
            r["post_nms_iou50"]["fraction"],
            r["post_nms_iou75"]["fraction"],
            r["operating_iou75"]["fraction"],
        )
        for r in results
    ]
    cov_table = tracker.log_table("phase16c3_localization_coverage", columns=cov_cols, rows=cov_rows)
    tracker.log_native_bar("phase16c3_post_nms_iou75", cov_table, label="label", value="post_nms_iou75", title="Phase 16C.3 Post-NMS IoU>=0.75 coverage")

    tracker.log_table(
        "phase16c3_froc",
        columns=("label", "iou", "fp_budget", "recall", "actual_fp_per_image", "R20", "R40"),
        rows=[
            (r["label"], r["iou"], r["fp_budget"], r["recall"], r["actual_fp_per_image"], r["R20"], r["R40"])
            for r in froc_rows
        ],
    )
    tracker.log_table(
        "phase16c3_paired_differences",
        columns=(
            "comparison",
            "delta_AP75",
            "delta_AP75_ci95_low",
            "delta_AP75_ci95_high",
            "delta_recall",
            "delta_recall_ci95_low",
            "delta_recall_ci95_high",
            "delta_fp_per_image",
        ),
        rows=[
            (
                d["comparison"],
                d["delta_AP75"]["point"],
                d["delta_AP75"]["ci95_low"],
                d["delta_AP75"]["ci95_high"],
                d["delta_recall"]["point"],
                d["delta_recall"]["ci95_low"],
                d["delta_recall"]["ci95_high"],
                d["delta_fp_per_image"]["point"],
            )
            for d in bootstrap["paired_differences"]
        ],
    )

    tracker.update_summary(
        {
            "arms": len(results),
            "best_AP": max(r["AP"] for r in results),
            "best_AP75": max(r["AP75"] for r in results),
            "best_recall": max(r["recall"] for r in results),
            "trainable_parameters": parity["trainable_parameters"],
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    aggregate = {
        "phase": "16C.3",
        "parity": parity,
        "calibration_manifest_sha256": cal_sha,
        "evaluation_manifest_sha256": eval_sha,
        "fp_budget": args.fp_budget,
        "wandb": wandb_meta,
        "metrics": results,
        "froc": froc_rows,
        "paired_overlap": paired_overlap,
        "paired_folder_bootstrap": bootstrap,
        "charts": charts,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(bench_cols)
        writer.writerows(bench_rows)

    print(json.dumps({"wandb": wandb_meta, "metrics": [{k: r[k] for k in ("label", "layers", "AP", "AP75", "AR100", "recall", "R20", "R40", "false_positives_per_image", "confidence_threshold")} for r in results], "paired_overlap": paired_overlap}, indent=2))


if __name__ == "__main__":
    main()
