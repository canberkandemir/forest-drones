#!/usr/bin/env python3
"""Phase 16C.6: Causal box-mask vs thermal pseudo-mask DinoUNetInspired experiment on ForestPersonsIR."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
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

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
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
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import (
    BinarySegmentationLoss,
    load_dino_unet_inspired,
    load_coco_split,
    mask_probabilities_to_detections,
    verify_split_sequences,
)
from forestpersons.segmentation.thermal_pseudo_masks import build_thermal_box_or_pseudo_mask


MASK_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
SCORE_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


class ThermalMaskDataset(Dataset[dict[str, Any]]):
    """ForestPersonsIR dataset yielding RGB-replicated thermal images and box/pseudo masks."""

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        *,
        mask_mode: str,
        image_size: tuple[int, int] = (256, 320),
        training: bool = False,
        seed: int = 20261210,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.mask_mode = mask_mode
        self.image_size = tuple(map(int, image_size))
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        data = load_coco_split(self.dataset_root, split)
        self.images = sorted(data["images"], key=lambda item: int(item["id"]))
        self.annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in data["annotations"]:
            if float(ann["bbox"][2]) > 0 and float(ann["bbox"][3]) > 0:
                self.annotations[int(ann["image_id"])].append(ann)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.images[index]
        iid = int(rec["id"])
        with Image.open(self.dataset_root / "images" / rec["file_name"]) as img:
            gray = img.convert("L")
            source_size = gray.size
            resized = gray.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
        gray_np = np.asarray(resized, dtype=np.float32) / 255.0
        mask_np, stats = build_thermal_box_or_pseudo_mask(
            gray_np, self.annotations[iid], source_size, mode=self.mask_mode
        )
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        if self.training and rng.random() < 0.5:
            gray_np = np.ascontiguousarray(gray_np[:, ::-1])
            mask_np = np.ascontiguousarray(mask_np[:, ::-1])
        rgb_np = np.stack([gray_np, gray_np, gray_np], axis=0)
        return {
            "image": torch.from_numpy(rgb_np),
            "mask": torch.from_numpy(mask_np).unsqueeze(0),
            "image_id": iid,
            "file_name": str(rec["file_name"]),
            "source_width": int(source_size[0]),
            "source_height": int(source_size[1]),
            "fill_ratio": float(stats["fill_ratio"]),
            "fallbacks": float(stats["fallbacks"]),
            "boxes": float(stats["boxes"]),
        }


def state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_eval_gt(dataset_root: Path, split: str) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], list[EvaluationGroundTruth]]:
    data = load_coco_split(dataset_root, split)
    ids = [int(img["id"]) for img in sorted(data["images"], key=lambda r: int(r["id"]))]
    gt_map: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for ann in data["annotations"]:
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        vis = ann.get("visibility_level")
        if vis is None and isinstance(ann.get("attributes"), dict):
            vis = ann["attributes"].get("visibility")
        gt_map[int(ann["image_id"])].append(
            EvaluationGroundTruth(
                int(ann["image_id"]),
                int(ann["id"]),
                [x, y, x + w, y + h],
                int(vis) if vis is not None else None,
            )
        )
    flat = [g for iid in ids for g in gt_map[iid]]
    return ids, gt_map, flat


def infer_prob_maps(
    model: torch.nn.Module,
    dataset: ThermalMaskDataset,
    device: torch.device,
) -> tuple[list[dict[str, Any]], float, int]:
    model.eval()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    outputs: list[dict[str, Any]] = []
    elapsed = 0.0
    peak = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            t0 = time.perf_counter()
            probs = torch.sigmoid(model(images)).squeeze(1).cpu().numpy()
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            elapsed += time.perf_counter() - t0
            for idx in range(probs.shape[0]):
                outputs.append(
                    {
                        "image_id": int(batch["image_id"][idx]),
                        "source_size": (int(batch["source_width"][idx]), int(batch["source_height"][idx])),
                        "prob": probs[idx],
                    }
                )
    return outputs, elapsed / max(1, len(dataset)), peak


def probs_to_predictions(
    prob_items: list[dict[str, Any]],
    mask_threshold: float,
    minimum_area: int = 8,
) -> dict[int, list[EvaluationPrediction]]:
    by_img: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for item in prob_items:
        iid = int(item["image_id"])
        dets = mask_probabilities_to_detections(
            item["prob"],
            source_size=item["source_size"],
            mask_threshold=mask_threshold,
            minimum_area=minimum_area,
        )
        by_img[iid] = [
            EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
            for d in dets
        ]
    return by_img


def train_and_evaluate_arm(
    arm_name: str,
    mask_mode: str,
    base_model: torch.nn.Module,
    initial_trainable_state: dict[str, torch.Tensor],
    dataset_root: Path,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    fp_budget: float,
    output_dir: Path,
    tracker: ExperimentTracker,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_model.load_trainable_state_dict(copy.deepcopy(initial_trainable_state))
    base_model.to(device)
    trainable_params = [p for p in base_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = BinarySegmentationLoss()

    train_ds = ThermalMaskDataset(
        dataset_root, "train", mask_mode=mask_mode, training=True, seed=seed
    )
    cal_ds = ThermalMaskDataset(
        dataset_root, "calibration", mask_mode="box_mask", training=False, seed=seed
    )
    val_ds = ThermalMaskDataset(
        dataset_root, "val", mask_mode="box_mask", training=False, seed=seed
    )

    # Measure deterministic supervision statistics on train400 (no flips)
    audit_ds = ThermalMaskDataset(
        dataset_root, "train", mask_mode=mask_mode, training=False, seed=seed
    )
    fill_ratios = []
    total_fallbacks = 0
    total_boxes = 0
    for i in range(len(audit_ds)):
        item = audit_ds[i]
        if item["boxes"] > 0:
            fill_ratios.append(item["fill_ratio"])
            total_fallbacks += int(item["fallbacks"])
            total_boxes += int(item["boxes"])

    arm_dir = output_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    history = []
    train_start = time.perf_counter()
    peak_train_mem = 0

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        base_model.train()
        gen = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
        loss_sum = bce_sum = dice_sum = 0.0
        steps = 0
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = base_model(images)
            losses = criterion(logits, targets)
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {arm_name} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            bce_sum += float(losses["bce"].detach().cpu())
            dice_sum += float(losses["dice"].detach().cpu())
            steps += 1
            if device.type == "mps":
                peak_train_mem = max(peak_train_mem, int(torch.mps.driver_allocated_memory()))
        if device.type == "mps":
            torch.mps.synchronize()
        row = {
            "epoch": epoch,
            "loss": loss_sum / max(1, steps),
            "bce": bce_sum / max(1, steps),
            "dice_loss": dice_sum / max(1, steps),
        }
        history.append(row)
        tracker.log({f"train/{arm_name}/{k}": v for k, v in row.items() if k != "epoch"})
        print(f"  [{arm_name}] epoch {epoch}/{epochs} loss={row['loss']:.4f} dice_loss={row['dice_loss']:.4f}", flush=True)

    train_seconds = time.perf_counter() - train_start
    ckpt_path = arm_dir / "dino_unet_trainable.pt"
    torch.save(
        {
            "arm": arm_name,
            "mask_mode": mask_mode,
            "trainable_state": base_model.trainable_state_dict(),
            "history": history,
            "seed": seed,
            "epochs": epochs,
        },
        ckpt_path,
    )

    # Calibration100 selection of (mask_threshold, confidence_threshold)
    cal_ids, cal_gt_map, _ = load_eval_gt(dataset_root, "calibration")
    val_ids, val_gt_map, val_gt_flat = load_eval_gt(dataset_root, "val")
    cal_probs, _, _ = infer_prob_maps(base_model, cal_ds, device)
    val_probs, val_sec_per_img, peak_eval_mem = infer_prob_maps(base_model, val_ds, device)

    best_cfg = None
    for mthr in MASK_THRESHOLDS:
        cal_preds = probs_to_predictions(cal_probs, mthr, minimum_area=8)
        sweep = evaluate_confidence_sweep(
            cal_gt_map, cal_preds, cal_ids, SCORE_THRESHOLDS, 0.50, (fp_budget,)
        )
        sel = sweep["matched_false_positive_budgets"][str(fp_budget)]
        if sel is None:
            continue
        cand = {
            "mask_threshold": float(mthr),
            "confidence_threshold": float(sel["confidence_threshold"]),
            "calibration_recall": float(sel["overall"]["recall"]),
            "calibration_fp_per_image": float(sel["false_positives_per_image"]),
        }
        if best_cfg is None or (
            cand["calibration_recall"], -cand["calibration_fp_per_image"]
        ) > (
            best_cfg["calibration_recall"], -best_cfg["calibration_fp_per_image"]
        ):
            best_cfg = cand
    if best_cfg is None:
        # Fallback if even highest score threshold exceeds 0.425 on cal100
        best_cfg = {
            "mask_threshold": 0.5,
            "confidence_threshold": 0.95,
            "calibration_recall": 0.0,
            "calibration_fp_per_image": 999.0,
        }

    # Evaluate on val600 at frozen (mask_threshold, confidence_threshold)
    val_preds = probs_to_predictions(val_probs, best_cfg["mask_threshold"], minimum_area=8)
    val_preds_flat = [p for iid in val_ids for p in val_preds[iid]]
    coco = evaluate_coco_style(val_gt_flat, val_preds_flat, val_ids)
    operating = evaluate_custom_metrics(
        val_gt_map, val_preds, val_ids, best_cfg["confidence_threshold"], 0.50
    )
    (arm_dir / "val600_predictions.json").write_text(
        json.dumps(predictions_to_coco_results(val_preds_flat), indent=2) + "\n",
        encoding="utf-8",
    )

    # Also evaluate multi-threshold AP (keeping best AP across mask thresholds as diagnostic)
    precision = float(operating["overall"]["precision"])
    recall = float(operating["overall"]["recall"])
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    by_vis = operating.get("by_visibility", {})

    result = {
        "arm": arm_name,
        "mask_mode": mask_mode,
        "mean_train_box_fill_ratio": float(np.mean(fill_ratios)) if fill_ratios else 0.0,
        "pseudo_mask_fallbacks": total_fallbacks,
        "train_gt_boxes": total_boxes,
        "trainable_parameters": sum(p.numel() for p in trainable_params),
        "epochs": epochs,
        "train_seconds": train_seconds,
        "peak_train_mps_bytes": peak_train_mem,
        "eval_ms_per_image": val_sec_per_img * 1000.0,
        "peak_eval_mps_bytes": peak_eval_mem,
        "selected_mask_threshold": best_cfg["mask_threshold"],
        "selected_score_threshold": best_cfg["confidence_threshold"],
        "calibration_recall": best_cfg["calibration_recall"],
        "calibration_fp_per_image": best_cfg["calibration_fp_per_image"],
        "AP": float(coco["AP"]),
        "AP50": float(coco["AP50"]),
        "AP75": float(coco["AP75"]),
        "AR100": float(coco["AR_by_max_dets"]["100"]),
        "recall": recall,
        "precision": precision,
        "F1": f1,
        "R20": float(by_vis.get("20", {}).get("recall", 0.0)),
        "R40": float(by_vis.get("40", {}).get("recall", 0.0)),
        "R70": float(by_vis.get("70", {}).get("recall", 0.0)),
        "R100": float(by_vis.get("100", {}).get("recall", 0.0)),
        "fp_per_image": float(operating["false_positives_per_image"]),
        "true_positives": int(operating["overall"]["true_positives"]),
        "false_positives": int(operating["overall"]["false_positives"]),
        "false_negatives": int(operating["overall"]["false_negatives"]),
    }
    tracker.log({f"eval/{arm_name}": result})
    return result


def make_charts(results: list[dict[str, Any]], out_dir: Path) -> list[str]:
    # Include historical ForestPersonsIR train400 references for visual context
    labels = [
        "Orig U-Net\n(box masks)",
        "Dino U-Net\n(box mask)",
        "Dino U-Net\n(pseudo-mask)",
        "Thermal MVR\nFCOS (ref)",
    ]
    box_res = next(r for r in results if r["arm"] == "dino_unet_box_mask")
    pseudo_res = next(r for r in results if r["arm"] == "dino_unet_pseudo_mask")

    aps = [0.3502, box_res["AP"], pseudo_res["AP"], 0.4783]
    ap75s = [0.1075, box_res["AP75"], pseudo_res["AP75"], 0.3799]
    recalls = [0.9050, box_res["recall"], pseudo_res["recall"], 0.9817]
    fps = [1.1100, box_res["fp_per_image"], pseudo_res["fp_per_image"], 0.3950]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, aps, width=w, label="AP", color="#0F766E")
    axes[0].bar(x + w / 2, ap75s, width=w, label="AP75", color="#2563EB")
    axes[0].set_xticks(x, labels, fontsize=8.5)
    axes[0].set_ylim(0, 0.92)
    axes[0].set_title("Ranked Detection Quality (IR val600)")
    axes[0].legend(fontsize=8)

    axes[1].bar(x, recalls, width=0.5, color=["#9CA3AF", "#0F766E", "#7C3AED", "#2563EB"])
    axes[1].set_xticks(x, labels, fontsize=8.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Locked Operating Recall (IoU ≥ 0.50)")

    axes[2].bar(x, fps, width=0.5, color=["#9CA3AF", "#0F766E", "#7C3AED", "#2563EB"])
    axes[2].axhline(0.425, color="#DC2626", ls="--", lw=1.2, label="0.425 budget")
    axes[2].set_xticks(x, labels, fontsize=8.5)
    axes[2].set_title("Transferred FP / image")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "dino_unet_thermal_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    return [str(p1)]


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_paths.data / "forestpersons_ir/pilot_400_100_600_20261110",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "phase16c6_dino_unet_thermal",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require pretrained DINOv3 weights to exist in the local Hugging Face cache",
    )
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    split_sequences = verify_split_sequences(args.dataset_root, ("train", "calibration", "val"))
    device = select_device(args.device)

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase16c6_dino_unet_box_vs_pseudomask_ir",
            group=tracking.group or "phase16c6_dino_unet_thermal",
            tags=(*tracking.tags, "phase16c6", "dino-unet", "pseudo-mask", "thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="phase16c6_dino_unet_thermal",
        ),
        config={
            "phase": "16C.6",
            "dataset": "ForestPersonsIR train400 / calibration100 / val600",
            "split_sequences": split_sequences,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "image_size": [256, 320],
            "fp_budget": args.fp_budget,
            "device": str(device),
        },
        job_type="train",
    )

    args.output_dir.mkdir(parents=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = load_dino_unet_inspired(local_files_only=args.local_files_only)
    initial_state = copy.deepcopy(model.trainable_state_dict())
    init_sha = state_digest(initial_state)

    results = []
    for arm_name, mask_mode in (
        ("dino_unet_box_mask", "box_mask"),
        ("dino_unet_pseudo_mask", "thermal_pseudo_mask"),
    ):
        print(f"=== Training {arm_name} ({mask_mode}) ===", flush=True)
        res = train_and_evaluate_arm(
            arm_name,
            mask_mode,
            model,
            initial_state,
            args.dataset_root,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            fp_budget=args.fp_budget,
            output_dir=args.output_dir,
            tracker=tracker,
        )
        results.append(res)

    charts = make_charts(results, args.output_dir)
    cols = [
        "arm", "mask_mode", "mean_train_box_fill_ratio", "AP", "AP50", "AP75", "AR100",
        "recall", "precision", "F1", "R20", "R40", "fp_per_image",
        "selected_mask_threshold", "selected_score_threshold", "eval_ms_per_image",
    ]
    tbl = tracker.log_table(
        "phase16c6_dino_unet_thermal",
        columns=cols,
        rows=[[r[c] for c in cols] for r in results],
    )
    tracker.log_native_bar("phase16c6_ap", tbl, label="arm", value="AP", title="Phase 16C.6 Dino U-Net IR val600 AP")
    tracker.log_native_bar("phase16c6_ap75", tbl, label="arm", value="AP75", title="Phase 16C.6 Dino U-Net IR val600 AP75")
    tracker.log_native_bar("phase16c6_fp", tbl, label="arm", value="fp_per_image", title="Phase 16C.6 Dino U-Net IR val600 FP/image")
    tracker.update_summary(
        {
            "initial_trainable_sha256": init_sha,
            "best_AP": max(r["AP"] for r in results),
            "best_AP75": max(r["AP75"] for r in results),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    agg = {
        "phase": "16C.6",
        "initial_trainable_sha256": init_sha,
        "split_sequences": split_sequences,
        "wandb": wandb_meta,
        "results": results,
        "charts": charts,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(agg, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps({"wandb": wandb_meta, "results": [{k: r[k] for k in ("arm", "mean_train_box_fill_ratio", "AP", "AP75", "recall", "R20", "R40", "fp_per_image", "eval_ms_per_image")} for r in results]}, indent=2))


if __name__ == "__main__":
    main()
