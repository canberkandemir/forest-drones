#!/usr/bin/env python3
"""Train, resume, calibrate, and evaluate DinoUNetInspired on RGB or thermal datasets.

Supports both historical subset experiments and full official dataset partitions
for ForestPersons (RGB), ForestPersonsIR (thermal), and POP (thermal) while
strictly preserving train/calibration/validation/test split isolation and
mandatory online Weights & Biases tracking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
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
from forestpersons.runtime import (
    DEVICE_HELP,
    autocast_context,
    dataloader_pin_memory,
    peak_memory_bytes,
    seed_everything,
    select_device,
    synchronize,
    validate_precision,
)
from forestpersons.segmentation import (
    BinarySegmentationLoss,
    DINO_MODEL_ID,
    load_dino_unet_inspired,
    mask_probabilities_to_detections,
)
from forestpersons.segmentation.thermal_pseudo_masks import build_thermal_box_or_pseudo_mask


MASK_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
SCORE_THRESHOLDS = (
    0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_manifest_filter(manifest_path: Path | None) -> tuple[set[int] | None, set[str] | None]:
    if manifest_path is None:
        return None, None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = payload["images"] if isinstance(payload, dict) and "images" in payload else payload
    ids = {int(item["image_id"]) for item in items if item.get("image_id") is not None}
    ids.update(int(item["id"]) for item in items if item.get("id") is not None)
    names = {str(item["file_name"]) for item in items if item.get("file_name")}
    return (ids or None), (names or None)


def load_coco_records(
    annotations_path: Path,
    manifest_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    if not {"images", "annotations"}.issubset(data):
        raise ValueError(f"Invalid COCO annotation file: {annotations_path}")
    id_filter, name_filter = _load_manifest_filter(manifest_path)
    images = []
    for rec in data["images"]:
        iid = int(rec["id"])
        fname = str(rec["file_name"])
        if name_filter is not None:
            if fname not in name_filter:
                continue
        elif id_filter is not None and iid not in id_filter:
            continue
        images.append(rec)
    images.sort(key=lambda item: (str(item["file_name"]), int(item["id"])))
    if not images:
        raise ValueError(f"No images matched in {annotations_path} (manifest={manifest_path})")
    keep_ids = {int(rec["id"]) for rec in images}
    annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        iid = int(ann["image_id"])
        if iid not in keep_ids:
            continue
        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4 and float(bbox[2]) > 0 and float(bbox[3]) > 0:
            annotations[iid].append(ann)
    return images, annotations


def assert_disjoint_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    names = list(splits)
    file_sets = {name: {str(r["file_name"]) for r in rows} for name, rows in splits.items()}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = file_sets[left] & file_sets[right]
            if overlap:
                raise ValueError(
                    f"Split leakage detected between {left!r} and {right!r}: "
                    f"{len(overlap)} shared file(s), e.g. {sorted(overlap)[:3]}"
                )


class DinoUNetDetectionDataset(Dataset[dict[str, Any]]):
    """COCO detection dataset yielding RGB or thermal images with box or Otsu pseudo-masks."""

    def __init__(
        self,
        image_root: Path,
        images: list[dict[str, Any]],
        annotations: dict[int, list[dict[str, Any]]],
        *,
        modality: str,
        mask_mode: str,
        image_size: tuple[int, int] = (256, 320),
        training: bool = False,
        seed: int = 20261210,
    ) -> None:
        if modality not in ("rgb", "thermal"):
            raise ValueError(f"Unsupported modality: {modality!r}")
        if mask_mode == "thermal_pseudo_mask" and modality != "thermal":
            raise ValueError("thermal_pseudo_mask requires --modality thermal")
        self.image_root = Path(image_root)
        self.images = images
        self.annotations = annotations
        self.modality = modality
        self.mask_mode = mask_mode
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.images[index]
        iid = int(rec["id"])
        img_path = self.image_root / str(rec["file_name"])
        with Image.open(img_path) as opened:
            source_size = opened.size  # (width, height)
            if self.modality == "thermal":
                gray = opened.convert("L").resize(
                    (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
                )
                gray_np = np.asarray(gray, dtype=np.float32) / 255.0
                img_hwc = np.stack([gray_np, gray_np, gray_np], axis=-1)
            else:
                rgb = opened.convert("RGB").resize(
                    (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
                )
                img_hwc = np.asarray(rgb, dtype=np.float32) / 255.0
                gray_np = img_hwc.mean(axis=-1)

        mask_np, stats = build_thermal_box_or_pseudo_mask(
            gray_np, self.annotations[iid], source_size, mode=self.mask_mode
        )
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        if self.training and rng.random() < 0.5:
            img_hwc = np.ascontiguousarray(img_hwc[:, ::-1, :])
            mask_np = np.ascontiguousarray(mask_np[:, ::-1])

        return {
            "image": torch.from_numpy(img_hwc.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask_np.copy()).unsqueeze(0),
            "image_id": iid,
            "file_name": str(rec["file_name"]),
            "source_width": int(source_size[0]),
            "source_height": int(source_size[1]),
            "fill_ratio": float(stats["fill_ratio"]),
            "boxes": float(stats["boxes"]),
        }


def build_eval_gt(
    images: list[dict[str, Any]],
    annotations: dict[int, list[dict[str, Any]]],
) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], list[EvaluationGroundTruth]]:
    ids = [int(rec["id"]) for rec in images]
    gt_map: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for iid in ids:
        for ann in annotations[iid]:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            vis = ann.get("visibility_level")
            if vis is None and isinstance(ann.get("attributes"), dict):
                vis = ann["attributes"].get("visibility")
            gt_map[iid].append(
                EvaluationGroundTruth(
                    iid,
                    int(ann["id"]),
                    [x, y, x + w, y + h],
                    int(vis) if vis is not None else None,
                )
            )
    flat = [g for iid in ids for g in gt_map[iid]]
    return ids, gt_map, flat


def infer_prob_maps(
    model: torch.nn.Module,
    dataset: DinoUNetDetectionDataset,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    precision: str,
) -> tuple[list[dict[str, Any]], float, int]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=dataloader_pin_memory(device),
    )
    outputs: list[dict[str, Any]] = []
    elapsed = 0.0
    peak = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            t0 = time.perf_counter()
            with autocast_context(precision, device):
                probs = torch.sigmoid(model(images)).squeeze(1).float().cpu().numpy()
            synchronize(device)
            elapsed += time.perf_counter() - t0
            mem = peak_memory_bytes(device) or 0
            peak = max(peak, mem)
            for idx in range(probs.shape[0]):
                outputs.append(
                    {
                        "image_id": int(batch["image_id"][idx]),
                        "source_size": (
                            int(batch["source_width"][idx]),
                            int(batch["source_height"][idx]),
                        ),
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


def evaluate_split(
    prob_items: list[dict[str, Any]],
    ids: list[int],
    gt_map: dict[int, list[EvaluationGroundTruth]],
    gt_flat: list[EvaluationGroundTruth],
    *,
    mask_threshold: float,
    score_threshold: float,
    min_area: int,
    ms_per_image: float,
    peak_mem: int,
) -> tuple[dict[str, Any], list[EvaluationPrediction]]:
    preds = probs_to_predictions(prob_items, mask_threshold, minimum_area=min_area)
    preds_flat = [p for iid in ids for p in preds[iid]]
    coco = evaluate_coco_style(gt_flat, preds_flat, ids)
    operating = evaluate_custom_metrics(gt_map, preds, ids, score_threshold, 0.50)
    precision = float(operating["overall"]["precision"])
    recall = float(operating["overall"]["recall"])
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    by_vis = operating.get("by_visibility", {})
    metrics = {
        "images": len(ids),
        "ground_truth_people": len(gt_flat),
        "mask_threshold": float(mask_threshold),
        "score_threshold": float(score_threshold),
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
        "eval_ms_per_image": round(ms_per_image, 2),
        "peak_eval_memory_bytes": int(peak_mem),
    }
    return metrics, preds_flat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=("rgb", "thermal"), required=True)
    parser.add_argument(
        "--mask-mode",
        choices=("box_mask", "thermal_pseudo_mask"),
        default="box_mask",
        help="Supervision mask target (thermal_pseudo_mask requires --modality thermal)",
    )
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory for training/cal/val images")
    parser.add_argument("--train-annotations", type=Path, required=True, help="COCO JSON for training split")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Optional subset/split manifest JSON")
    parser.add_argument("--calibration-annotations", type=Path, required=True, help="COCO JSON for calibration split")
    parser.add_argument("--calibration-manifest", type=Path, default=None)
    parser.add_argument("--val-annotations", type=Path, required=True, help="COCO JSON for validation split")
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--val-image-root", type=Path, default=None, help="Optional separate image root for val")
    parser.add_argument("--test-annotations", type=Path, default=None, help="Optional locked test COCO JSON")
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--test-image-root", type=Path, default=None, help="Optional separate image root for test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DINO_MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("H", "W"), default=(256, 320))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--min-area", type=int, default=8)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--resume", action="store_true", help="Resume from <output-dir>/latest.pt")
    add_wandb_arguments(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mask_mode == "thermal_pseudo_mask" and args.modality != "thermal":
        raise ValueError("--mask-mode thermal_pseudo_mask is only supported with --modality thermal")
    image_size = (int(args.image_size[0]), int(args.image_size[1]))
    if image_size[0] % 16 != 0 or image_size[1] % 16 != 0:
        raise ValueError(f"--image-size must be divisible by 16, got {image_size}")

    device = select_device(args.device)
    validate_precision(args.precision, device)
    seed_everything(args.seed, deterministic=True)

    train_images, train_anns = load_coco_records(args.train_annotations, args.train_manifest)
    cal_images, cal_anns = load_coco_records(args.calibration_annotations, args.calibration_manifest)
    val_images, val_anns = load_coco_records(args.val_annotations, args.val_manifest)
    split_records: dict[str, list[dict[str, Any]]] = {
        "train": train_images,
        "calibration": cal_images,
        "val": val_images,
    }
    test_images: list[dict[str, Any]] | None = None
    test_anns: dict[int, list[dict[str, Any]]] | None = None
    if args.test_annotations is not None:
        test_images, test_anns = load_coco_records(args.test_annotations, args.test_manifest)
        split_records["test"] = test_images
    assert_disjoint_splits(split_records)

    output_dir = args.output_dir.resolve()
    latest_path = output_dir / "latest.pt"
    if not args.resume and output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")

    run_signature = {
        "modality": args.modality,
        "mask_mode": args.mask_mode,
        "model_id": args.model_id,
        "image_size": list(image_size),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "precision": args.precision,
        "train_images": len(train_images),
        "train_annotations_sha256": sha256_file(args.train_annotations),
        "train_manifest_sha256": sha256_file(args.train_manifest) if args.train_manifest else None,
    }

    model = load_dino_unet_inspired(
        model_id=args.model_id,
        local_files_only=args.local_files_only,
    ).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.precision == "fp16"))
    criterion = BinarySegmentationLoss()

    start_epoch = 1
    history: list[dict[str, Any]] = []
    train_seconds = 0.0
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cannot resume; missing {latest_path}")
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        if saved.get("run_signature") != run_signature:
            raise ValueError("Resume checkpoint configuration does not match current arguments")
        model.load_trainable_state_dict(saved["trainable_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        if saved.get("scaler_state") is not None and scaler.is_enabled():
            scaler.load_state_dict(saved["scaler_state"])
        start_epoch = int(saved["completed_epoch"]) + 1
        history = list(saved.get("history", []))
        train_seconds = float(saved.get("train_seconds", 0.0))
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "run_config.json").write_text(
            json.dumps(
                {
                    **run_signature,
                    "epochs": args.epochs,
                    "fp_budget": args.fp_budget,
                    "calibration_images": len(cal_images),
                    "val_images": len(val_images),
                    "test_images": len(test_images) if test_images is not None else 0,
                    "trainable_parameters": sum(p.numel() for p in trainable_params),
                    "device": str(device),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or f"dino_unet_{args.modality}_{args.mask_mode}_n{len(train_images)}",
            group=tracking.group or f"dino_unet_{args.modality}",
            tags=(*tracking.tags, "dino-unet", args.modality, args.mask_mode),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase=tracking.phase or f"dino_unet_{args.modality}",
        ),
        config={
            **run_signature,
            "epochs": args.epochs,
            "fp_budget": args.fp_budget,
            "calibration_images": len(cal_images),
            "val_images": len(val_images),
            "test_images": len(test_images) if test_images is not None else 0,
            "trainable_parameters": sum(p.numel() for p in trainable_params),
            "device": str(device),
            "resumed_from_epoch": start_epoch - 1 if args.resume else 0,
        },
        job_type="train",
    )

    try:
        train_ds = DinoUNetDetectionDataset(
            args.image_root,
            train_images,
            train_anns,
            modality=args.modality,
            mask_mode=args.mask_mode,
            image_size=image_size,
            training=True,
            seed=args.seed,
        )
        cal_ds = DinoUNetDetectionDataset(
            args.image_root,
            cal_images,
            cal_anns,
            modality=args.modality,
            mask_mode="box_mask",
            image_size=image_size,
            training=False,
            seed=args.seed,
        )
        val_ds = DinoUNetDetectionDataset(
            args.val_image_root or args.image_root,
            val_images,
            val_anns,
            modality=args.modality,
            mask_mode="box_mask",
            image_size=image_size,
            training=False,
            seed=args.seed,
        )

        peak_train_mem = 0
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            model.train()
            gen = torch.Generator().manual_seed(args.seed + epoch)
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=dataloader_pin_memory(device),
                generator=gen,
            )
            loss_sum = bce_sum = dice_sum = 0.0
            steps = 0
            for batch in loader:
                images = batch["image"].to(device, non_blocking=device.type == "cuda")
                targets = batch["mask"].to(device, non_blocking=device.type == "cuda")
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(args.precision, device):
                    logits = model(images)
                    losses = criterion(logits, targets)
                    loss = losses["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.gradient_clip)
                    optimizer.step()
                loss_sum += float(loss.detach().cpu())
                bce_sum += float(losses["bce"].detach().cpu())
                dice_sum += float(losses["dice"].detach().cpu())
                steps += 1
            synchronize(device)
            epoch_sec = time.perf_counter() - t0
            train_seconds += epoch_sec
            peak_train_mem = max(peak_train_mem, peak_memory_bytes(device) or 0)
            row = {
                "epoch": epoch,
                "loss": loss_sum / max(1, steps),
                "bce": bce_sum / max(1, steps),
                "dice_loss": dice_sum / max(1, steps),
                "epoch_seconds": round(epoch_sec, 2),
                "peak_train_memory_bytes": peak_train_mem,
            }
            history.append(row)
            tracker.log({f"train/{k}": v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(
                f"[dino_unet:{args.modality}/{args.mask_mode}] epoch {epoch}/{args.epochs} "
                f"loss={row['loss']:.4f} dice={row['dice_loss']:.4f} ({epoch_sec:.1f}s)",
                flush=True,
            )
            ckpt_payload = {
                "format_version": 1,
                "architecture": "DinoUNetInspired",
                "modality": args.modality,
                "mask_mode": args.mask_mode,
                "backbone_model_id": args.model_id,
                "image_size": list(image_size),
                "run_signature": run_signature,
                "trainable_state": {k: v.detach().cpu() for k, v in model.trainable_state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                "completed_epoch": epoch,
                "epochs": args.epochs,
                "history": history,
                "train_seconds": train_seconds,
            }
            atomic_torch_save(ckpt_payload, latest_path)

        final_path = output_dir / "dino_unet_trainable.pt"
        atomic_torch_save(
            {
                "format_version": 1,
                "architecture": "DinoUNetInspired",
                "modality": args.modality,
                "mask_mode": args.mask_mode,
                "backbone_model_id": args.model_id,
                "image_size": list(image_size),
                "run_signature": run_signature,
                "trainable_state": {k: v.detach().cpu() for k, v in model.trainable_state_dict().items()},
                "completed_epoch": args.epochs,
                "epochs": args.epochs,
                "history": history,
                "train_seconds": train_seconds,
            },
            final_path,
        )

        # Calibration-only threshold selection (never using val or test labels)
        cal_ids, cal_gt_map, _ = build_eval_gt(cal_images, cal_anns)
        cal_probs, _, _ = infer_prob_maps(
            model, cal_ds, device,
            batch_size=args.eval_batch_size, num_workers=args.num_workers, precision=args.precision,
        )
        best_cfg = None
        for mthr in MASK_THRESHOLDS:
            cal_preds = probs_to_predictions(cal_probs, mthr, minimum_area=args.min_area)
            sweep = evaluate_confidence_sweep(
                cal_gt_map, cal_preds, cal_ids, SCORE_THRESHOLDS, 0.50, (args.fp_budget,)
            )
            sel = sweep["matched_false_positive_budgets"][str(args.fp_budget)]
            if sel is None:
                continue
            cand = {
                "mask_threshold": float(mthr),
                "score_threshold": float(sel["confidence_threshold"]),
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
            best_cfg = {
                "mask_threshold": 0.5,
                "score_threshold": 0.95,
                "calibration_recall": 0.0,
                "calibration_fp_per_image": 999.0,
            }

        # Evaluate on validation split at calibration-locked thresholds
        val_ids, val_gt_map, val_gt_flat = build_eval_gt(val_images, val_anns)
        val_probs, val_sec, val_mem = infer_prob_maps(
            model, val_ds, device,
            batch_size=args.eval_batch_size, num_workers=args.num_workers, precision=args.precision,
        )
        val_metrics, val_preds_flat = evaluate_split(
            val_probs, val_ids, val_gt_map, val_gt_flat,
            mask_threshold=best_cfg["mask_threshold"],
            score_threshold=best_cfg["score_threshold"],
            min_area=args.min_area,
            ms_per_image=val_sec * 1000.0,
            peak_mem=val_mem,
        )
        (output_dir / "val_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(val_preds_flat), indent=2) + "\n",
            encoding="utf-8",
        )
        tracker.log({f"val/{k}": v for k, v in val_metrics.items()})

        test_metrics: dict[str, Any] | None = None
        if test_images is not None and test_anns is not None:
            test_ds = DinoUNetDetectionDataset(
                args.test_image_root or args.image_root,
                test_images,
                test_anns,
                modality=args.modality,
                mask_mode="box_mask",
                image_size=image_size,
                training=False,
                seed=args.seed,
            )
            test_ids, test_gt_map, test_gt_flat = build_eval_gt(test_images, test_anns)
            test_probs, test_sec, test_mem = infer_prob_maps(
                model, test_ds, device,
                batch_size=args.eval_batch_size, num_workers=args.num_workers, precision=args.precision,
            )
            test_metrics, test_preds_flat = evaluate_split(
                test_probs, test_ids, test_gt_map, test_gt_flat,
                mask_threshold=best_cfg["mask_threshold"],
                score_threshold=best_cfg["score_threshold"],
                min_area=args.min_area,
                ms_per_image=test_sec * 1000.0,
                peak_mem=test_mem,
            )
            (output_dir / "test_predictions_coco.json").write_text(
                json.dumps(predictions_to_coco_results(test_preds_flat), indent=2) + "\n",
                encoding="utf-8",
            )
            tracker.log({f"test/{k}": v for k, v in test_metrics.items()})

        summary = {
            "status": "completed",
            "architecture": "DinoUNetInspired",
            "modality": args.modality,
            "mask_mode": args.mask_mode,
            "checkpoint": str(final_path),
            "checkpoint_sha256": sha256_file(final_path),
            "train_seconds": round(train_seconds, 2),
            "calibration": best_cfg,
            "val": val_metrics,
            "test": test_metrics,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        tracker.update_summary({"val": val_metrics, "calibration": best_cfg})
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
