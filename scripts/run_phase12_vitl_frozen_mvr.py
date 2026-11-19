#!/usr/bin/env python3
"""Bounded matched frozen ViT-L web-vs-satellite Full-MVR pilot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    annotations_to_ground_truth,
    build_fcos_targets,
    decode_fcos_predictions,
    extract_mvr_and_final_patch_features,
)
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig
from scripts.train_dinov3_detector_head import (
    fcos_box_loss,
    fcos_centerness_loss,
    sigmoid_focal_loss,
)


MODELS = {
    "web": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "satellite": "facebook/dinov3-vitl16-pretrain-sat493m",
}
MVR_LAYERS = (6, 12, 18, 24)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_samples(root: Path, split: str, manifest: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split=split)
    by_id = {sample.image_id: sample for sample in dataset.samples}
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    rows = payload["images"] if isinstance(payload, dict) else payload
    samples = []
    for row in rows:
        sample = by_id[row["image_id"]]
        if sample.file_name != row["file_name"]:
            raise ValueError(f"Manifest mismatch for {row['image_id']}")
        if not sample.image_path.is_file():
            raise FileNotFoundError(sample.image_path)
        samples.append(sample)
    return samples


def validate_architecture(model: torch.nn.Module) -> None:
    config = model.config
    observed = (
        int(config.hidden_size), int(config.num_hidden_layers),
        int(config.num_attention_heads), int(config.patch_size),
        int(config.num_register_tokens),
    )
    if observed != (1024, 24, 16, 16, 4):
        raise ValueError(f"Expected DINOv3 ViT-L/16 architecture, observed {observed}")


def load_backbone(model_id: str, device: torch.device):
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True).eval().to(device)
    validate_architecture(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return processor, model


def layer_features(image: Image.Image, processor: Any, backbone: torch.nn.Module, device: torch.device):
    intermediate, final, info = extract_mvr_and_final_patch_features(
        image, processor, backbone, device, short_side=336,
        layer_indices=MVR_LAYERS[:-1],
    )
    return torch.cat((intermediate, final.unsqueeze(0)), dim=0), info


def train_arm(
    arm: str,
    samples: list[Any],
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    output_dir: Path,
    checkpoint_sha256: str,
    manifest_sha256: str,
    wandb_entity: str | None,
) -> tuple[DINOv3MVRFCOSHead, dict[str, Any]]:
    processor, backbone = load_backbone(MODELS[arm], device)
    head = DINOv3MVRFCOSHead(input_dim=1024).to(device)
    head.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online", project="logxy", entity=wandb_entity,
            run_name=f"phase12_{arm}_vitl_frozen_full_mvr_train400",
            group="phase12_satellite_vs_web_dinov3",
            tags=("phase12", arm, "vitl16", "frozen", "full-mvr"),
        ),
        config={
            "model_id": MODELS[arm], "checkpoint_sha256": checkpoint_sha256,
            "architecture": "DINOv3 ViT-L/16", "mvr_layers": MVR_LAYERS,
            "short_side": 336, "epochs": 2, "seed": 20261119,
            "manifest_sha256": manifest_sha256, "training_images": len(samples),
            "backbone_frozen": True, "uploads_media_or_artifacts": False,
        },
        job_type="train",
    )
    history = []
    peak_mps = 0
    started_all = time.perf_counter()
    try:
        for epoch in range(1, 3):
            generator = torch.Generator().manual_seed(20261119 + epoch)
            order = torch.randperm(len(samples), generator=generator).tolist()
            totals = {"loss": 0.0, "classification": 0.0, "box": 0.0, "centerness": 0.0}
            started = time.perf_counter()
            for step, index in enumerate(order, 1):
                sample = samples[index]
                image = Image.open(sample.image_path).convert("RGB")
                with torch.inference_mode():
                    features, info = layer_features(image, processor, backbone, device)
                # The frozen extractor deliberately returns inference tensors.
                # Clone outside inference mode before feeding the trainable head.
                features = features.clone()
                classification, boxes, centerness, positive, _ = build_fcos_targets(
                    annotations_to_ground_truth(sample.annotations), info
                )
                logits, raw_box, center_logits = head(features)
                classification_loss = sigmoid_focal_loss(
                    logits.reshape(-1), classification.to(device).reshape(-1),
                    alpha=0.75, gamma=2.0,
                )
                positive = positive.to(device)
                boxes = boxes.to(device)
                centerness = centerness.to(device)
                box_loss = fcos_box_loss(raw_box, boxes, positive)
                center_loss, _ = fcos_centerness_loss(
                    center_logits, centerness, raw_box, boxes, positive,
                )
                loss = classification_loss + 2.0 * box_loss + center_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss: {arm} epoch={epoch} step={step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                optimizer.step()
                totals["loss"] += float(loss.detach().cpu())
                totals["classification"] += float(classification_loss.detach().cpu())
                totals["box"] += float(box_loss.detach().cpu())
                totals["centerness"] += float(center_loss.detach().cpu())
                if device.type == "mps":
                    peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
                if step % 100 == 0:
                    print(f"{arm} epoch {epoch}: {step}/{len(samples)}", flush=True)
            row = {
                "epoch": epoch, "seconds": time.perf_counter() - started,
                **{key: value / len(samples) for key, value in totals.items()},
            }
            history.append(row)
            tracker.log({"train": row}, step=epoch)
        runtime = time.perf_counter() - started_all
        payload = {
            "experiment": "phase12_frozen_vitl_full_mvr", "arm": arm,
            "model_id": MODELS[arm], "checkpoint_sha256": checkpoint_sha256,
            "manifest_sha256": manifest_sha256, "mvr_layers": MVR_LAYERS,
            "short_side": 336, "seed": 20261119, "epochs": 2,
            "model_state": {key: value.detach().cpu() for key, value in head.state_dict().items()},
            "history": history, "runtime_seconds": runtime,
            "peak_mps_driver_bytes": peak_mps,
        }
        torch.save(payload, output_dir / f"{arm}_head.pt")
        summary = {
            key: value for key, value in payload.items() if key != "model_state"
        }
        summary["trainable_parameters"] = sum(p.numel() for p in head.parameters())
        summary["wandb_url"] = getattr(tracker._run, "url", None)
        tracker.update_summary({
            "runtime_seconds": runtime, "peak_mps_driver_bytes": peak_mps,
            "final_loss": history[-1]["loss"],
        })
        return head, summary
    finally:
        tracker.finish()
        del backbone
        if device.type == "mps":
            torch.mps.empty_cache()


@torch.inference_mode()
def predict(
    head: DINOv3MVRFCOSHead,
    model_id: str,
    samples: list[Any],
    device: torch.device,
) -> tuple[dict[int, list[EvaluationPrediction]], dict[int, list[Any]], dict[str, float]]:
    processor, backbone = load_backbone(model_id, device)
    head.eval()
    predictions: dict[int, list[EvaluationPrediction]] = {}
    ground_truth = {}
    elapsed = 0.0
    peak_mps = 0
    for index, sample in enumerate(samples, 1):
        image = Image.open(sample.image_path).convert("RGB")
        started = time.perf_counter()
        features, info = layer_features(image, processor, backbone, device)
        logits, raw_box, center = head(features)
        decoded = decode_fcos_predictions(
            logits.cpu(), raw_box.cpu(), center.cpu(), info,
            conf_threshold=0.001, nms_threshold=0.50, topk=300,
        )
        if device.type == "mps":
            torch.mps.synchronize()
            peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
        elapsed += time.perf_counter() - started
        image_id = int(sample.image_id)
        predictions[image_id] = [
            EvaluationPrediction(image_id, row["box"], float(row["confidence"]))
            for row in decoded
        ]
        ground_truth[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
        if index % 100 == 0:
            print(f"{model_id}: prediction {index}/{len(samples)}", flush=True)
    del backbone
    if device.type == "mps":
        torch.mps.empty_cache()
    return predictions, ground_truth, {
        "seconds": elapsed, "seconds_per_image": elapsed / len(samples),
        "peak_mps_driver_bytes": peak_mps,
    }


def flatten(mapping: dict[int, list[Any]], image_ids: list[int]) -> list[Any]:
    return [row for image_id in image_ids for row in mapping[image_id]]


def evaluate_arm(
    arm: str,
    head: DINOv3MVRFCOSHead,
    calibration_samples: list[Any],
    validation_samples: list[Any],
    device: torch.device,
    tracker_url: str,
    wandb_entity: str | None,
) -> dict[str, Any]:
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online", project="logxy", entity=wandb_entity,
            run_name=f"phase12_{arm}_vitl_frozen_full_mvr_evaluation",
            group="phase12_satellite_vs_web_dinov3",
            tags=("phase12", arm, "vitl16", "frozen", "evaluation"),
        ),
        config={
            "model_id": MODELS[arm], "calibration_images": len(calibration_samples),
            "validation_images": len(validation_samples), "target_fp_per_image": 0.425,
            "threshold_source": "calibration200 only", "uploads_media_or_artifacts": False,
        },
        job_type="evaluation",
    )
    try:
        cal_pred, cal_gt, cal_runtime = predict(head, MODELS[arm], calibration_samples, device)
        cal_ids = list(cal_gt)
        thresholds = np.linspace(0.01, 0.99, 99).tolist()
        sweep = evaluate_confidence_sweep(cal_gt, cal_pred, cal_ids, thresholds, 0.50, (0.425,))
        selected = sweep["matched_false_positive_budgets"]["0.425"]
        if selected is None:
            raise RuntimeError(f"No calibration threshold satisfies FP/image <=0.425 for {arm}")
        threshold = float(selected["confidence_threshold"])
        val_pred, val_gt, val_runtime = predict(head, MODELS[arm], validation_samples, device)
        val_ids = list(val_gt)
        coco = evaluate_coco_style(flatten(val_gt, val_ids), flatten(val_pred, val_ids), val_ids)
        operating = evaluate_custom_metrics(val_gt, val_pred, val_ids, threshold, 0.50)
        result = {
            "threshold": threshold,
            "calibration_operating_point": selected,
            "validation": {
                "images": len(val_ids), "ground_truth": len(flatten(val_gt, val_ids)),
                "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
                "AR100": coco["AR_by_max_dets"]["100"],
                "operating_point": operating,
            },
            "runtime": {"calibration": cal_runtime, "validation": val_runtime},
            "training_wandb_url": tracker_url,
            "evaluation_wandb_url": getattr(tracker._run, "url", None),
        }
        tracker.log({"calibration": selected, "validation": result["validation"]})
        tracker.update_summary({
            "threshold": threshold, "AP": coco["AP"], "AP50": coco["AP50"],
            "AP75": coco["AP75"], "AR100": coco["AR_by_max_dets"]["100"],
            "recall": operating["overall"]["recall"],
            "FP_per_image": operating["false_positives_per_image"],
        })
        return result
    finally:
        tracker.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    device = torch.device(args.device)
    train = resolve_samples(args.root, "train", args.train_manifest)
    calibration = resolve_samples(args.root, "val", args.calibration_manifest)
    validation = resolve_samples(args.root, "val", args.validation_manifest)
    file_names = [set(sample.file_name for sample in rows) for rows in (train, calibration, validation)]
    if any(file_names[i] & file_names[j] for i in range(3) for j in range(i)):
        raise ValueError("Train/calibration/validation filename overlap")
    manifests = {
        "train": sha256_file(args.train_manifest),
        "calibration": sha256_file(args.calibration_manifest),
        "validation": sha256_file(args.validation_manifest),
    }
    local_weights = {}
    for arm, model_id in MODELS.items():
        processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, local_files_only=True)
        validate_architecture(model)
        weight_path = Path(model.config._name_or_path) if False else next(
            path for path in Path.home().joinpath(".cache/huggingface/hub").glob(
                f"models--facebook--{model_id.split('/')[-1]}/snapshots/*/model.safetensors"
            )
        )
        local_weights[arm] = {
            "model_id": model_id, "path": str(weight_path),
            "sha256": sha256_file(weight_path),
            "normalization": {"mean": processor.image_mean, "std": processor.image_std},
        }
        del model
    torch.manual_seed(20261119)
    initial_head = DINOv3MVRFCOSHead(input_dim=1024)
    initial_state = copy.deepcopy(initial_head.state_dict())
    del initial_head
    summaries, evaluations = {}, {}
    for arm in ("web", "satellite"):
        head, summaries[arm] = train_arm(
            arm, train, initial_state, device, args.output_dir,
            local_weights[arm]["sha256"], manifests["train"], args.wandb_entity,
        )
        evaluations[arm] = evaluate_arm(
            arm, head, calibration, validation, device, summaries[arm]["wandb_url"],
            args.wandb_entity,
        )
        del head
        if device.type == "mps":
            torch.mps.empty_cache()
    output = {
        "protocol": {
            "status": "completed_bounded_cross_architecture_relative_to_vits",
            "comparison": "architecture-matched web vs satellite ViT-L/16 pretraining",
            "current_reference": "web ViT-S/16; not directly comparable",
            "mvr_layers": MVR_LAYERS, "short_side": 336, "epochs": 2,
            "seed": 20261119, "manifests": manifests,
        },
        "weights": local_weights, "training": summaries, "evaluation": evaluations,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output["evaluation"], indent=2))


if __name__ == "__main__":
    main()
