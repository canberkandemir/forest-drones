#!/usr/bin/env python3
"""Train only a RoI box refiner over frozen Full-MVR FCOS proposals."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forestpersons import ForestPersonsDataset  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3MVRFCOSHead,
    annotations_to_ground_truth,
    choose_device,
    extract_mvr_and_final_patch_features,
    load_dinov3,
)
from forestpersons.dinov3_roi_refiner import (  # noqa: E402
    DINOv3RoIRefinementHead,
    decode_fcos_pre_nms_proposals,
    ground_truth_boxes_resized,
    match_and_sample_proposals,
    roi_refinement_loss,
    save_roi_refiner_checkpoint,
)


DEFAULT_PROJECT = Path("/Users/canberk/Desktop/LogXY")
DEFAULT_ROOT = DEFAULT_PROJECT / "data"
DEFAULT_MANIFEST = DEFAULT_PROJECT / "outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json"
DEFAULT_DETECTOR = DEFAULT_PROJECT / "outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt"
DEFAULT_OUTPUT = DEFAULT_PROJECT / "outputs/dinov3_mvr/roi_refiner/full_mvr_train400_e2_seed20261104"


def load_samples(root: Path, manifest: Path, max_images: int | None) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="train")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    items = json.loads(manifest.read_text())["images"]
    samples = []
    for item in items:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for {item['image_id']}")
        samples.append(sample)
    if max_images is not None:
        samples = samples[:max_images]
    missing = [sample.file_name for sample in samples if not sample.image_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, e.g. {missing[0]}")
    return samples


def load_frozen_detector(path: Path, device: torch.device) -> tuple[Any, Any, DINOv3MVRFCOSHead]:
    processor, backbone = load_dinov3(device)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("arm") != "frozen" or payload.get("head") != "mvr_fcos":
        raise ValueError("Expected the matched Frozen Full-MVR checkpoint")
    detector = DINOv3MVRFCOSHead().to(device)
    detector.load_state_dict(payload["head_state"], strict=True)
    backbone.eval(); detector.eval()
    for module in (backbone, detector):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return processor, backbone, detector


def extract_full_mvr(
    image: Image.Image,
    processor: Any,
    backbone: Any,
    detector: DINOv3MVRFCOSHead,
    device: torch.device,
    short_side: int,
) -> tuple[torch.Tensor, Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    intermediate, final, info = extract_mvr_and_final_patch_features(
        image, processor, backbone, device, short_side, (3, 6, 9)
    )
    layers = torch.cat((intermediate, final.unsqueeze(0)), dim=0)
    features = detector.readout(layers)
    return features, info, detector.fcos(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--detector-checkpoint", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-images", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--min-proposal-score", type=float, default=0.001)
    parser.add_argument("--pre-nms-topk", type=int, default=1000)
    parser.add_argument("--samples-per-image", type=int, default=128)
    parser.add_argument("--positive-fraction", type=float, default=0.25)
    parser.add_argument("--positive-iou", type=float, default=0.5)
    parser.add_argument("--negative-iou", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--box-loss-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    samples = load_samples(args.root, args.manifest, args.max_images)
    processor, backbone, detector = load_frozen_detector(args.detector_checkpoint, device)
    refiner = DINOv3RoIRefinementHead().to(device)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    history = []
    peak_driver = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(samples)))
        random.Random(args.seed + epoch).shuffle(order)
        totals = {name: 0.0 for name in ("loss", "classification", "box")}
        positive = negative = proposals_seen = without_positive = 0
        epoch_started = time.perf_counter()
        refiner.train()
        for step, sample_index in enumerate(order, start=1):
            sample = samples[sample_index]
            with Image.open(sample.image_path) as handle:
                image = handle.convert("RGB")
            ground_truth = annotations_to_ground_truth(sample.annotations)
            with torch.inference_mode():
                features, info, outputs = extract_full_mvr(
                    image, processor, backbone, detector, device, args.short_side
                )
                candidates = decode_fcos_pre_nms_proposals(
                    *outputs, info,
                    min_score=args.min_proposal_score,
                    pre_nms_topk=args.pre_nms_topk,
                )
            gt_boxes = ground_truth_boxes_resized(ground_truth, info, device=device)
            sampled = match_and_sample_proposals(
                candidates["boxes"], gt_boxes,
                positive_iou=args.positive_iou,
                negative_iou=args.negative_iou,
                samples_per_image=args.samples_per_image,
                positive_fraction=args.positive_fraction,
                generator=generator,
            )
            indices = sampled["indices"]
            if not indices.numel():
                raise RuntimeError(f"No proposals sampled for {sample.file_name}")
            selected = candidates["boxes"][indices]
            labels = sampled["labels"]
            matched_gt = gt_boxes[sampled["matched_gt_indices"]] if gt_boxes.numel() else torch.zeros_like(selected)
            optimizer.zero_grad(set_to_none=True)
            score_logits, deltas = refiner(features.detach(), selected)
            loss, parts = roi_refinement_loss(
                score_logits, deltas, selected, labels, matched_gt,
                box_loss_weight=args.box_loss_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(refiner.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("Nonfinite refiner gradient")
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += parts["classification"]
            totals["box"] += parts["box"]
            positive += parts["positive"]; negative += parts["negative"]
            proposals_seen += int(candidates["boxes"].shape[0])
            without_positive += int(parts["positive"] == 0)
            if device.type == "mps":
                peak_driver = max(peak_driver, int(torch.mps.driver_allocated_memory()))
            if step == 1 or step % 25 == 0 or step == len(order):
                print(json.dumps({"epoch": epoch, "step": step, "images": len(order), "loss": float(loss), "positive": parts["positive"]}), flush=True)
        row = {
            "epoch": epoch, "images": len(order), "optimizer_steps": len(order),
            "loss": totals["loss"] / len(order),
            "classification_loss": totals["classification"] / len(order),
            "box_loss": totals["box"] / len(order),
            "positive_proposals": positive, "negative_proposals": negative,
            "mean_pre_nms_proposals": proposals_seen / len(order),
            "images_without_positive": without_positive,
            "runtime_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row); print(json.dumps(row), flush=True)
        save_roi_refiner_checkpoint(
            args.output_dir / f"epoch_{epoch}.pt", refiner,
            source_detector_checkpoint=args.detector_checkpoint,
            settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            history=history,
        )
    final_path = args.output_dir / "roi_refiner.pt"
    save_roi_refiner_checkpoint(
        final_path, refiner, source_detector_checkpoint=args.detector_checkpoint,
        settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        history=history,
    )
    summary = {
        "status": "completed", "checkpoint": str(final_path), "history": history,
        "images": len(samples), "epochs": args.epochs,
        "trainable_parameters": sum(p.numel() for p in refiner.parameters() if p.requires_grad),
        "frozen_detector_trainable_parameters": sum(p.numel() for p in list(backbone.parameters()) + list(detector.parameters()) if p.requires_grad),
        "runtime_seconds": time.perf_counter() - started,
        "peak_mps_driver_memory_bytes": peak_driver if device.type == "mps" else None,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
