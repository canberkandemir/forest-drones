#!/usr/bin/env python3
"""Matched online training for frozen versus fresh-LoRA Full MVR + FCOS."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from forestpersons.dinov3_detector import (
    DINOv3FCOSHead,
    DINOv3MVRFCOSHead,
    MODEL_ID,
    build_fcos_targets,
    load_dinov3,
)
from forestpersons.dinov3_lora import (
    LoRAConfig,
    extract_lora_multilayer_patch_features,
    load_dinov3_with_lora,
    load_lora_state_dict,
    lora_state_dict,
    trainable_parameter_summary,
)
from scripts.train_dinov3_detector_head import fcos_box_loss, sigmoid_focal_loss
from scripts.train_dinov3_lora_fcos import OnlineForestPersonsDataset
from scripts.train_dinov3_mvr_fcos import (
    epoch_order,
    file_digest,
    make_model,
    state_digest,
)
from forestpersons.vcpc import VCPCLossConfig, vcpc_loss
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.domain_adaptation import MixedDomainDataset
from forestpersons.scale_aware import (
    CropConfig,
    deterministic_scale_factor,
    object_centric_crop,
    patch_compatible_short_side,
)
from forestpersons.thermal_preprocessing import (
    ThermalPreprocessingConfig,
    add_thermal_preprocessing_arguments,
    config_dict as thermal_preprocessing_dict,
    config_from_args as thermal_preprocessing_from_args,
    preprocess_thermal,
)


MVR_LAYERS = (3, 6, 9, 12)


@dataclass(frozen=True)
class OnlineMVRConfig:
    epochs: int = 2
    gradient_accumulation: int = 4
    short_side: int = 672
    lr_lora: float = 1e-4
    lr_head: float = 3e-4
    weight_decay: float = 1e-4
    box_loss_weight: float = 2.0
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    gradient_clip_norm: float = 5.0
    seed: int = 20261012
    canonical_final_layer: bool = False
    max_optimizer_steps: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("frozen", "lora"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--init-mvr-checkpoint", type=Path)
    parser.add_argument(
        "--init-online-checkpoint", type=Path,
        help="Continue from a verified frozen/LoRA online Full-MVR checkpoint.",
    )
    parser.add_argument(
        "--fresh-mvr-head",
        action="store_true",
        help=(
            "Initialize Full-MVR/FCOS exactly like the cached-feature trainer instead "
            "of continuing from a trained head. This is required for independent "
            "label-budget experiments."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--box-loss-weight", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument(
        "--canonical-final-layer",
        action="store_true",
        help="Use last_hidden_state for the final MVR scale, matching frozen caches.",
    )
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--expected-samples", type=int, default=5000)
    parser.add_argument(
        "--wandb-log-every-steps",
        type=int,
        default=10,
        help="Log detailed optimizer-step metrics every N steps",
    )
    parser.add_argument(
        "--allow-missing-visibility", action="store_true",
        help="Train on valid person boxes when the target dataset has no visibility labels.",
    )
    parser.add_argument(
        "--max-optimizer-steps", type=int,
        help="Stop a full run at this exact optimizer-step budget, including mid-epoch.",
    )
    parser.add_argument(
        "--smoke-optimizer-steps",
        type=int,
        help="Stop after this many real optimizer steps and write smoke-only artifacts.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vcpc-prototypes", type=Path)
    parser.add_argument("--vcpc-weight", type=float, default=0.0)
    parser.add_argument(
        "--target-scale-factors",
        default="1.0",
        help="Comma-separated deterministic target-domain short-side factors",
    )
    parser.add_argument(
        "--target-object-crop",
        action="store_true",
        help="Apply deterministic tiny-person crops to target-domain images only",
    )
    # This trainer is shared by RGB and thermal experiments. Preserve historical
    # RGB behavior unless a thermal transform is selected explicitly.
    add_thermal_preprocessing_arguments(parser, default="none")
    add_wandb_arguments(parser)
    return parser.parse_args()


def load_initial_mvr_head(path: Path, device: torch.device) -> tuple[DINOv3MVRFCOSHead, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("arm") != "mvr" or checkpoint.get("head") != "mvr_fcos":
        raise ValueError("Initialization checkpoint must be a trained Full MVR FCOS checkpoint")
    head = DINOv3MVRFCOSHead().to(device)
    head.load_state_dict(checkpoint["model_state"], strict=True)
    return head, checkpoint


def load_online_mvr_initialization(
    path: Path, arm: str, backbone: torch.nn.Module, device: torch.device,
) -> tuple[DINOv3MVRFCOSHead, dict[str, Any]]:
    """Load a source-task online checkpoint without carrying optimizer state."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr":
        raise ValueError("Online initialization is not a frozen/LoRA Full-MVR checkpoint")
    if checkpoint.get("head") != "mvr_fcos" or checkpoint.get("arm") != arm:
        raise ValueError("Online initialization arm/head differs from requested adaptation arm")
    head = DINOv3MVRFCOSHead().to(device)
    head.load_state_dict(checkpoint["head_state"], strict=True)
    if arm == "lora":
        load_lora_state_dict(backbone, checkpoint["lora_state"])
    metadata = {
        **checkpoint,
        "initialization_mode": "source_online_checkpoint",
        "source_checkpoint_optimizer_steps": int(checkpoint["optimizer_steps"]),
        "source_checkpoint_manifest_sha256": str(checkpoint["manifest_sha256"]),
    }
    return head, metadata


def make_fresh_mvr_head(
    device: torch.device, seed: int
) -> tuple[DINOv3MVRFCOSHead, dict[str, Any]]:
    """Reproduce the canonical cached-feature trainer's fresh initialization."""

    torch.manual_seed(seed)
    canonical_fcos = DINOv3FCOSHead()
    fcos_state = copy.deepcopy(canonical_fcos.state_dict())
    head = make_model("mvr", fcos_state, "shared")
    if not isinstance(head, DINOv3MVRFCOSHead):
        raise TypeError("Canonical fresh initialization did not produce Full MVR")
    metadata = {
        "initialization_mode": "fresh_canonical",
        "completed_epoch": 0,
        "fcos_initial_sha256": state_digest(fcos_state),
        "model_initial_sha256": state_digest(head.state_dict()),
    }
    return head.to(device), metadata


def optimizer_parameter_groups(
    arm: str,
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    lr_lora: float,
    lr_head: float,
) -> list[dict[str, Any]]:
    head_parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
    if arm == "frozen":
        if any(parameter.requires_grad for parameter in backbone.parameters()):
            raise ValueError("Frozen arm contains trainable backbone parameters")
        return [{"params": head_parameters, "lr": lr_head, "name": "mvr_fcos"}]
    lora_parameters = [parameter for parameter in backbone.parameters() if parameter.requires_grad]
    if not lora_parameters or any(
        parameter.requires_grad and "lora_" not in name
        for name, parameter in backbone.named_parameters()
    ):
        raise ValueError("LoRA arm must train adapters and no original backbone parameters")
    return [
        {"params": lora_parameters, "lr": lr_lora, "name": "lora"},
        {"params": head_parameters, "lr": lr_head, "name": "mvr_fcos"},
    ]


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def gradient_group_summary(groups: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize finite/nonzero gradients before global clipping."""

    result: dict[str, dict[str, Any]] = {}
    for group in groups:
        gradients = [
            parameter.grad.detach()
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        squared_norm = sum(float(gradient.float().square().sum().cpu()) for gradient in gradients)
        result[str(group["name"])] = {
            "parameters_with_grad": len(gradients),
            "nonzero_gradient_tensors": sum(
                int(bool(torch.count_nonzero(gradient))) for gradient in gradients
            ),
            "all_finite": finite,
            "l2_norm": squared_norm**0.5,
            "max_abs": max(
                (float(gradient.abs().max().cpu()) for gradient in gradients), default=0.0
            ),
        }
    return result


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def device_memory_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def mps_driver_memory() -> int:
    return int(torch.mps.driver_allocated_memory()) if torch.backends.mps.is_available() else 0


def main() -> None:
    args = parse_args()
    thermal_preprocessing = thermal_preprocessing_from_args(args)
    target_scale_factors = tuple(float(value) for value in args.target_scale_factors.split(","))
    if not target_scale_factors or any(value <= 0 for value in target_scale_factors):
        raise ValueError("target-scale-factors must be positive")
    crop_config = CropConfig()
    initialization_count = sum((
        args.init_mvr_checkpoint is not None,
        args.init_online_checkpoint is not None,
        bool(args.fresh_mvr_head),
    ))
    if initialization_count != 1:
        raise ValueError(
            "Select exactly one initialization: --init-mvr-checkpoint, "
            "--init-online-checkpoint or --fresh-mvr-head"
        )
    if args.smoke_optimizer_steps is not None and args.smoke_optimizer_steps <= 0:
        raise ValueError("smoke_optimizer_steps must be positive")
    if args.max_optimizer_steps is not None and args.max_optimizer_steps <= 0:
        raise ValueError("max-optimizer-steps must be positive")
    if args.max_optimizer_steps is not None and args.smoke_optimizer_steps is not None:
        raise ValueError("max-optimizer-steps and smoke-optimizer-steps are mutually exclusive")
    if args.resume and args.smoke_optimizer_steps is not None:
        raise ValueError("Smoke runs are intentionally non-resumable")
    if (args.vcpc_prototypes is None) != (args.vcpc_weight == 0.0):
        raise ValueError("VCPC requires both --vcpc-prototypes and a positive --vcpc-weight")
    if args.vcpc_weight < 0:
        raise ValueError("vcpc-weight cannot be negative")
    if args.vcpc_weight > 0 and args.arm != "lora":
        raise ValueError("VCPC is defined only for the LoRA arm")
    if (args.source_root is None) != (args.source_manifest is None):
        raise ValueError("source-root and source-manifest must be provided together")
    config = OnlineMVRConfig(
        epochs=args.epochs,
        gradient_accumulation=args.gradient_accumulation,
        short_side=args.short_side,
        lr_lora=args.lr_lora,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        box_loss_weight=args.box_loss_weight,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        gradient_clip_norm=args.gradient_clip,
        seed=args.seed,
        canonical_final_layer=args.canonical_final_layer,
        max_optimizer_steps=args.max_optimizer_steps,
    )
    if config.gradient_accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = select_device(args.device)
    lora_config = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    if args.arm == "lora":
        processor, backbone, target_names = load_dinov3_with_lora(
            device, lora_config, model_id=args.model_id
        )
        backbone.train()
    else:
        processor, backbone = load_dinov3(device)
        target_names = []
        backbone.eval()
    if args.fresh_mvr_head:
        head, init_checkpoint = make_fresh_mvr_head(device, config.seed)
    elif args.init_online_checkpoint is not None:
        head, init_checkpoint = load_online_mvr_initialization(
            args.init_online_checkpoint, args.arm, backbone, device
        )
    else:
        head, init_checkpoint = load_initial_mvr_head(args.init_mvr_checkpoint, device)
    head.train()
    initial_head_sha = state_digest(head.state_dict())
    vcpc_config = VCPCLossConfig()
    prototypes: dict[str, torch.Tensor] = {}
    prototype_sha: str | None = None
    if args.vcpc_prototypes is not None:
        prototype_payload = torch.load(args.vcpc_prototypes, map_location="cpu", weights_only=False)
        prototypes = dict(prototype_payload["prototypes"])
        if set(prototypes) != {"lying", "sitting", "standing"}:
            raise ValueError("VCPC prototype file must contain all three canonical poses")
        if any(vector.ndim != 1 or vector.shape[0] != 384 for vector in prototypes.values()):
            raise ValueError("VCPC prototypes must be 384-dimensional vectors")
        prototype_sha = file_digest(args.vcpc_prototypes)

    target_dataset = OnlineForestPersonsDataset(
        args.root, "train", args.manifest,
        require_visibility=not args.allow_missing_visibility,
    )
    source_manifest_sha = None
    if args.source_manifest is not None:
        source_dataset = OnlineForestPersonsDataset(
            args.source_root, "train", args.source_manifest, require_visibility=True,
        )
        dataset = MixedDomainDataset(source_dataset, target_dataset)
        source_manifest_sha = file_digest(args.source_manifest)
    else:
        dataset = target_dataset
    if len(dataset) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} samples, found {len(dataset)}")
    target_manifest_sha = file_digest(args.manifest)
    manifest_sha = (
        hashlib.sha256(
            f"target:{target_manifest_sha}|source:{source_manifest_sha}".encode()
        ).hexdigest()
        if source_manifest_sha is not None
        else target_manifest_sha
    )
    groups = optimizer_parameter_groups(
        args.arm, backbone, head, config.lr_lora, config.lr_head
    )
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)

    output = args.output_dir.resolve()
    latest = output / "latest.pt"
    history: list[dict[str, Any]]
    completed_epoch = 0
    global_step = 0
    runtime = 0.0
    peak_mps = mps_driver_memory() if device.type == "mps" else 0
    if args.resume:
        if not latest.is_file():
            raise FileNotFoundError(latest)
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved["arm"] != args.arm or saved["manifest_sha256"] != manifest_sha:
            raise ValueError("Resume arm or manifest differs")
        if saved["initial_head_sha256"] != initial_head_sha:
            raise ValueError("Resume Full MVR initialization differs")
        saved_training_config = dict(saved["training_config"])
        saved_training_config.setdefault("max_optimizer_steps", None)
        if saved_training_config != asdict(config):
            raise ValueError("Resume training configuration differs")
        if saved["backbone_model_id"] != args.model_id:
            raise ValueError("Resume backbone model differs")
        if saved.get("vcpc_weight", 0.0) != args.vcpc_weight:
            raise ValueError("Resume VCPC weight differs")
        if saved.get("vcpc_prototype_sha256") != prototype_sha:
            raise ValueError("Resume VCPC prototypes differ")
        if saved.get(
            "thermal_preprocessing",
            thermal_preprocessing_dict(ThermalPreprocessingConfig()),
        ) != thermal_preprocessing_dict(thermal_preprocessing):
            raise ValueError("Resume thermal preprocessing differs")
        if tuple(saved.get("target_scale_factors", (1.0,))) != target_scale_factors:
            raise ValueError("Resume target scale factors differ")
        if bool(saved.get("target_object_crop", False)) != args.target_object_crop:
            raise ValueError("Resume target object-crop setting differs")
        expected_lora = asdict(lora_config) if args.arm == "lora" else None
        if saved["lora_config"] != expected_lora:
            raise ValueError("Resume LoRA configuration differs")
        head.load_state_dict(saved["head_state"], strict=True)
        if args.arm == "lora":
            load_lora_state_dict(backbone, saved["lora_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        history = list(saved["history"])
        completed_epoch = int(saved["completed_epoch"])
        global_step = int(saved["optimizer_steps"])
        runtime = float(saved["runtime_seconds"])
        peak_mps = max(peak_mps, int(saved.get("peak_mps_driver_bytes", 0)))
    else:
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        output.mkdir(parents=True)
        history = []
        run_config = {
            "experiment": "frozen_vs_lora_full_mvr",
            "arm": args.arm,
            "model_id": args.model_id,
            "mvr_layers": list(MVR_LAYERS),
            "training_config": asdict(config),
            "lora_config": asdict(lora_config) if args.arm == "lora" else None,
            "lora_target_modules": target_names,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "target_manifest_sha256": target_manifest_sha,
            "source_manifest": str(args.source_manifest.resolve()) if args.source_manifest else None,
            "source_manifest_sha256": source_manifest_sha,
            "source_training_samples": len(source_dataset) if args.source_manifest else 0,
            "target_training_samples": len(target_dataset),
            "training_samples": len(dataset),
            "allow_missing_visibility": args.allow_missing_visibility,
            "initialization_mode": init_checkpoint.get(
                "initialization_mode", "trained_checkpoint"
            ),
            "initialization_checkpoint": str(
                (args.init_online_checkpoint or args.init_mvr_checkpoint).resolve()
            ) if not args.fresh_mvr_head else None,
            "initialization_checkpoint_sha256": file_digest(
                args.init_online_checkpoint or args.init_mvr_checkpoint
            ) if not args.fresh_mvr_head else None,
            "source_checkpoint_optimizer_steps": init_checkpoint.get(
                "source_checkpoint_optimizer_steps"
            ),
            "source_checkpoint_manifest_sha256": init_checkpoint.get(
                "source_checkpoint_manifest_sha256"
            ),
            "initial_head_sha256": initial_head_sha,
            "initial_checkpoint_epoch": int(init_checkpoint["completed_epoch"]),
            "fcos_initial_sha256": init_checkpoint.get("fcos_initial_sha256"),
            "model_initial_sha256": init_checkpoint.get("model_initial_sha256"),
            "parameter_summary": trainable_parameter_summary(backbone, head),
            "device": str(device),
            "losses": "unchanged mean focal + 2*SmoothL1(log LTRB) + positive-only BCE centerness",
            "scheduler": None,
            "smoke_optimizer_steps": args.smoke_optimizer_steps,
            "vcpc_weight": args.vcpc_weight,
            "vcpc_config": asdict(vcpc_config) if args.vcpc_weight > 0 else None,
            "vcpc_prototypes": str(args.vcpc_prototypes.resolve()) if args.vcpc_prototypes else None,
            "vcpc_prototype_sha256": prototype_sha,
            "target_scale_factors": list(target_scale_factors),
            "target_object_crop": args.target_object_crop,
            "target_crop_config": asdict(crop_config) if args.target_object_crop else None,
            "thermal_preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
            "initialization_mode": init_checkpoint.get(
                "initialization_mode", "trained_checkpoint"
            ),
            "initialization_checkpoint_sha256": (
                file_digest(args.init_online_checkpoint or args.init_mvr_checkpoint)
                if not args.fresh_mvr_head else None
            ),
        }
        (output / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "frozen_vs_lora_full_mvr",
            "arm": args.arm,
            "model_id": args.model_id,
            "mvr_layers": list(MVR_LAYERS),
            "training": asdict(config),
            "dataset_split": "train",
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "target_manifest_sha256": target_manifest_sha,
            "source_manifest_sha256": source_manifest_sha,
            "source_training_samples": len(source_dataset) if args.source_manifest else 0,
            "target_training_samples": len(target_dataset),
            "training_samples": len(dataset),
            "allow_missing_visibility": args.allow_missing_visibility,
            "seed": config.seed,
            "lora": asdict(lora_config) if args.arm == "lora" else None,
            "device": str(device),
            "target_scale_factors": list(target_scale_factors),
            "target_object_crop": args.target_object_crop,
            "thermal_preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
        },
        job_type="train",
    )
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(completed_epoch + 1, config.epochs + 1):
        if config.max_optimizer_steps is not None and global_step >= config.max_optimizer_steps:
            break
        totals = {"loss": 0.0, "detection": 0.0, "classification": 0.0, "box": 0.0, "centerness": 0.0, "vcpc": 0.0}
        domain_totals: dict[str, dict[str, float]] = {
            "source": {"images": 0, "classification": 0.0, "box": 0.0, "centerness": 0.0},
            "target": {"images": 0, "classification": 0.0, "box": 0.0, "centerness": 0.0},
        }
        positives = fallbacks = overwrites = 0
        vcpc_eligible_bags = vcpc_usable_bags = vcpc_positive_patches = vcpc_negative_patches = 0
        sample_keys: list[str] = []
        gradient_snapshots: list[dict[str, Any]] = []
        processed_images = 0
        scale_exposure: dict[str, int] = {}
        crops_applied = crops_rejected = 0
        epoch_steps = 0
        max_grad_norm = 0.0
        clipped_steps = 0
        started = time.perf_counter()
        order = epoch_order(len(dataset), config.seed, epoch)
        for position, index in enumerate(order, start=1):
            item = dataset[int(index)]
            domain = str(item.get("domain", "target"))
            training_image = item["image"]
            training_ground_truth = item["ground_truth"]
            training_image = preprocess_thermal(training_image, thermal_preprocessing)
            resolved_short_side = config.short_side
            if domain == "target":
                sample_key = f"{item['image_id']}|{item['file_name']}"
                factor = deterministic_scale_factor(
                    target_scale_factors,
                    seed=config.seed,
                    epoch=epoch,
                    sample_key=sample_key,
                )
                resolved_short_side = patch_compatible_short_side(config.short_side, factor)
                if args.target_object_crop:
                    training_image, training_ground_truth, crop_stats = object_centric_crop(
                        training_image,
                        training_ground_truth,
                        config=crop_config,
                        seed=config.seed,
                        epoch=epoch,
                        sample_key=sample_key,
                    )
                    crops_applied += int(crop_stats["applied"])
                    crops_rejected += int(not crop_stats["applied"])
                scale_exposure[str(resolved_short_side)] = scale_exposure.get(str(resolved_short_side), 0) + 1
            processed_images += 1
            sample_keys.append(f"{item['image_id']}\t{item['file_name']}")
            context = torch.enable_grad() if args.arm == "lora" else torch.no_grad()
            with context:
                features, info = extract_lora_multilayer_patch_features(
                    training_image, processor, backbone, device,
                    short_side=resolved_short_side, layer_indices=MVR_LAYERS,
                    canonical_final_layer=config.canonical_final_layer,
                )
            classification, box_targets, centerness, positive, stats = build_fcos_targets(
                training_ground_truth, info
            )
            classification = classification.to(device)
            box_targets = box_targets.to(device)
            centerness = centerness.to(device)
            positive = positive.to(device)
            logits, raw_box, center_logits = head(features)
            classification_loss = sigmoid_focal_loss(
                logits.reshape(-1), classification.reshape(-1),
                alpha=config.focal_alpha, gamma=config.focal_gamma,
            )
            box_loss = fcos_box_loss(raw_box, box_targets, positive)
            center_loss = (
                F.binary_cross_entropy_with_logits(center_logits[positive], centerness[positive])
                if positive.any() else center_logits.sum() * 0.0
            )
            detection_loss = classification_loss + config.box_loss_weight * box_loss + center_loss
            if args.vcpc_weight > 0:
                contrastive_loss, contrastive_stats = vcpc_loss(
                    features[-1], item["ground_truth"], info, prototypes, vcpc_config
                )
            else:
                contrastive_loss = features.sum() * 0.0
                contrastive_stats = {
                    "eligible_bags": 0, "usable_bags": 0,
                    "positive_patches": 0, "negative_patches": 0,
                }
            loss = detection_loss + args.vcpc_weight * contrastive_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, item {position}")
            (loss / config.gradient_accumulation).backward()
            totals["loss"] += float(loss.detach().cpu())
            totals["detection"] += float(detection_loss.detach().cpu())
            totals["classification"] += float(classification_loss.detach().cpu())
            totals["box"] += float(box_loss.detach().cpu())
            totals["centerness"] += float(center_loss.detach().cpu())
            totals["vcpc"] += float(contrastive_loss.detach().cpu())
            domain_totals[domain]["images"] += 1
            domain_totals[domain]["classification"] += float(classification_loss.detach().cpu())
            domain_totals[domain]["box"] += float(box_loss.detach().cpu())
            domain_totals[domain]["centerness"] += float(center_loss.detach().cpu())
            vcpc_eligible_bags += int(contrastive_stats["eligible_bags"])
            vcpc_usable_bags += int(contrastive_stats["usable_bags"])
            vcpc_positive_patches += int(contrastive_stats["positive_patches"])
            vcpc_negative_patches += int(contrastive_stats["negative_patches"])
            positives += int(positive.sum())
            fallbacks += int(stats["center_fallbacks"])
            overwrites += int(stats["multi_gt_overwrites"])
            if position % config.gradient_accumulation == 0 or position == len(dataset):
                parameters = [p for group in groups for p in group["params"]]
                group_gradients = gradient_group_summary(groups)
                if not all(item["all_finite"] for item in group_gradients.values()):
                    raise FloatingPointError("Non-finite parameter gradient")
                gradient_snapshots.append(
                    {"optimizer_step": global_step + 1, "groups": group_gradients}
                )
                norm = torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip_norm)
                norm_value = float(norm.detach().cpu())
                if not math.isfinite(norm_value):
                    raise FloatingPointError("Non-finite gradient norm")
                max_grad_norm = max(max_grad_norm, norm_value)
                clipped_steps += int(norm_value > config.gradient_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                epoch_steps += 1
                if (
                    global_step % args.wandb_log_every_steps == 0
                    or position == len(dataset)
                ):
                    tracker.log_training_step(
                        optimizer_step=global_step,
                        epoch=float(epoch),
                        total_loss=float(loss.detach().cpu()),
                        classification_loss=float(classification_loss.detach().cpu()),
                        regression_loss=float(box_loss.detach().cpu()),
                        centerness_loss=float(center_loss.detach().cpu()),
                        learning_rate=float(optimizer.param_groups[-1]["lr"]),
                        gradient_norm=norm_value,
                        source_loss=(
                            float(detection_loss.detach().cpu())
                            if domain == "source"
                            else None
                        ),
                        target_loss=(
                            float(detection_loss.detach().cpu())
                            if domain == "target"
                            else None
                        ),
                        training_exposure=processed_images,
                        unique_image_exposure=len(set(sample_keys)),
                        memory_bytes=device_memory_bytes(device),
                    )
                if config.max_optimizer_steps is not None and global_step >= config.max_optimizer_steps:
                    break
                if (
                    args.smoke_optimizer_steps is not None
                    and global_step >= args.smoke_optimizer_steps
                ):
                    break
            if device.type == "mps":
                peak_mps = max(peak_mps, mps_driver_memory())
        synchronize(device)
        elapsed = time.perf_counter() - started
        runtime += elapsed
        count = processed_images
        row = {
            "epoch": epoch,
            "loss": totals["loss"] / count,
            "detection_loss": totals["detection"] / count,
            "classification_loss": totals["classification"] / count,
            "box_loss": totals["box"] / count,
            "centerness_loss": totals["centerness"] / count,
            "vcpc_loss": totals["vcpc"] / count,
            "weighted_vcpc_loss": args.vcpc_weight * totals["vcpc"] / count,
            "vcpc_eligible_bags": vcpc_eligible_bags,
            "vcpc_usable_bags": vcpc_usable_bags,
            "vcpc_positive_patches": vcpc_positive_patches,
            "vcpc_negative_patches": vcpc_negative_patches,
            "positive_cells": positives,
            "center_fallbacks": fallbacks,
            "multi_gt_overwrites": overwrites,
            "optimizer_steps_epoch": epoch_steps,
            "optimizer_steps_total": global_step,
            "processed_images": processed_images,
            "epoch_complete": processed_images == len(dataset),
            "optimizer_budget_complete": (
                config.max_optimizer_steps is not None and global_step >= config.max_optimizer_steps
            ),
            "max_pre_clip_gradient_norm": max_grad_norm,
            "clipped_steps": clipped_steps,
            "sample_order_sha256": hashlib.sha256("\n".join(sample_keys).encode()).hexdigest(),
            "runtime_seconds": elapsed,
            "target_scale_exposure": scale_exposure,
            "target_crops_applied": crops_applied,
            "target_crops_not_applied": crops_rejected,
            "peak_mps_driver_bytes": peak_mps,
            "gradient_snapshots": gradient_snapshots,
            "vcpc_weight": args.vcpc_weight,
            "vcpc_config": asdict(vcpc_config) if args.vcpc_weight > 0 else None,
            "vcpc_prototype_sha256": prototype_sha,
            "target_scale_factors": list(target_scale_factors),
            "target_object_crop": args.target_object_crop,
            "target_crop_config": asdict(crop_config) if args.target_object_crop else None,
            "thermal_preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
            "initialization_mode": init_checkpoint.get(
                "initialization_mode", "trained_checkpoint"
            ),
            "fcos_initial_sha256": init_checkpoint.get("fcos_initial_sha256"),
            "model_initial_sha256": init_checkpoint.get("model_initial_sha256"),
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        row["domain_losses"] = {
            domain: {
                "images": int(values["images"]),
                "classification_loss": values["classification"] / max(1, values["images"]),
                "box_loss": values["box"] / max(1, values["images"]),
                "centerness_loss": values["centerness"] / max(1, values["images"]),
            }
            for domain, values in domain_totals.items() if values["images"]
        }
        history.append(row)
        tracked_row = {
            key: value for key, value in row.items() if key != "gradient_snapshots"
        }
        tracker.log(
            {
                "train": tracked_row,
                "optimizer": {
                    group.get("name", f"group_{index}"): group["lr"]
                    for index, group in enumerate(optimizer.param_groups)
                },
                "system": {"peak_mps_driver_bytes": peak_mps},
            },
            # Optimizer-step metrics and epoch summaries share one W&B step
            # axis.  Using the epoch number here can move backwards after
            # detailed optimizer logging and W&B will discard the summary.
            step=global_step,
        )
        payload = {
            "format_version": 1,
            "experiment": "frozen_vs_lora_full_mvr",
            "arm": args.arm,
            "backbone_model_id": args.model_id,
            "head": "mvr_fcos",
            "head_state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
            "lora_config": asdict(lora_config) if args.arm == "lora" else None,
            "lora_target_modules": target_names,
            "lora_state": lora_state_dict(backbone) if args.arm == "lora" else {},
            "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch,
            "optimizer_steps": global_step,
            "training_config": asdict(config),
            "manifest_sha256": manifest_sha,
            "initial_head_sha256": initial_head_sha,
            "history": history,
            "runtime_seconds": runtime,
            "peak_mps_driver_bytes": peak_mps,
            "parameter_summary": trainable_parameter_summary(backbone, head),
            "smoke_test": args.smoke_optimizer_steps is not None,
            "processed_images": processed_images,
            "gradient_snapshots": gradient_snapshots,
            "vcpc_weight": args.vcpc_weight,
            "vcpc_config": asdict(vcpc_config) if args.vcpc_weight > 0 else None,
            "vcpc_prototype_sha256": prototype_sha,
            "target_scale_factors": list(target_scale_factors),
            "target_object_crop": args.target_object_crop,
            "target_crop_config": asdict(crop_config) if args.target_object_crop else None,
            "thermal_preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
            "initialization_mode": init_checkpoint.get(
                "initialization_mode", "trained_checkpoint"
            ),
            "initialization_checkpoint_sha256": (
                file_digest(args.init_online_checkpoint or args.init_mvr_checkpoint)
                if not args.fresh_mvr_head else None
            ),
            "source_checkpoint_optimizer_steps": init_checkpoint.get(
                "source_checkpoint_optimizer_steps"
            ),
            "source_checkpoint_manifest_sha256": init_checkpoint.get(
                "source_checkpoint_manifest_sha256"
            ),
        }
        if args.smoke_optimizer_steps is not None:
            atomic_torch_save(payload, output / "smoke.pt")
            summary = {
                "status": "completed_smoke_test",
                "arm": args.arm,
                "requested_optimizer_steps": args.smoke_optimizer_steps,
                "training_config": asdict(config),
                "parameter_summary": trainable_parameter_summary(backbone, head),
                "result": row,
                "artifact": str((output / "smoke.pt").resolve()),
            }
            (output / "smoke_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            tracker.update_summary({"train/final": row})
            tracker.finish()
            print(json.dumps(summary, indent=2), flush=True)
            return
        atomic_torch_save(payload, latest)
        atomic_torch_save(payload, output / f"epoch_{epoch:03d}.pt")
        (output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(tracked_row), flush=True)
        if row["optimizer_budget_complete"]:
            break
    if not history:
        tracker.finish()
        raise RuntimeError("No epoch was executed; increase --epochs or use the existing final checkpoint")
    atomic_torch_save(torch.load(latest, map_location="cpu", weights_only=False), output / "final.pt")
    tracker.update_summary({"train/final": history[-1]})
    tracker.finish()
    print(f"Saved completed {args.arm} checkpoint to {output / 'final.pt'}")


if __name__ == "__main__":
    main()
