#!/usr/bin/env python3
"""Train resumable matched frozen-DINOv3 baseline or MVR FCOS readout."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    DINOv3FCOSHead,
    DINOv3MVRFCOSHead,
    DINOv3MVRNativeFCOSHead,
    DINOv3NNUNetMVRFCOSHead,
    DINOv3UNetMVRFCOSHead,
    annotations_to_ground_truth,
    build_fcos_targets,
    build_fcos_targets_with_visibility,
    build_fcos_targets_with_regression_mask,
    cache_path_for_file,
    balanced_mvr_branch_dim,
    load_feature_cache,
    load_mvr_feature_cache,
    select_cached_mvr_layers,
)
from scripts.train_dinov3_detector_head import (
    fcos_box_loss,
    fcos_centerness_loss,
)
from forestpersons.training_sampling import (
    deterministic_epoch_indices,
    exposure_statistics,
    load_sampling_plan,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.visibility_training import (
    load_visibility_loss_plan,
    visibility_weighted_sigmoid_focal_loss,
)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    box_loss_weight: float = 2.0
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    gradient_clip_norm: float = 5.0
    seed: int = 20261012


class CachedReadoutDataset:
    def __init__(
        self,
        root: Path,
        split: str,
        manifest: Path,
        final_cache_root: Path,
        mvr_cache_root: Path | None,
        arm: str,
        limit: int | None = None,
        regression_assignment: str = "all",
        regression_topk_per_gt: int = 4,
        mvr_layers: tuple[int, ...] = (3, 6, 9, 12),
    ) -> None:
        dataset = ForestPersonsDataset(root, split=split)
        by_id = {int(sample.image_id): sample for sample in dataset.samples}
        items = json.loads(manifest.read_text(encoding="utf-8"))["images"]
        self.samples = []
        for item in items:
            image_id = int(item["image_id"])
            sample = by_id[image_id]
            if sample.file_name != item["file_name"]:
                raise ValueError(f"Filename mismatch for image_id {image_id}")
            self.samples.append(sample)
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            self.samples = self.samples[:limit]
        self.final_cache_root = final_cache_root
        self.mvr_cache_root = mvr_cache_root
        self.arm = arm
        self.regression_assignment = regression_assignment
        self.regression_topk_per_gt = regression_topk_per_gt
        self.mvr_layers = mvr_layers

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        final, info = load_feature_cache(
            cache_path_for_file(self.final_cache_root, sample.file_name)
        )
        if self.arm == "baseline":
            features = final
        else:
            if self.mvr_cache_root is None:
                raise ValueError("MVR cache root is required for the MVR arm")
            intermediate, mvr_info, layers = load_mvr_feature_cache(
                cache_path_for_file(self.mvr_cache_root, sample.file_name)
            )
            if layers != (3, 6, 9) or mvr_info != info:
                raise ValueError(f"MVR cache mismatch for {sample.file_name}")
            features = select_cached_mvr_layers(
                intermediate, final, layers, self.mvr_layers
            )
        ground_truth = annotations_to_ground_truth(sample.annotations)
        if self.regression_assignment == "all":
            target_stride = 8 if self.arm in {"unet", "nnunet"} else 16
            classification, boxes, centerness, positive, owner_visibility, stats = build_fcos_targets_with_visibility(
                ground_truth, info, stride=target_stride
            )
            regression_positive = positive
        elif self.regression_assignment == "central_topk":
            _, _, _, _, owner_visibility, _ = build_fcos_targets_with_visibility(
                ground_truth, info
            )
            (
                classification,
                boxes,
                centerness,
                positive,
                regression_positive,
                stats,
            ) = build_fcos_targets_with_regression_mask(
                ground_truth,
                info,
                regression_topk_per_gt=self.regression_topk_per_gt,
            )
        else:
            raise ValueError(f"Unsupported regression assignment: {self.regression_assignment}")
        return {
            "features": features,
            "classification": classification,
            "boxes": boxes,
            "centerness": centerness,
            "positive": positive,
            "regression_positive": regression_positive,
            "owner_visibility": owner_visibility,
            "stats": stats,
        }


def epoch_order(length: int, seed: int, epoch: int) -> torch.Tensor:
    return torch.randperm(length, generator=torch.Generator().manual_seed(seed + epoch))


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box_predictor_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return only the final FCOS L/T/R/B predictor parameters."""

    fcos = model.fcos if hasattr(model, "fcos") else model
    return list(fcos.box.parameters())


def gradient_norm(parameters: list[torch.nn.Parameter]) -> float:
    squared = torch.zeros((), dtype=torch.float64)
    for parameter in parameters:
        if parameter.grad is not None:
            squared += parameter.grad.detach().cpu().double().pow(2).sum()
    return float(squared.sqrt())


def measure_box_loss_gradient_norm(
    model: torch.nn.Module,
    dataset: "CachedReadoutDataset",
    indices: list[int],
    device: torch.device,
    loss_type: str,
) -> float:
    """Measure an average training-only box-predictor gradient deterministically."""

    if not indices:
        raise ValueError("At least one gradient-matching sample is required")
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    for index in indices:
        item = dataset[index]
        features = item["features"].to(device)
        targets = item["boxes"].to(device)
        positive = item.get("regression_positive", item["positive"]).to(device)
        _class_logits, raw_box, _center_logits = model(features)
        (fcos_box_loss(raw_box, targets, positive, loss_type=loss_type) / len(indices)).backward()
    norm = gradient_norm(box_predictor_parameters(model))
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    if not np.isfinite(norm) or norm <= 0.0:
        raise FloatingPointError(f"Invalid {loss_type} box-predictor gradient norm: {norm}")
    return norm


def validate_sample_count(actual: int, expected: int) -> None:
    if actual != expected:
        raise ValueError(f"Expected {expected} training samples, found {actual}")


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_model(
    arm: str,
    fcos_state: dict[str, torch.Tensor],
    tower_mode: str = "shared",
    mvr_layers: tuple[int, ...] = (3, 6, 9, 12),
    mvr_branch_dim: int = 64,
) -> torch.nn.Module:
    if arm == "baseline":
        model = DINOv3FCOSHead(tower_mode=tower_mode)
        if tower_mode == "shared":
            model.load_state_dict(fcos_state)
        else:
            result = model.load_state_dict(fcos_state, strict=False)
            if result.unexpected_keys or not all(
                key.startswith("regression.") for key in result.missing_keys
            ):
                raise ValueError("Unexpected decoupled baseline initialization mismatch")
            model.regression.load_state_dict(model.shared.state_dict())
        return model
    if arm == "mvr_native":
        if tower_mode != "shared":
            raise ValueError("Decoupled towers are supported only for baseline/full MVR")
        model = DINOv3MVRNativeFCOSHead(
            layer_count=len(mvr_layers), branch_dim=mvr_branch_dim
        )
    elif arm == "mvr":
        model = DINOv3MVRFCOSHead(
            layer_count=len(mvr_layers), branch_dim=mvr_branch_dim,
            tower_mode=tower_mode,
        )
    elif arm == "unet":
        if tower_mode != "shared":
            raise ValueError("The U-Net pilot preserves the canonical shared FCOS tower")
        model = DINOv3UNetMVRFCOSHead()
    elif arm == "nnunet":
        if tower_mode != "shared":
            raise ValueError("The nnU-Net pilot preserves the canonical shared FCOS tower")
        model = DINOv3NNUNetMVRFCOSHead()
    else:
        raise ValueError(f"Unsupported arm: {arm}")
    if tower_mode == "shared":
        model.fcos.load_state_dict(fcos_state)
    else:
        result = model.fcos.load_state_dict(fcos_state, strict=False)
        if result.unexpected_keys or not all(
            key.startswith("regression.") for key in result.missing_keys
        ):
            raise ValueError("Unexpected decoupled FCOS initialization mismatch")
        model.fcos.regression.load_state_dict(model.fcos.shared.state_dict())
    return model


def initialize_from_mvr_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    tower_mode: str,
) -> dict[str, Any]:
    """Load a trained shared Full-MVR checkpoint into a matched pilot model."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "mvr":
        raise ValueError(f"Initialization checkpoint is not Full MVR: {checkpoint_path}")
    source_mode = checkpoint.get("tower_mode", "shared")
    if source_mode != "shared":
        raise ValueError("Pilot initialization must come from a shared-tower checkpoint")
    state = checkpoint["model_state"]
    if isinstance(model, (DINOv3UNetMVRFCOSHead, DINOv3NNUNetMVRFCOSHead)):
        source_model = DINOv3MVRFCOSHead()
        source_model.load_state_dict(state, strict=True)
        model.readout.load_state_dict(source_model.readout.state_dict(), strict=True)
        model.fcos.load_state_dict(source_model.fcos.state_dict(), strict=True)
    elif tower_mode == "shared":
        model.load_state_dict(state, strict=True)
    else:
        result = model.load_state_dict(state, strict=False)
        expected = {key for key in model.state_dict() if ".regression." in key}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError(
                f"Decoupled initialization mismatch: missing={result.missing_keys}, "
                f"unexpected={result.unexpected_keys}"
            )
        model.fcos.regression.load_state_dict(model.fcos.shared.state_dict())
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("baseline", "mvr_native", "mvr", "unet", "nnunet"), required=True
    )
    parser.add_argument(
        "--tower-mode",
        choices=("shared", "decoupled"),
        default="shared",
        help="Optional FCOS tower split; shared preserves all historical behavior",
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Optional trained shared Full-MVR checkpoint used to initialize a continuation",
    )
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path)
    parser.add_argument(
        "--mvr-layers",
        default="3,6,9,12",
        help="Ordered cached DINOv3 blocks for MVR; available blocks are 3,6,9,12",
    )
    parser.add_argument(
        "--mvr-aggregate-channels", type=int, default=256,
        help="Fixed total projected width divided evenly across selected layers",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--box-loss-weight", type=float, default=2.0)
    parser.add_argument(
        "--regression-loss",
        choices=("smooth_l1_log", "giou", "ciou"),
        default="smooth_l1_log",
        help=(
            "Box objective; the default exactly preserves historical MVR training. "
            "IoU-family alternatives use deterministic training-only gradient matching."
        ),
    )
    parser.add_argument(
        "--regression-assignment",
        choices=("all", "central_topk"),
        default="all",
        help="Cells used by box/centerness losses; classification assignment is unchanged",
    )
    parser.add_argument(
        "--centerness-target",
        choices=("geometry", "predicted_iou"),
        default="geometry",
        help="Target for the existing centerness output; geometry preserves historical behavior",
    )
    parser.add_argument(
        "--regression-topk-per-gt",
        type=int,
        default=4,
        help="Final-owned central cells retained by --regression-assignment central_topk",
    )
    parser.add_argument(
        "--gradient-match-samples",
        type=int,
        default=64,
        help=(
            "Training-only samples used to match an IoU-family loss's "
            "box-predictor gradient scale"
        ),
    )
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--expected-samples", type=int, default=5000)
    parser.add_argument(
        "--wandb-log-every-steps",
        type=int,
        default=25,
        help="Log detailed optimizer-step metrics every N steps",
    )
    parser.add_argument("--limit", type=int, help="Smoke-only deterministic manifest prefix")
    parser.add_argument(
        "--sampling-config",
        type=Path,
        help="Optional visibility-aware or hard-example sampling JSON; omitted preserves baseline behavior",
    )
    parser.add_argument(
        "--visibility-classification-config",
        type=Path,
        help="Optional normalized positive-only visibility weighting JSON",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("."),
        help="Root used to resolve relative artifact paths inside sampling configs",
    )
    parser.add_argument("--resume", action="store_true")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    try:
        mvr_layers = tuple(int(value) for value in args.mvr_layers.split(","))
    except ValueError as error:
        raise ValueError("--mvr-layers must be a comma-separated integer list") from error
    if not mvr_layers or len(set(mvr_layers)) != len(mvr_layers):
        raise ValueError("--mvr-layers must be non-empty and contain no duplicates")
    if any(layer not in {3, 6, 9, 12} for layer in mvr_layers):
        raise ValueError("--mvr-layers supports only blocks 3,6,9,12")
    mvr_branch_dim = balanced_mvr_branch_dim(
        len(mvr_layers), args.mvr_aggregate_channels
    )

    if args.arm != "baseline" and args.mvr_cache_root is None:
        raise ValueError(f"--mvr-cache-root is required for --arm {args.arm}")
    if args.tower_mode == "decoupled" and args.arm in {"mvr_native", "unet", "nnunet"}:
        raise ValueError("Decoupled towers are not implemented for mvr_native")
    device = select_device(args.device)
    config = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        box_loss_weight=args.box_loss_weight,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        gradient_clip_norm=args.gradient_clip,
        seed=args.seed,
    )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    canonical_fcos = DINOv3FCOSHead()
    fcos_state = copy.deepcopy(canonical_fcos.state_dict())
    fcos_sha = state_digest(fcos_state)
    model = make_model(
        args.arm, fcos_state, args.tower_mode, mvr_layers, mvr_branch_dim
    )
    source_checkpoint = None
    initial_checkpoint_sha = None
    if args.initial_checkpoint is not None:
        source_checkpoint = initialize_from_mvr_checkpoint(
            model, args.initial_checkpoint, args.tower_mode
        )
        initial_checkpoint_sha = file_digest(args.initial_checkpoint)
    model = model.to(device)
    model_initial_sha = state_digest(model.state_dict())
    parameter_counts = {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    dataset = CachedReadoutDataset(
        args.root,
        "train",
        args.manifest,
        args.final_cache_root,
        args.mvr_cache_root,
        args.arm,
        args.limit,
        args.regression_assignment,
        args.regression_topk_per_gt,
        mvr_layers,
    )
    validate_sample_count(len(dataset), args.expected_samples)
    manifest_sha = file_digest(args.manifest)
    sampling_plan = load_sampling_plan(args.sampling_config, dataset.samples, args.artifact_root)
    visibility_loss_plan = load_visibility_loss_plan(args.visibility_classification_config)
    visibility_positive_normalizer = 1.0
    if visibility_loss_plan.enabled:
        expected_raw_sum = 0.0
        expected_positive_count = 0.0
        for index in range(len(dataset)):
            target = dataset[index]
            positive = target["classification"] > 0.5
            owner = target["owner_visibility"]
            raw = torch.full_like(target["classification"], visibility_loss_plan.missing_weight)
            for visibility, weight in visibility_loss_plan.weights.items():
                raw = torch.where(owner == visibility, float(weight), raw)
            sampling_weight = (
                1.0
                if sampling_plan.weights is None
                else float(sampling_plan.weights[index])
            )
            expected_raw_sum += sampling_weight * float(raw[positive].sum())
            expected_positive_count += sampling_weight * int(positive.sum())
        if expected_positive_count == 0:
            raise ValueError("Visibility weighting requires at least one positive FCOS location")
        visibility_positive_normalizer = expected_raw_sum / expected_positive_count
    if sampling_plan.draws_per_epoch != len(dataset):
        raise ValueError(
            "Controlled comparison requires draws_per_epoch to equal the training-set size"
        )
    sampling_config_sha = (
        file_digest(args.sampling_config) if args.sampling_config is not None else None
    )
    visibility_loss_config_sha = (
        file_digest(args.visibility_classification_config)
        if args.visibility_classification_config is not None
        else None
    )
    sampling_plan_sha = hashlib.sha256(
        json.dumps(sampling_plan.source, sort_keys=True).encode("utf-8")
    ).hexdigest()

    output = args.output_dir.resolve()
    latest = output / "last.pt"
    resolved_box_loss_weight = float(config.box_loss_weight)
    gradient_scale_match = None
    if args.resume:
        if not latest.is_file():
            raise FileNotFoundError(latest)
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        if checkpoint["arm"] != args.arm or checkpoint["fcos_initial_sha256"] != fcos_sha:
            raise ValueError("Resume checkpoint arm or matched FCOS initialization differs")
        expected_layers = list(mvr_layers) if args.arm != "baseline" else [12]
        saved_layers = checkpoint.get("mvr_layers")
        if saved_layers is not None and list(saved_layers) != expected_layers:
            raise ValueError(
                f"Resume checkpoint mvr_layers differs: saved={saved_layers} expected={expected_layers}"
            )
        expected_branch_dim = mvr_branch_dim if args.arm != "baseline" else None
        saved_branch_dim = checkpoint.get("mvr_branch_dim")
        if saved_branch_dim is not None and saved_branch_dim != expected_branch_dim:
            raise ValueError(
                f"Resume checkpoint mvr_branch_dim differs: saved={saved_branch_dim} expected={expected_branch_dim}"
            )
        if checkpoint.get("tower_mode", "shared") != args.tower_mode:
            raise ValueError("Resume checkpoint tower mode differs")
        if checkpoint.get("initial_checkpoint_sha256") != initial_checkpoint_sha:
            raise ValueError("Resume checkpoint source initialization differs")
        if checkpoint.get("model_initial_sha256", model_initial_sha) != model_initial_sha:
            raise ValueError("Resume checkpoint full model initialization differs")
        if checkpoint.get("manifest_sha256", manifest_sha) != manifest_sha:
            raise ValueError("Resume checkpoint manifest differs")
        if int(checkpoint.get("training_samples", len(dataset))) != len(dataset):
            raise ValueError("Resume checkpoint training sample count differs")
        if checkpoint.get("sampling_config_sha256") != sampling_config_sha:
            raise ValueError("Resume checkpoint sampling configuration differs")
        if checkpoint.get("visibility_loss_config_sha256") != visibility_loss_config_sha:
            raise ValueError("Resume checkpoint visibility-loss configuration differs")
        if float(
            checkpoint.get("visibility_positive_normalizer", visibility_positive_normalizer)
        ) != float(visibility_positive_normalizer):
            raise ValueError("Resume checkpoint visibility-loss normalizer differs")
        if checkpoint.get("regression_loss", "smooth_l1_log") != args.regression_loss:
            raise ValueError("Resume checkpoint regression loss differs")
        if checkpoint.get("regression_assignment", "all") != args.regression_assignment:
            raise ValueError("Resume checkpoint regression assignment differs")
        if int(checkpoint.get("regression_topk_per_gt", 4)) != args.regression_topk_per_gt:
            raise ValueError("Resume checkpoint regression top-k differs")
        if checkpoint.get("centerness_target", "geometry") != args.centerness_target:
            raise ValueError("Resume checkpoint centerness target differs")
        saved_sampling_plan_sha = checkpoint.get("sampling_plan_sha256")
        if saved_sampling_plan_sha is not None and saved_sampling_plan_sha != sampling_plan_sha:
            raise ValueError("Resume checkpoint resolved sampling plan differs")
        if args.sampling_config is not None and saved_sampling_plan_sha is None:
            raise ValueError("Resume checkpoint lacks the required sampling-plan digest")
        saved = checkpoint["training_config"]
        for key, value in asdict(config).items():
            if key != "epochs" and saved[key] != value:
                raise ValueError(f"Resume configuration differs for {key}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        history = checkpoint["history"]
        start_epoch = int(checkpoint["completed_epoch"]) + 1
        runtime = float(checkpoint.get("runtime_seconds", 0.0))
        peak_mps = int(checkpoint.get("peak_mps_driver_bytes", 0))
        resolved_box_loss_weight = float(
            checkpoint.get("resolved_box_loss_weight", config.box_loss_weight)
        )
        gradient_scale_match = checkpoint.get("gradient_scale_match")
    else:
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        if args.gradient_match_samples <= 0:
            raise ValueError("--gradient-match-samples must be positive")
        if args.regression_loss in {"giou", "ciou"}:
            matching_count = min(args.gradient_match_samples, len(dataset))
            matching_indices = deterministic_epoch_indices(
                len(dataset), config.seed, 1, sampling_plan
            )[:matching_count].tolist()
            smooth_norm = measure_box_loss_gradient_norm(
                model, dataset, matching_indices, device, "smooth_l1_log"
            )
            alternative_norm = measure_box_loss_gradient_norm(
                model, dataset, matching_indices, device, args.regression_loss
            )
            resolved_box_loss_weight = (
                config.box_loss_weight * smooth_norm / alternative_norm
            )
            gradient_scale_match = {
                "scope": "final FCOS LTRB predictor weight and bias",
                "selection": "first samples in deterministic epoch-1 training order",
                "samples": matching_count,
                "sample_indices": matching_indices,
                "smooth_l1_log_gradient_norm": smooth_norm,
                f"{args.regression_loss}_gradient_norm": alternative_norm,
                "alternative_loss": args.regression_loss,
                "alternative_gradient_norm": alternative_norm,
                "base_box_loss_weight": config.box_loss_weight,
                "resolved_box_loss_weight": resolved_box_loss_weight,
            }
        output.mkdir(parents=True)
        history = []
        start_epoch = 1
        runtime = 0.0
        peak_mps = 0
        (output / "run_config.json").write_text(
            json.dumps(
                {
                    "arm": args.arm,
                    "tower_mode": args.tower_mode,
                    "training_config": asdict(config),
                    "regression_loss": args.regression_loss,
                    "regression_assignment": args.regression_assignment,
                    "regression_topk_per_gt": args.regression_topk_per_gt,
                    "centerness_target": args.centerness_target,
                    "resolved_box_loss_weight": resolved_box_loss_weight,
                    "gradient_scale_match": gradient_scale_match,
                    "manifest": str(args.manifest.resolve()),
                    "manifest_sha256": manifest_sha,
                    "training_samples": len(dataset),
                    "sampling": sampling_plan.source,
                    "sampling_config": (
                        str(args.sampling_config.resolve()) if args.sampling_config else None
                    ),
                    "sampling_config_sha256": sampling_config_sha,
                    "sampling_plan_sha256": sampling_plan_sha,
                    "visibility_classification": visibility_loss_plan.source,
                    "visibility_loss_config": (
                        str(args.visibility_classification_config.resolve())
                        if args.visibility_classification_config else None
                    ),
                    "visibility_loss_config_sha256": visibility_loss_config_sha,
                    "visibility_positive_normalizer": visibility_positive_normalizer,
                    "final_cache_root": str(args.final_cache_root.resolve()),
                    "mvr_cache_root": str(args.mvr_cache_root.resolve()) if args.mvr_cache_root else None,
                    "fcos_initial_sha256": fcos_sha,
                    "model_initial_sha256": model_initial_sha,
                    "initial_checkpoint": (
                        str(args.initial_checkpoint.resolve())
                        if args.initial_checkpoint is not None
                        else None
                    ),
                    "initial_checkpoint_sha256": initial_checkpoint_sha,
                    "initial_checkpoint_completed_epoch": (
                        source_checkpoint.get("completed_epoch")
                        if source_checkpoint is not None
                        else None
                    ),
                    "parameter_counts": parameter_counts,
                    "mvr_layers": list(mvr_layers) if args.arm != "baseline" else [12],
                    "mvr_branch_dim": mvr_branch_dim if args.arm != "baseline" else None,
                    "mvr_aggregate_channels": (
                        args.mvr_aggregate_channels if args.arm != "baseline" else None
                    ),
                    "readout": {
                        "baseline": "final_layer_only",
                        "mvr_native": "selected_layers_native_only",
                    "mvr": "selected_layers_native_fine_coarse",
                    "unet": "full_mvr_bottleneck_with_blocks_3_6_9_stride8_skips",
                    "nnunet": "progressive_full_mvr_nnunet_inspired_stride8_decoder",
                    }[args.arm],
                },
                indent=2,
            )
            + "\n"
        )

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "frozen_dinov3_mvr_fcos",
            "arm": args.arm,
            "tower_mode": args.tower_mode,
            "training": asdict(config),
            "dataset_split": "train",
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "training_samples": len(dataset),
            "seed": config.seed,
            "regression_loss": args.regression_loss,
            "regression_assignment": args.regression_assignment,
            "centerness_target": args.centerness_target,
            "visibility_classification": visibility_loss_plan.source,
            "visibility_positive_normalizer": visibility_positive_normalizer,
            "mvr_layers": list(mvr_layers) if args.arm != "baseline" else [12],
            "mvr_branch_dim": mvr_branch_dim if args.arm != "baseline" else None,
            "feature_stride": 8 if args.arm in {"unet", "nnunet"} else 16,
            "device": str(device),
        },
        job_type="train",
    )
    globally_seen_indices: set[int] = set()
    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        totals = {
            "loss": 0.0,
            "classification": 0.0,
            "classification_unweighted": 0.0,
            "box": 0.0,
            "weighted_box": 0.0,
            "centerness": 0.0,
        }
        center_target_sum = 0.0
        center_target_count = 0
        center_target_min = float("inf")
        center_target_max = float("-inf")
        positives = regression_positives = center_fallbacks = overwrites = 0
        raw_weight_sum = effective_weight_sum = 0.0
        weighted_positive_count = 0
        started = time.perf_counter()
        epoch_indices = deterministic_epoch_indices(
            len(dataset), config.seed, epoch, sampling_plan
        )
        exposure = exposure_statistics(dataset.samples, epoch_indices.tolist())
        for position, index in enumerate(epoch_indices, start=1):
            globally_seen_indices.add(int(index))
            item = dataset[int(index)]
            features = item["features"].to(device)
            classification = item["classification"].to(device)
            box_targets = item["boxes"].to(device)
            centerness = item["centerness"].to(device)
            positive = item["positive"].to(device)
            regression_positive = item["regression_positive"].to(device)
            owner_visibility = item["owner_visibility"].to(device)
            class_logits, raw_box, center_logits = model(features)
            classification_loss, unweighted_classification_loss, weight_stats = visibility_weighted_sigmoid_focal_loss(
                class_logits.reshape(-1),
                classification.reshape(-1),
                owner_visibility.reshape(-1),
                visibility_loss_plan,
                alpha=config.focal_alpha,
                gamma=config.focal_gamma,
                positive_normalizer=visibility_positive_normalizer,
            )
            box_loss = fcos_box_loss(
                raw_box, box_targets, regression_positive, loss_type=args.regression_loss
            )
            center_loss, center_target_stats = fcos_centerness_loss(
                center_logits,
                centerness,
                raw_box,
                box_targets,
                regression_positive,
                target_type=args.centerness_target,
            )
            weighted_box_loss = resolved_box_loss_weight * box_loss
            loss = classification_loss + weighted_box_loss + center_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip_norm
            )
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += float(classification_loss.detach().cpu())
            totals["classification_unweighted"] += float(
                unweighted_classification_loss.detach().cpu()
            )
            totals["box"] += float(box_loss.detach().cpu())
            totals["weighted_box"] += float(weighted_box_loss.detach().cpu())
            totals["centerness"] += float(center_loss.detach().cpu())
            target_count = int(center_target_stats["count"])
            if target_count:
                center_target_sum += float(center_target_stats["mean"]) * target_count
                center_target_count += target_count
                center_target_min = min(center_target_min, float(center_target_stats["min"]))
                center_target_max = max(center_target_max, float(center_target_stats["max"]))
            positives += int(positive.sum())
            regression_positives += int(regression_positive.sum())
            center_fallbacks += int(item["stats"]["center_fallbacks"])
            overwrites += int(item["stats"]["multi_gt_overwrites"])
            raw_weight_sum += weight_stats["raw_positive_sum"]
            effective_weight_sum += weight_stats["effective_positive_sum"]
            weighted_positive_count += int(weight_stats["positive_count"])
            optimizer_step = (epoch - 1) * len(epoch_indices) + position
            if (
                optimizer_step % args.wandb_log_every_steps == 0
                or position == len(epoch_indices)
            ):
                tracker.log_training_step(
                    optimizer_step=optimizer_step,
                    epoch=float(epoch),
                    total_loss=float(loss.detach().cpu()),
                    classification_loss=float(classification_loss.detach().cpu()),
                    regression_loss=float(box_loss.detach().cpu()),
                    centerness_loss=float(center_loss.detach().cpu()),
                    learning_rate=float(optimizer.param_groups[0]["lr"]),
                    gradient_norm=float(gradient_norm.detach().cpu()),
                    training_exposure=optimizer_step,
                    unique_image_exposure=len(globally_seen_indices),
                    memory_bytes=(
                        int(torch.mps.driver_allocated_memory())
                        if device.type == "mps"
                        else None
                    ),
                )
            if device.type == "mps":
                peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        runtime += elapsed
        row = {
            "epoch": epoch,
            **{key: value / len(dataset) for key, value in totals.items()},
            "positive_cells": positives,
            "regression_positive_cells": regression_positives,
            "centerness_target": args.centerness_target,
            "centerness_target_distribution": {
                "count": center_target_count,
                "mean": center_target_sum / center_target_count if center_target_count else 0.0,
                "min": center_target_min if center_target_count else 0.0,
                "max": center_target_max if center_target_count else 0.0,
            },
            "center_fallbacks": center_fallbacks,
            "multi_gt_overwrites": overwrites,
            "sampling_strategy": sampling_plan.strategy,
            "sampling_exposure": exposure,
            "visibility_loss_weighting": {
                "enabled": visibility_loss_plan.enabled,
                "dataset_positive_normalizer": visibility_positive_normalizer,
                "raw_positive_weight_mean": raw_weight_sum / weighted_positive_count,
                "effective_positive_weight_mean": effective_weight_sum / weighted_positive_count,
            },
            "runtime_seconds": elapsed,
        }
        history.append(row)
        tracker.log(
            {
                "train": row,
                "optimizer": {"learning_rate": optimizer.param_groups[0]["lr"]},
                "system": {"peak_mps_driver_bytes": peak_mps},
            },
            step=epoch,
        )
        payload = {
            "format_version": 1,
            "arm": args.arm,
            "tower_mode": args.tower_mode,
            "head": {
                "baseline": "fcos",
                "mvr_native": "mvr_native_fcos",
                "mvr": "mvr_fcos",
                "unet": "unet_mvr_fcos",
                "nnunet": "nnunet_mvr_fcos",
            }[args.arm],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch,
            "training_config": asdict(config),
            "regression_loss": args.regression_loss,
            "regression_assignment": args.regression_assignment,
            "regression_topk_per_gt": args.regression_topk_per_gt,
            "centerness_target": args.centerness_target,
            "resolved_box_loss_weight": resolved_box_loss_weight,
            "gradient_scale_match": gradient_scale_match,
            "history": history,
            "fcos_initial_sha256": fcos_sha,
            "model_initial_sha256": model_initial_sha,
            "initial_checkpoint": (
                str(args.initial_checkpoint.resolve())
                if args.initial_checkpoint is not None
                else None
            ),
            "initial_checkpoint_sha256": initial_checkpoint_sha,
            "parameter_counts": parameter_counts,
            "mvr_layers": list(mvr_layers) if args.arm != "baseline" else [12],
            "mvr_branch_dim": mvr_branch_dim if args.arm != "baseline" else None,
            "mvr_aggregate_channels": (
                args.mvr_aggregate_channels if args.arm != "baseline" else None
            ),
            "manifest_sha256": manifest_sha,
            "training_samples": len(dataset),
            "sampling_config_sha256": sampling_config_sha,
            "visibility_loss_config_sha256": visibility_loss_config_sha,
            "visibility_classification": visibility_loss_plan.source,
            "visibility_positive_normalizer": visibility_positive_normalizer,
            "sampling_plan_sha256": sampling_plan_sha,
            "sampling": sampling_plan.source,
            "runtime_seconds": runtime,
            "peak_mps_driver_bytes": peak_mps,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        save_checkpoint(output / f"epoch_{epoch:03d}.pt", payload)
        save_checkpoint(latest, payload)
        (output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    if start_epoch > config.epochs:
        print(f"Checkpoint already completed {config.epochs} epochs.")
    final = output / "dinov3_head.pt"
    save_checkpoint(
        final,
        torch.load(latest, map_location="cpu", weights_only=False),
    )
    if history:
        tracker.update_summary({"train/final": history[-1]})
    tracker.finish()
    print(f"Saved checkpoint: {final}")


if __name__ == "__main__":
    main()
