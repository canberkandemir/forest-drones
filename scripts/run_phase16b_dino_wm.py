#!/usr/bin/env python3
"""Run the bounded AOS action-free DINO-WM-inspired feature predictor."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel

from forestpersons.dino_wm import (
    CausalTemporalFeaturePredictor,
    TemporalObservation,
    TemporalWindow,
    assert_partition_isolation,
    average_prediction,
    build_temporal_windows,
    cosine_prediction_loss,
    feature_prediction_metrics,
    persistence_prediction,
)
from forestpersons.dinov3_detector import image_to_tensor, resize_to_patch_grid
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_timestamp(file_name: str) -> datetime:
    stem = Path(file_name).stem
    return datetime.strptime(stem[:15], "%Y%m%d_%H%M%S")


def observations_for_scene(root: Path, split: str, scene: str) -> list[TemporalObservation]:
    pose_path = root / scene / "poses" / "thermal_poses.json"
    payload = read_json(pose_path)
    rows = []
    for item in payload["images"]:
        name = str(item["imagefile"])
        image_path = root / scene / "thermal_rect_meanAdj" / name
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        rows.append(
            TemporalObservation(scene, split, name, image_path, parse_timestamp(name))
        )
    return rows


def prepare_windows(config: dict[str, Any]) -> tuple[list[TemporalWindow], list[dict[str, Any]]]:
    root = Path(config["dataset_root"])
    all_windows: list[TemporalWindow] = []
    inventory = []
    for split, scenes in config["official_split"].items():
        split_key = "validation" if split == "validation" else split
        limit = int(config["window_limits_per_scene"][split_key])
        for scene in scenes:
            observations = observations_for_scene(root, split_key, scene)
            eligible = build_temporal_windows(
                observations,
                context_length=int(config["context_length"]),
                max_gap_seconds=float(config["maximum_interframe_gap_seconds"]),
                non_overlapping=bool(config["non_overlapping_windows"]),
            )
            selected = eligible[:limit]
            all_windows.extend(selected)
            inventory.append(
                {
                    "dataset": "AOS raw thermal",
                    "split": split_key,
                    "scene": scene,
                    "frames": len(observations),
                    "eligible_nonoverlap_windows": len(eligible),
                    "selected_windows": len(selected),
                    "timestamps": True,
                    "camera_poses": True,
                    "actions": False,
                    "raw_person_boxes": False,
                }
            )
    assert_partition_isolation(all_windows)
    return all_windows, inventory


def thermal_to_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        values = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(values, (1.0, 99.0))
    if not high > low:
        raise ValueError(f"Degenerate thermal range in {path}")
    values = np.clip((values - low) / (high - low), 0.0, 1.0)
    gray = Image.fromarray(np.round(values * 255).astype(np.uint8), mode="L")
    return gray.convert("RGB")


@torch.inference_mode()
def extract_features(
    paths: list[Path], processor: Any, backbone: torch.nn.Module, device: torch.device, short_side: int
) -> tuple[dict[str, torch.Tensor], tuple[int, int, int], float]:
    features: dict[str, torch.Tensor] = {}
    started = time.perf_counter()
    shape = None
    for path in paths:
        image, info = resize_to_patch_grid(thermal_to_rgb(path), short_side=short_side)
        pixels = image_to_tensor(image, processor, device)
        outputs = backbone(pixel_values=pixels)
        patches = info.grid_height * info.grid_width
        grid = outputs.last_hidden_state[0, -patches:].reshape(
            info.grid_height, info.grid_width, -1
        )
        grid = F.normalize(grid.float(), dim=-1).to("cpu", dtype=torch.float16)
        features[str(path)] = grid
        current = tuple(grid.shape)
        if shape is None:
            shape = current
        elif current != shape:
            raise ValueError(f"Feature grid changed from {shape} to {current}")
    if device.type == "mps":
        torch.mps.synchronize()
    if shape is None:
        raise ValueError("No features extracted")
    return features, shape, time.perf_counter() - started


def tensors_for_windows(
    windows: list[TemporalWindow], features: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    histories = torch.stack(
        [torch.stack([features[str(row.path)] for row in window.history]) for window in windows]
    ).float()
    targets = torch.stack([features[str(window.target.path)] for window in windows]).float().detach()
    return histories, targets


@torch.inference_mode()
def evaluate(
    model: CausalTemporalFeaturePredictor,
    histories: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    accum: dict[str, list[dict[str, float]]] = {"persistence": [], "average": [], "predictor": []}
    model.eval()
    for start in range(0, len(histories), batch_size):
        history = histories[start : start + batch_size].to(device)
        target = targets[start : start + batch_size].to(device)
        methods = {
            "persistence": persistence_prediction(history),
            "average": average_prediction(history),
            "predictor": model(history),
        }
        for name, prediction in methods.items():
            for index in range(len(prediction)):
                accum[name].append(feature_prediction_metrics(prediction[index], target[index]))
    return {
        name: {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in ("mse", "cosine_similarity", "spatial_cosine_std")
        }
        for name, rows in accum.items()
    }


def save_visualization(
    path: Path,
    window: TemporalWindow,
    model: CausalTemporalFeaturePredictor,
    features: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    history = torch.stack([features[str(row.path)] for row in window.history])[None].float().to(device)
    target = features[str(window.target.path)].float().to(device)
    with torch.inference_mode():
        predicted = model(history)[0]
        persistent = history[0, -1]
    error_predictor = 1 - F.cosine_similarity(predicted, target, dim=-1)
    error_persistence = 1 - F.cosine_similarity(persistent, target, dim=-1)
    panels = []
    for title, values in (("Persistence error", error_persistence), ("Predictor error", error_predictor)):
        array = values.detach().cpu().numpy()
        normalized = np.clip(array / max(float(array.max()), 1e-8), 0, 1)
        heat = np.zeros((*normalized.shape, 3), dtype=np.uint8)
        heat[..., 0] = np.round(normalized * 255).astype(np.uint8)
        heat[..., 2] = np.round((1 - normalized) * 255).astype(np.uint8)
        image = Image.fromarray(heat).resize((384, 384), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (384, 414), "white")
        canvas.paste(image, (0, 30))
        ImageDraw.Draw(canvas).text((8, 8), title, fill="black")
        panels.append(canvas)
    output = Image.new("RGB", (768, 414), "white")
    output.paste(panels[0], (0, 0)); output.paste(panels[1], (384, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16B actual experiment requires online W&B")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    random.seed(int(config["training"]["seed"])); np.random.seed(int(config["training"]["seed"])); torch.manual_seed(int(config["training"]["seed"]))
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(
            tracking,
            run_name=tracking.run_name or "phase16b_aos_action_free_feature_prediction",
            group=tracking.group or "phase16b_dino_wm",
            tags=(*tracking.tags, "phase16b", "dino-wm-inspired", "aos", "feature-prediction"),
            phase="phase16b_dino_wm",
        ),
        config=config,
        job_type="train",
    )
    total_started = time.perf_counter()
    try:
        windows, inventory = prepare_windows(config)
        split_windows = {split: [row for row in windows if row.split == split] for split in ("train", "validation", "test")}
        paths = sorted({row.path for window in windows for row in (*window.history, window.target)})
        processor = AutoImageProcessor.from_pretrained(config["backbone"], local_files_only=True)
        backbone = AutoModel.from_pretrained(config["backbone"], local_files_only=True).eval().to(device)
        for parameter in backbone.parameters(): parameter.requires_grad_(False)
        if any(parameter.requires_grad for parameter in backbone.parameters()):
            raise RuntimeError("Frozen-backbone enforcement failed")
        features, shape, extraction_seconds = extract_features(paths, processor, backbone, device, int(config["short_side"]))
        del backbone
        if device.type == "mps": torch.mps.empty_cache()
        tensors = {split: tensors_for_windows(rows, features) for split, rows in split_windows.items()}
        height, width, feature_dim = shape
        predictor = CausalTemporalFeaturePredictor(
            feature_dim, (height, width), int(config["context_length"]),
            int(config["predictor"]["model_dim"]), int(config["predictor"]["heads"]), int(config["predictor"]["layers"]),
        ).to(device)
        optimizer = torch.optim.AdamW(
            predictor.parameters(), lr=float(config["training"]["learning_rate"]), weight_decay=float(config["training"]["weight_decay"])
        )
        train_h, train_t = tensors["train"]
        val_h, val_t = tensors["validation"]
        batch_size = int(config["training"]["batch_size"])
        best_state = None; best_val = float("inf"); history_rows = []; step = 0
        training_started = time.perf_counter()
        for epoch in range(1, int(config["training"]["epochs"]) + 1):
            predictor.train(); order = torch.randperm(len(train_h)); losses = []
            for start in range(0, len(order), batch_size):
                index = order[start : start + batch_size]
                history = train_h[index].to(device); target = train_t[index].to(device).detach()
                optimizer.zero_grad(set_to_none=True)
                prediction = predictor(history)
                loss = cosine_prediction_loss(prediction, target)
                if not torch.isfinite(loss): raise RuntimeError("Non-finite temporal prediction loss")
                loss.backward(); optimizer.step(); losses.append(float(loss.item())); step += 1
                tracker.log({"optimizer_step": step, "epoch": epoch, "train/loss": float(loss.item())}, step=step)
            val_metrics = evaluate(predictor, val_h, val_t, device, batch_size)["predictor"]
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_mse": val_metrics["mse"], "validation_cosine_similarity": val_metrics["cosine_similarity"]}
            history_rows.append(row)
            tracker.log({"epoch": epoch, "epoch_metrics/train_loss": row["train_loss"], "epoch_metrics/validation_mse": row["validation_mse"], "epoch_metrics/validation_cosine_similarity": row["validation_cosine_similarity"]})
            if 1.0 - val_metrics["cosine_similarity"] < best_val:
                best_val = 1.0 - val_metrics["cosine_similarity"]
                best_state = {key: value.detach().cpu().clone() for key, value in predictor.state_dict().items()}
        training_seconds = time.perf_counter() - training_started
        if best_state is None: raise RuntimeError("No valid predictor state selected")
        predictor.load_state_dict(best_state)
        checkpoint = args.output_dir / "temporal_predictor.pt"
        torch.save({"model_state": best_state, "config": config, "feature_shape": shape}, checkpoint)
        results = {split: evaluate(predictor, *tensors[split], device, batch_size) for split in ("validation", "test")}
        per_scene = []
        for scene in config["official_split"]["test"]:
            rows = [window for window in split_windows["test"] if window.scene_id == scene]
            if not rows: continue
            metrics = evaluate(predictor, *tensors_for_windows(rows, features), device, batch_size)
            for method, values in metrics.items(): per_scene.append({"split": "test", "scene": scene, "method": method, "windows": len(rows), **values})
        if split_windows["test"]:
            save_visualization(args.output_dir / "visualizations" / "test_feature_error_map.png", split_windows["test"][0], predictor, features, device)
        end_mps_driver_bytes = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0
        parameter_count = sum(parameter.numel() for parameter in predictor.parameters())
        summary = {
            "branch": "B_action_free_DINO_WM_inspired",
            "faithful_original_DINO_WM": False,
            "dataset": "AOS raw thermal",
            "window_counts": {key: len(value) for key, value in split_windows.items()},
            "unique_frames": len(paths),
            "feature_shape": shape,
            "predictor_parameters": parameter_count,
            "feature_extraction_seconds": extraction_seconds,
            "training_seconds": training_seconds,
            "total_seconds": time.perf_counter() - total_started,
            "mps_driver_bytes_end_sample": end_mps_driver_bytes,
            "validation": results["validation"],
            "test": results["test"],
            "person_detection_metrics": "unavailable: no released raw-frame person boxes",
            "actions": "unavailable",
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        write_json(args.output_dir / "summary.json", summary)
        write_json(args.output_dir / "manifest.json", {"config": config, "inventory": inventory, "selected_windows": [{"split": w.split, "scene": w.scene_id, "history": [r.frame_id for r in w.history], "target": w.target.frame_id} for w in windows]})
        write_csv(args.output_dir / "training_history.csv", history_rows)
        write_csv(args.output_dir / "per_scene_metrics.csv", per_scene)
        compatibility = tracker.log_table("dataset_compatibility", columns=list(inventory[0]), rows=[[row[key] for key in inventory[0]] for row in inventory])
        metric_rows = [[split, method, values["mse"], values["cosine_similarity"], values["spatial_cosine_std"]] for split, methods in results.items() for method, values in methods.items()]
        metrics_table = tracker.log_table("feature_prediction_comparison", columns=["split", "method", "MSE", "cosine_similarity", "spatial_cosine_std"], rows=metric_rows)
        scene_table = tracker.log_table("test_scene_feature_prediction", columns=list(per_scene[0]), rows=[[row[key] for key in per_scene[0]] for row in per_scene])
        history_table = tracker.log_table("training_history", columns=list(history_rows[0]), rows=[[row[key] for key in history_rows[0]] for row in history_rows])
        tracker.log_native_line("training_loss", history_table, x="epoch", y="train_loss", title="Temporal feature prediction training loss")
        tracker.log_native_bar("test_cosine_similarity", metrics_table, label="method", value="cosine_similarity", title="Feature prediction cosine similarity")
        tracker.log_native_bar("selected_windows", compatibility, label="scene", value="selected_windows", title="Selected temporal windows by scene")
        tracker.log_native_bar("test_scene_cosine", scene_table, label="scene", value="cosine_similarity", title="Test-scene feature prediction similarity")
        tracker.update_summary({
            "feature_prediction/test_predictor_mse": results["test"]["predictor"]["mse"],
            "feature_prediction/test_predictor_cosine": results["test"]["predictor"]["cosine_similarity"],
            "feature_prediction/test_persistence_mse": results["test"]["persistence"]["mse"],
            "feature_prediction/test_persistence_cosine": results["test"]["persistence"]["cosine_similarity"],
            "resource/predictor_parameters": parameter_count,
            "resource/training_seconds": training_seconds,
            "resource/feature_extraction_seconds": extraction_seconds,
            "data/train_windows": len(split_windows["train"]),
            "data/validation_windows": len(split_windows["validation"]),
            "data/test_windows": len(split_windows["test"]),
        })
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
