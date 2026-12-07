#!/usr/bin/env python3
"""Measured feature redundancy/separation diagnostics for Phase 16A.13."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    annotations_to_ground_truth,
    cache_path_for_file,
    load_feature_cache,
    load_mvr_feature_cache,
    select_cached_mvr_layers,
)


LAYERS = (3, 6, 9, 12)


def samples(root: Path, split: str, manifest: Path, limit: int) -> list[Any]:
    by_id = {int(row.image_id): row for row in ForestPersonsDataset(root, split=split).samples}
    all_items = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    if limit <= 0:
        raise ValueError("--limit must be positive")
    indices = np.linspace(0, len(all_items) - 1, min(limit, len(all_items)), dtype=int)
    items = [all_items[int(index)] for index in indices]
    return [by_id[int(item["image_id"])] for item in items]


def token_labels(sample: Any, info: Any) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros((info.grid_height, info.grid_width), dtype=np.int16)
    visibility = np.zeros_like(labels)
    for annotation in sample.annotations:
        metadata = annotation.get("metadata", {})
        if metadata.get("visibility_level") is None:
            continue
        x, y, width, height = [float(value) for value in annotation["bbox"]]
        for row in range(info.grid_height):
            cy = (row + 0.5) * info.resized_height / info.grid_height / info.scale_y
            for column in range(info.grid_width):
                cx = (column + 0.5) * info.resized_width / info.grid_width / info.scale_x
                if x <= cx <= x + width and y <= cy <= y + height:
                    labels[row, column] = 1
                    visibility[row, column] = int(metadata["visibility_level"])
    return labels, visibility


def cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(first, second, dim=-1).mean())


def diagnostics(
    rows: list[Any], final_cache: Path, mvr_cache: Path
) -> dict[str, Any]:
    norms: dict[int, list[float]] = defaultdict(list)
    variances: dict[int, list[float]] = defaultdict(list)
    foreground: dict[int, list[torch.Tensor]] = defaultdict(list)
    background: dict[int, list[torch.Tensor]] = defaultdict(list)
    low_visibility: dict[int, list[torch.Tensor]] = defaultdict(list)
    pairwise: dict[str, list[float]] = defaultdict(list)
    token_counts = {"person": 0, "background_proxy": 0, "visibility_20_40": 0}
    for sample in rows:
        final, info = load_feature_cache(cache_path_for_file(final_cache, sample.file_name))
        intermediate, mvr_info, cached = load_mvr_feature_cache(
            cache_path_for_file(mvr_cache, sample.file_name)
        )
        if info != mvr_info:
            raise ValueError(f"Cache geometry mismatch for {sample.file_name}")
        stack = select_cached_mvr_layers(intermediate, final, cached, LAYERS)
        labels, visibility = token_labels(sample, info)
        person_mask = torch.from_numpy(labels.astype(bool))
        low_mask = torch.from_numpy(np.isin(visibility, (20, 40)))
        token_counts["person"] += int(person_mask.sum())
        token_counts["background_proxy"] += int((~person_mask).sum())
        token_counts["visibility_20_40"] += int(low_mask.sum())
        for index, layer in enumerate(LAYERS):
            feature = stack[index].float()
            norms[layer].append(float(feature.norm(dim=-1).mean()))
            variances[layer].append(float(feature.var(dim=(0, 1), unbiased=False).mean()))
            if person_mask.any(): foreground[layer].append(feature[person_mask])
            background[layer].append(feature[~person_mask])
            if low_mask.any(): low_visibility[layer].append(feature[low_mask])
        for first in range(len(LAYERS)):
            for second in range(first + 1, len(LAYERS)):
                key = f"{LAYERS[first]}-{LAYERS[second]}"
                pairwise[key].append(cosine(stack[first].float(), stack[second].float()))

    layer_rows = []
    for layer in LAYERS:
        fg = torch.cat(foreground[layer])
        bg = torch.cat(background[layer])
        low = torch.cat(low_visibility[layer]) if low_visibility[layer] else torch.empty(0, fg.shape[1])
        fg_mean, bg_mean = fg.mean(0), bg.mean(0)
        layer_rows.append({
            "layer": layer,
            "mean_token_l2_norm": float(np.mean(norms[layer])),
            "mean_channel_variance": float(np.mean(variances[layer])),
            "person_background_centroid_cosine": cosine(fg_mean.unsqueeze(0), bg_mean.unsqueeze(0)),
            "person_background_centroid_l2": float((fg_mean - bg_mean).norm()),
            "low_visibility_background_centroid_l2": float((low.mean(0) - bg_mean).norm()) if len(low) else None,
            "person_tokens": int(len(fg)),
            "background_proxy_tokens": int(len(bg)),
            "low_visibility_tokens": int(len(low)),
        })
    return {
        "images": len(rows),
        "token_counts": token_counts,
        "layers": layer_rows,
        "pairwise_same_patch_cosine": {
            key: {"mean": float(np.mean(values)), "std": float(np.std(values))}
            for key, values in pairwise.items()
        },
        "limitations": [
            "Background proxy means patches whose centers are outside annotated person boxes; it is not a verified vegetation label.",
            "Centroid distances and cosine redundancy are descriptive and not causal feature importance.",
        ],
    }


def pca_gallery(
    rows: list[Any], final_cache: Path, mvr_cache: Path, checkpoint: Path, output: Path
) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = DINOv3MVRFCOSHead()
    model.load_state_dict(state["model_state"])
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    for sample in rows[:3]:
        final, info = load_feature_cache(cache_path_for_file(final_cache, sample.file_name))
        intermediate, _, cached = load_mvr_feature_cache(cache_path_for_file(mvr_cache, sample.file_name))
        stack = select_cached_mvr_layers(intermediate, final, cached, LAYERS).float()
        with torch.inference_mode():
            mvr = model.readout(stack).float()
        representations = [*stack, mvr]
        matrix = torch.cat([item.reshape(-1, item.shape[-1]) for item in representations])
        matrix = matrix - matrix.mean(0, keepdim=True)
        _, _, vectors = torch.pca_lowrank(matrix, q=3, center=False)
        projections = [item.reshape(-1, item.shape[-1]).matmul(vectors).reshape(item.shape[0], item.shape[1], 3) for item in representations]
        combined = torch.cat([item.reshape(-1, 3) for item in projections])
        low = torch.quantile(combined, 0.01, dim=0)
        high = torch.quantile(combined, 0.99, dim=0)
        image = Image.open(sample.image_path).convert("RGB")
        figure, axes = plt.subplots(1, 6, figsize=(18, 3.5))
        axes[0].imshow(image); axes[0].set_title("input")
        for annotation in sample.annotations:
            x, y, width, height = annotation["bbox"]
            axes[0].add_patch(plt.Rectangle((x, y), width, height, fill=False, color="lime", linewidth=1.5))
        for axis, title, projection in zip(axes[1:], ("block3", "block6", "block9", "block12", "Full-MVR"), projections, strict=True):
            rgb = ((projection - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
            axis.imshow(rgb.numpy()); axis.set_title(title)
        for axis in axes: axis.axis("off")
        figure.suptitle("Shared per-image PCA basis; 1st/99th percentile display scaling")
        figure.tight_layout()
        figure.savefig(output / f"{sample.image_id}_shared_pca.png", dpi=160)
        plt.close(figure)


def prediction_gallery(
    rows: list[Any], predictions: dict[str, Path], thresholds: dict[str, float], output: Path
) -> None:
    stores = {}
    for name, path in predictions.items():
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in json.loads(path.read_text(encoding="utf-8")):
            grouped[int(row["image_id"])].append(row)
        stores[name] = grouped
    output.mkdir(parents=True, exist_ok=True)
    for sample in rows[:8]:
        canvas = Image.open(sample.image_path).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for annotation in sample.annotations:
            x, y, width, height = annotation["bbox"]
            draw.rectangle((x, y, x + width, y + height), outline="lime", width=2)
        colors = {"block9": "cyan", "full_mvr": "orange"}
        for name, store in stores.items():
            for prediction in store[int(sample.image_id)]:
                if float(prediction["score"]) < thresholds[name]:
                    continue
                x, y, width, height = prediction["bbox"]
                draw.rectangle((x, y, x + width, y + height), outline=colors[name], width=2)
                draw.text((x, max(0, y - 10)), f"{name}:{prediction['score']:.2f}", fill=colors[name])
        canvas.save(output / f"{sample.image_id}_predictions.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--final-cache", type=Path, required=True)
    parser.add_argument("--mvr-cache", type=Path, required=True)
    parser.add_argument("--full-mvr-checkpoint", type=Path, required=True)
    parser.add_argument("--block9-predictions", type=Path, required=True)
    parser.add_argument("--full-mvr-predictions", type=Path, required=True)
    parser.add_argument("--block9-threshold", type=float, required=True)
    parser.add_argument("--full-mvr-threshold", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    selected = samples(args.root, args.split, args.manifest, args.limit)
    result = diagnostics(selected, args.final_cache, args.mvr_cache)
    (args.output_dir / "feature_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output_dir / "layer_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["layers"][0]))
        writer.writeheader(); writer.writerows(result["layers"])
    pca_gallery(selected, args.final_cache, args.mvr_cache, args.full_mvr_checkpoint, args.output_dir / "pca")
    prediction_gallery(selected, {"block9": args.block9_predictions, "full_mvr": args.full_mvr_predictions}, {"block9": args.block9_threshold, "full_mvr": args.full_mvr_threshold}, args.output_dir / "predictions")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
