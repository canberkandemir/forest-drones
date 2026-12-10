#!/usr/bin/env python3
"""Phase 16C.5: Thermal high-altitude stride-16 scale-limit test via 2x2 SAHI tiled inference on POP."""

from __future__ import annotations

import argparse
import csv
import json
import os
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

from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, decode_fcos_predictions, load_dinov3
from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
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
from forestpersons.statistical_validation import sha256_file
from forestpersons.thermal_sahi import (
    build_tile_boxes,
    compute_size_and_coverage_metrics,
    map_tile_detections,
    merge_detections_nms,
)


THRESHOLDS = (0.001, 0.005) + tuple(v / 100 for v in range(1, 101))
MODES = ("full_frame", "tiled_2x2", "full_plus_tiled_2x2")


def load_pop_manifest_split(
    pop_root: Path,
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], dict[int, list[EvaluationGroundTruth]], Path]:
    val_root = pop_root / "extracted/POP/val"
    coco = json.loads((val_root / "Annotations/val.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted_ids = [int(row["image_id"]) for row in manifest["images"]]
    wanted_set = set(wanted_ids)
    imgs_by_id = {int(img["id"]): img for img in coco["images"] if int(img["id"]) in wanted_set}
    ordered_imgs = [imgs_by_id[iid] for iid in wanted_ids]
    gt: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid not in wanted_set:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        gt[iid].append(EvaluationGroundTruth(iid, int(ann["id"]), [x, y, x + w, y + h]))
    return ordered_imgs, gt, val_root / "JPEGImages"


def load_frozen_thermal_head(checkpoint_path: Path, device: torch.device) -> tuple[DINOv3MVRFCOSHead, bool, str]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("arm") != "frozen":
        raise ValueError(f"Expected frozen thermal checkpoint: {checkpoint_path}")
    head = DINOv3MVRFCOSHead().to(device)
    head.load_state_dict(ckpt["head_state"], strict=True)
    head.eval()
    canonical_final = bool(ckpt.get("training_config", {}).get("canonical_final_layer", False))
    return head, canonical_final, sha256_file(checkpoint_path)


def run_split_inference(
    images: list[dict[str, Any]],
    image_dir: Path,
    processor: Any,
    backbone: torch.nn.Module,
    head: DINOv3MVRFCOSHead,
    canonical_final: bool,
    device: torch.device,
    grid_x: int = 2,
    grid_y: int = 2,
    overlap: float = 0.20,
    short_side: int = 672,
) -> tuple[dict[str, dict[int, list[EvaluationPrediction]]], dict[str, Any]]:
    preds: dict[str, dict[int, list[EvaluationPrediction]]] = {
        mode: defaultdict(list) for mode in MODES
    }
    full_time = 0.0
    tile_time = 0.0
    peak_mem = 0

    def _infer_crop(pil_img: Image.Image) -> list[dict[str, Any]]:
        nonlocal peak_mem
        feats, info = extract_lora_multilayer_patch_features(
            pil_img, processor, backbone, device, short_side=short_side,
            layer_indices=(3, 6, 9, 12), canonical_final_layer=canonical_final,
        )
        logits, boxes, centers = head(feats)
        if device.type == "mps":
            torch.mps.synchronize()
            peak_mem = max(peak_mem, int(torch.mps.driver_allocated_memory()))
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated(device)))
        return decode_fcos_predictions(
            logits.cpu(), boxes.cpu(), centers.cpu(), info,
            conf_threshold=0.001, nms_threshold=0.50, topk=300, stride=16,
        )

    with torch.inference_mode():
        for idx, img_meta in enumerate(images, start=1):
            iid = int(img_meta["id"])
            img = Image.open(image_dir / img_meta["file_name"]).convert("L").convert("RGB")
            w, h = img.size

            t0 = time.perf_counter()
            full_dets = _infer_crop(img)
            full_time += time.perf_counter() - t0

            t1 = time.perf_counter()
            tiles = build_tile_boxes(w, h, grid_x=grid_x, grid_y=grid_y, overlap=overlap)
            raw_tile_dets: list[dict[str, Any]] = []
            for tbox in tiles:
                crop = img.crop(tbox)
                crop_dets = _infer_crop(crop)
                raw_tile_dets.extend(map_tile_detections(crop_dets, tbox, w, h))
            tiled_merged = merge_detections_nms(raw_tile_dets, iou_threshold=0.50, topk=300)
            combined_merged = merge_detections_nms(
                list(full_dets) + list(raw_tile_dets), iou_threshold=0.50, topk=300
            )
            tile_time += time.perf_counter() - t1

            for mode, dets in (
                ("full_frame", full_dets),
                ("tiled_2x2", tiled_merged),
                ("full_plus_tiled_2x2", combined_merged),
            ):
                preds[mode][iid] = [
                    EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
                    for d in dets
                ]
            if idx % 50 == 0 or idx == len(images):
                print(
                    f"  processed {idx}/{len(images)} | full={full_time/idx:.3f}s/img | "
                    f"tiled={tile_time/idx:.3f}s/img | peak_mem={peak_mem/(1024**3):.2f}GiB",
                    flush=True,
                )

    n = max(1, len(images))
    return preds, {
        "images": len(images),
        "full_frame_sec_per_image": full_time / n,
        "tiled_2x2_sec_per_image": tile_time / n,
        "full_plus_tiled_2x2_sec_per_image": (full_time + tile_time) / n,
        "peak_memory_bytes": peak_mem,
    }


def make_charts(rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    saved: list[str] = []
    models = ["thermal_frozen_source", "thermal_mixed_1to1"]
    colors = {"full_frame": "#6B7280", "tiled_2x2": "#0F766E", "full_plus_tiled_2x2": "#2563EB"}

    # Chart 1: AP, AP75, Tiny (<32px) Recall, Medium Recall (calibration-locked)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    metrics = [
        ("AP", "COCO AP (development200)"),
        ("AP75", "COCO AP75 (development200)"),
        ("tiny_recall_cal", "Tiny (<32 px) Recall — Cal-Locked"),
        ("tiny_cov50", "Tiny (<32 px) IoU≥0.50 Candidate Coverage"),
    ]
    x = np.arange(len(models))
    w = 0.24
    for ax, (key, title) in zip(axes.flat, metrics):
        for idx, mode in enumerate(MODES):
            vals = [next(r[key] for r in rows if r["model"] == m and r["mode"] == mode) for m in models]
            ax.bar(x + (idx - 1) * w, vals, width=w, label=mode, color=colors[mode])
        ax.set_xticks(x, ["Frozen Zero-Shot", "Mixed 1:1 Replay"])
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "sahi_pop_scale_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(str(p1))

    # Chart 2: Overall Recall, FP/image, and Latency
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for idx, mode in enumerate(MODES):
        off = (idx - 1) * w
        axes[0].bar(x + off, [next(r["recall_cal"] for r in rows if r["model"] == m and r["mode"] == mode) for m in models], width=w, label=mode, color=colors[mode])
        axes[1].bar(x + off, [next(r["fp_per_image_cal"] for r in rows if r["model"] == m and r["mode"] == mode) for m in models], width=w, label=mode, color=colors[mode])
        axes[2].bar(x + off, [next(r["sec_per_image"] for r in rows if r["model"] == m and r["mode"] == mode) for m in models], width=w, label=mode, color=colors[mode])
    axes[1].axhline(0.425, color="#DC2626", ls="--", lw=1.2, label="0.425 budget")
    for ax, title, yl in (
        (axes[0], "Overall Recall (Cal-Locked)", "Recall"),
        (axes[1], "Transferred FP/image (Cal-Locked)", "FP / image"),
        (axes[2], "Inference Latency on M4 MPS", "Seconds / image"),
    ):
        ax.set_xticks(x, ["Frozen Zero-Shot", "Mixed 1:1 Replay"])
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "sahi_pop_operating_and_latency.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(str(p2))
    return saved


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    env_artifact_root = os.environ.get("LOGXY_ARTIFACT_ROOT")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(env_artifact_root).expanduser().resolve() if env_artifact_root else None,
        help="Optional parent root containing data/ and outputs/; overrides LOGXY_DATA_ROOT / LOGXY_OUTPUT_ROOT",
    )
    parser.add_argument(
        "--pop-root",
        type=Path,
        default=None,
        help="POP dataset root (default: <artifact-root>/data/pop_song_2024 or LOGXY_DATA_ROOT/pop_song_2024)",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to thermal frozen train1000 checkpoint",
    )
    parser.add_argument(
        "--mixed-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to thermal mixed 1:1 replay checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "phase16c5_thermal_sahi_pop",
    )
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    device = select_device(args.device)
    data_root = (args.artifact_root / "data") if args.artifact_root is not None else default_paths.data
    outputs_root = (args.artifact_root / "outputs") if args.artifact_root is not None else default_paths.outputs
    pop_root = args.pop_root or (data_root / "pop_song_2024")
    manifests = pop_root / "phase16a5_adaptation_20261126_v2/manifests"

    cal_imgs, cal_gt, cal_dir = load_pop_manifest_split(pop_root, manifests / "calibration200.json")
    dev_imgs, dev_gt, dev_dir = load_pop_manifest_split(pop_root, manifests / "development200.json")
    cal_ids = [int(i["id"]) for i in cal_imgs]
    dev_ids = [int(i["id"]) for i in dev_imgs]
    dev_gt_flat = [g for iid in dev_ids for g in dev_gt[iid]]

    source_ckpt = args.source_checkpoint or (
        outputs_root / "forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt"
    )
    mixed_ckpt = args.mixed_checkpoint or (
        outputs_root / "phase16a5_1_mixed_domain_adaptation_20261126/mixed_1to1_train100_source100/final.pt"
    )
    models = [
        ("thermal_frozen_source", source_ckpt, 0.61),
        ("thermal_mixed_1to1", mixed_ckpt, 0.52),
    ]

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase16c5_thermal_sahi_pop_dev200",
            group=tracking.group or "phase16c5_thermal_sahi_pop",
            tags=(*tracking.tags, "phase16c5", "thermal-sahi", "pop", "stride16"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="phase16c5_thermal_sahi_pop",
        ),
        config={
            "phase": "16C.5",
            "dataset": "POP calibration200 -> development200",
            "protected_test900_touched": False,
            "grid": "2x2",
            "overlap": args.overlap,
            "fp_budget": args.fp_budget,
            "modes": list(MODES),
            "models": [m[0] for m in models],
            "device": str(device),
        },
        job_type="evaluation",
    )

    args.output_dir.mkdir(parents=True)
    processor, backbone = load_dinov3(device)
    rows: list[dict[str, Any]] = []
    checkpoint_meta: dict[str, str] = {}

    for model_name, ckpt_path, fixed_thr in models:
        print(f"=== Running {model_name} ===", flush=True)
        head, canonical_final, ckpt_sha = load_frozen_thermal_head(ckpt_path, device)
        checkpoint_meta[model_name] = ckpt_sha

        cal_preds, cal_timing = run_split_inference(
            cal_imgs, cal_dir, processor, backbone, head, canonical_final, device,
            grid_x=2, grid_y=2, overlap=args.overlap,
        )
        dev_preds, dev_timing = run_split_inference(
            dev_imgs, dev_dir, processor, backbone, head, canonical_final, device,
            grid_x=2, grid_y=2, overlap=args.overlap,
        )

        for mode in MODES:
            sweep = evaluate_confidence_sweep(
                cal_gt, cal_preds[mode], cal_ids, THRESHOLDS, 0.50, (args.fp_budget,)
            )
            sel = sweep["matched_false_positive_budgets"][str(args.fp_budget)]
            cal_thr = float(sel["confidence_threshold"]) if sel is not None else 1.0
            cal_fp = float(sel["false_positives_per_image"]) if sel is not None else 0.0

            dev_pred_flat = [p for iid in dev_ids for p in dev_preds[mode][iid]]
            coco = evaluate_coco_style(dev_gt_flat, dev_pred_flat, dev_ids)
            op_fixed = evaluate_custom_metrics(dev_gt, dev_preds[mode], dev_ids, fixed_thr, 0.50)
            op_cal = evaluate_custom_metrics(dev_gt, dev_preds[mode], dev_ids, cal_thr, 0.50)
            size_fixed = compute_size_and_coverage_metrics(dev_gt, dev_preds[mode], dev_ids, fixed_thr, 0.50)
            size_cal = compute_size_and_coverage_metrics(dev_gt, dev_preds[mode], dev_ids, cal_thr, 0.50)

            row = {
                "model": model_name,
                "mode": mode,
                "checkpoint_sha256": ckpt_sha,
                "AP": float(coco["AP"]),
                "AP50": float(coco["AP50"]),
                "AP75": float(coco["AP75"]),
                "AR100": float(coco["AR_by_max_dets"]["100"]),
                "fixed_threshold": fixed_thr,
                "recall_fixed": float(op_fixed["overall"]["recall"]),
                "precision_fixed": float(op_fixed["overall"]["precision"]),
                "fp_per_image_fixed": float(op_fixed["false_positives_per_image"]),
                "tiny_recall_fixed": float(size_fixed["bins"]["tiny_lt32"]["recall"]),
                "med_recall_fixed": float(size_fixed["bins"]["medium_32_96"]["recall"]),
                "large_recall_fixed": float(size_fixed["bins"]["large_ge96"]["recall"]),
                "cal_threshold": cal_thr,
                "cal_fp_per_image": cal_fp,
                "recall_cal": float(op_cal["overall"]["recall"]),
                "precision_cal": float(op_cal["overall"]["precision"]),
                "fp_per_image_cal": float(op_cal["false_positives_per_image"]),
                "tiny_recall_cal": float(size_cal["bins"]["tiny_lt32"]["recall"]),
                "med_recall_cal": float(size_cal["bins"]["medium_32_96"]["recall"]),
                "large_recall_cal": float(size_cal["bins"]["large_ge96"]["recall"]),
                "cov50_all": float(size_cal["coverage50"]),
                "cov75_all": float(size_cal["coverage75"]),
                "tiny_cov50": float(size_cal["bins"]["tiny_lt32"]["cov50_fraction"]),
                "tiny_cov75": float(size_cal["bins"]["tiny_lt32"]["cov75_fraction"]),
                "med_cov50": float(size_cal["bins"]["medium_32_96"]["cov50_fraction"]),
                "large_cov50": float(size_cal["bins"]["large_ge96"]["cov50_fraction"]),
                "sec_per_image": float(dev_timing[f"{mode}_sec_per_image"]),
                "peak_memory_bytes": int(max(cal_timing["peak_memory_bytes"], dev_timing["peak_memory_bytes"])),
            }
            rows.append(row)
            (args.output_dir / f"{model_name}_{mode}_dev200_predictions.json").write_text(
                json.dumps(predictions_to_coco_results(dev_pred_flat), indent=2) + "\n",
                encoding="utf-8",
            )
            tracker.log({f"eval/{model_name}/{mode}": row})

    charts = make_charts(rows, args.output_dir)
    cols = [
        "model", "mode", "AP", "AP50", "AP75", "AR100",
        "recall_cal", "fp_per_image_cal", "tiny_recall_cal", "med_recall_cal", "large_recall_cal",
        "cov50_all", "cov75_all", "tiny_cov50", "tiny_cov75", "sec_per_image",
    ]
    tbl = tracker.log_table(
        "phase16c5_thermal_sahi_pop",
        columns=cols,
        rows=[[f"{r['model']}:{r['mode']}" if c == "model" else r[c] for c in cols] for r in rows],
    )
    tracker.log_native_bar("phase16c5_ap", tbl, label="model", value="AP", title="Phase 16C.5 POP dev200 AP")
    tracker.log_native_bar("phase16c5_tiny_recall", tbl, label="model", value="tiny_recall_cal", title="Phase 16C.5 POP dev200 Tiny (<32px) Recall")
    tracker.log_native_bar("phase16c5_tiny_cov50", tbl, label="model", value="tiny_cov50", title="Phase 16C.5 POP dev200 Tiny (<32px) IoU50 Coverage")
    tracker.update_summary(
        {
            "best_AP": max(r["AP"] for r in rows),
            "best_tiny_recall_cal": max(r["tiny_recall_cal"] for r in rows),
            "best_tiny_cov50": max(r["tiny_cov50"] for r in rows),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    agg = {
        "phase": "16C.5",
        "dataset": "POP calibration200 -> development200 (protected_test900 untouched)",
        "size_counts_dev200": {"tiny_lt32": 31, "medium_32_96": 459, "large_ge96": 52, "total": 542},
        "checkpoints": checkpoint_meta,
        "wandb": wandb_meta,
        "rows": rows,
        "charts": charts,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(agg, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"wandb": wandb_meta, "rows": [{k: r[k] for k in ("model", "mode", "AP", "AP75", "recall_cal", "fp_per_image_cal", "tiny_recall_cal", "tiny_cov50", "sec_per_image")} for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
