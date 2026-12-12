#!/usr/bin/env python3
"""MR-24: Historical Search-and-Rescue (SAR) Saved-Prediction Re-evaluation.

Re-evaluates existing saved predictions across all comparable non-TEST
historical benchmark families using the validated MR-18C SAR evaluation suite
(IoU 0.25 / 0.50 / 0.75, FROC25/FROC50 at 0.15..0.425 FP/image, visibility-
stratified AP25 & recall, localization error decomposition, and paired
folder/image bootstrap confidence intervals).

Strictly read-only with respect to models and datasets:
- Zero retraining and zero new inference.
- Protected TEST partitions (test1376, protected_test900, AIResQ, AOS TEST,
  ForestPersons test.json) are hard-blocked via assert_mr24_split_allowed and
  cited solely as a read-only historical record without recomputation.
- Reproduces existing AP50/AP75/Recall/FP before accepting newly calculated AP25.
- Mandatory online W&B tracking (aggregate-only), 8 programmatic charts,
  sanitized repo JSON/CSV exports, and 53-sheet cumulative workbook update.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction, SAR_FP_BUDGETS
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr24_sar_audit import (
    assert_mr24_split_allowed,
    evaluate_mr24_run,
    load_coco_predictions,
    paired_sar_bootstrap,
)
from forestpersons.paths import ProjectPaths


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent, help="External LogXY artifact root containing data/ and outputs/.")
    p.add_argument("--output-dir", type=Path, default=defaults.outputs / "mr24_historical_sar_reevaluation")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument(
        "--workbook-in",
        type=Path,
        default=defaults.outputs / "mr23_joint_dino_unet_fcos" / "LogXY_Benchmark_20261211_mr23.xlsx",
    )
    p.add_argument("--rgb-holdout-resamples", type=int, default=10000)
    p.add_argument("--secondary-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261209)
    add_wandb_arguments(p)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset / GT Loaders (Read-only, non-TEST splits only)
# ---------------------------------------------------------------------------


def load_forestpersons_rgb_split(
    val_coco: dict[str, Any],
    manifest_path: Path,
) -> tuple[list[int], list[EvaluationGroundTruth], dict[int, str]]:
    assert_mr24_split_allowed(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images_list = manifest["images"] if isinstance(manifest, dict) and "images" in manifest else manifest
    image_ids: list[int] = []
    group_of: dict[int, str] = {}
    for row in images_list:
        iid = int(row.get("image_id", row.get("id")))
        image_ids.append(iid)
        folder = row.get("folder")
        if not folder and "file_name" in row:
            folder = str(Path(row["file_name"]).parent)
        group_of[iid] = str(folder or "unknown")
    id_set = set(image_ids)
    # Fill missing folder names from COCO metadata if manifest omitted folder
    coco_img_map = {int(im["id"]): im for im in val_coco["images"] if int(im["id"]) in id_set}
    for iid in image_ids:
        if group_of[iid] == "unknown" and iid in coco_img_map:
            group_of[iid] = str(Path(coco_img_map[iid]["file_name"]).parent)

    gts: list[EvaluationGroundTruth] = []
    for ann in val_coco["annotations"]:
        iid = int(ann["image_id"])
        if iid not in id_set:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
        vis = ann.get("visibility_level", attrs.get("visibility_level", ann.get("visibility")))
        gts.append(
            EvaluationGroundTruth(
                annotation_id=int(ann["id"]),
                image_id=iid,
                box=(x, y, x + w, y + h),
                visibility_level=int(vis) if vis is not None else None,
            )
        )
    return image_ids, gts, group_of


def load_coco_annotation_split(
    coco_json_path: Path,
) -> tuple[list[int], list[EvaluationGroundTruth], dict[int, str]]:
    assert_mr24_split_allowed(coco_json_path)
    coco = json.loads(coco_json_path.read_text(encoding="utf-8"))
    image_ids: list[int] = []
    group_of: dict[int, str] = {}
    for im in coco["images"]:
        iid = int(im["id"])
        image_ids.append(iid)
        fn = str(im.get("file_name", ""))
        parts = Path(fn).parts
        seq = parts[-2] if len(parts) >= 2 else (im.get("sequence") or im.get("folder") or "unknown")
        group_of[iid] = str(seq)
    id_set = set(image_ids)
    gts: list[EvaluationGroundTruth] = []
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid not in id_set:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
        vis = ann.get("visibility_level", attrs.get("visibility_level", ann.get("visibility")))
        gts.append(
            EvaluationGroundTruth(
                annotation_id=int(ann["id"]),
                image_id=iid,
                box=(x, y, x + w, y + h),
                visibility_level=int(vis) if vis is not None else None,
            )
        )
    return image_ids, gts, group_of


def load_pop_split(
    pop_root: Path,
    manifest_paths: list[Path] | Path | None = None,
) -> tuple[list[int], list[EvaluationGroundTruth], dict[int, str]]:
    val_coco_path = pop_root / "extracted" / "POP" / "val" / "Annotations" / "val.json"
    assert_mr24_split_allowed(val_coco_path)
    coco = json.loads(val_coco_path.read_text(encoding="utf-8"))
    if manifest_paths is not None:
        mpaths = [manifest_paths] if isinstance(manifest_paths, Path) else list(manifest_paths)
        seen: set[int] = set()
        wanted: list[int] = []
        for mp in mpaths:
            assert_mr24_split_allowed(mp)
            man = json.loads(mp.read_text(encoding="utf-8"))
            for r in man["images"]:
                iid = int(r["image_id"])
                if iid not in seen:
                    seen.add(iid)
                    wanted.append(iid)
    else:
        wanted = [int(im["id"]) for im in coco["images"]]
    wset = set(wanted)
    img_map = {int(im["id"]): im for im in coco["images"] if int(im["id"]) in wset}
    group_of: dict[int, str] = {}
    for iid in wanted:
        fn = str(img_map[iid].get("file_name", ""))
        # POP filenames like F15_0051_70.328.JPG -> flight prefix F15
        group_of[iid] = fn.split("_")[0] if "_" in fn else "pop"
    gts: list[EvaluationGroundTruth] = []
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid not in wset:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        gts.append(
            EvaluationGroundTruth(
                annotation_id=int(ann["id"]),
                image_id=iid,
                box=(x, y, x + w, y + h),
                visibility_level=None,
            )
        )
    return wanted, gts, group_of


def load_mr18a_slice_a(
    aos_thermal_root: Path,
) -> tuple[list[str], list[EvaluationGroundTruth], dict[str, str]]:
    """Load exact MR-18A Slice A (432 TRAIN+VALID rot000 optical factorial images ONLY)."""

    import re
    pattern = re.compile(
        r"^(?P<stem>.+?)_rot(?P<rot>\d{3})_fpH(?P<fph>[+-]?\d+\.\d+)_rx(?P<rx>[+-]?\d+\.\d+)_ry(?P<ry>[+-]?\d+\.\d+)(?P<ahe>_conAHE)?$"
    )
    image_ids: list[str] = []
    gts: list[EvaluationGroundTruth] = []
    group_of: dict[str, str] = {}
    ann_id = 1
    for split in ("TRAIN", "VALID"):
        split_dir = aos_thermal_root / split
        assert_mr24_split_allowed(split_dir)
        for scene_dir in sorted(split_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene = scene_dir.name
            for png in sorted(scene_dir.glob("*.png")):
                m = pattern.match(png.stem)
                if not m or int(m.group("rot")) != 0:
                    continue
                iid = f"{split}:{scene}:{png.stem}"
                image_ids.append(iid)
                group_of[iid] = f"{split}:{scene}"
                lbl = png.with_suffix(".txt")
                if lbl.exists():
                    for line in lbl.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        xc, yc, bw, bh = map(float, parts[1:])
                        x1 = max(0.0, (xc - bw / 2.0) * 512.0)
                        y1 = max(0.0, (yc - bh / 2.0) * 512.0)
                        x2 = min(512.0, (xc + bw / 2.0) * 512.0)
                        y2 = min(512.0, (yc + bh / 2.0) * 512.0)
                        if x2 > x1 and y2 > y1:
                            gts.append(
                                EvaluationGroundTruth(
                                    annotation_id=ann_id,
                                    image_id=iid,
                                    box=(x1, y1, x2, y2),
                                    visibility_level=None,
                                )
                            )
                            ann_id += 1
    return image_ids, gts, group_of


# ---------------------------------------------------------------------------
# Flatten & CSV / Workbook Helpers
# ---------------------------------------------------------------------------


def flatten_run_row(r: dict[str, Any]) -> dict[str, Any]:
    rk = r["ranked"]
    op25 = r["operating_point_by_iou"]["iou25"]
    op50 = r["operating_point_by_iou"]["iou50"]
    op75 = r["operating_point_by_iou"]["iou75"]
    aud = r["audit"]
    vs = r["visibility_and_size"]
    bv = vs["by_visibility"]
    bs = vs["by_size"]
    ed = r["error_decomposition"]
    go = ed["gt_outcomes"]
    ga = ed["approx_iou25_50_geometry"]
    froc25 = rk.get("froc25") or {}
    froc50 = rk.get("froc50") or {}

    def _get(d: dict[str, Any], k: str) -> Any:
        v = d.get(k)
        return round(float(v), 6) if isinstance(v, (int, float)) and not np.isnan(v) else None

    return {
        "family": r["family"],
        "run_id": r["run_id"],
        "model_name": r["model_name"],
        "training_budget": r["training_budget"],
        "latency_ms_img": r["latency_ms_img"],
        "n_images": aud["images_total"],
        "total_gt": go["total_gt"],
        "n_saved_preds": aud["n_predictions"],
        "min_score": aud["min_score"],
        "truncation_status": aud["truncation_status"],
        "ranked_valid": aud["ranked_metrics_valid"],
        "repro_passed": r["reproduction_check"]["passed"],
        "locked_thr": aud["locked_threshold"],
        "AP": _get(rk, "AP"),
        "AP25": _get(rk, "AP25"),
        "AP50": _get(rk, "AP50"),
        "AP75": _get(rk, "AP75"),
        "AR100": _get(rk, "AR100"),
        "R25": _get(op25, "recall"),
        "P25": _get(op25, "precision"),
        "F1_25": _get(op25, "f1"),
        "FP25_img": _get(op25, "fp_per_image"),
        "R50": _get(op50, "recall"),
        "P50": _get(op50, "precision"),
        "F1_50": _get(op50, "f1"),
        "FP50_img": _get(op50, "fp_per_image"),
        "R75": _get(op75, "recall"),
        "FP75_img": _get(op75, "fp_per_image"),
        "FROC25_015": _get(froc25, "0.15"),
        "FROC25_025": _get(froc25, "0.25"),
        "FROC25_030": _get(froc25, "0.3"),
        "FROC25_035": _get(froc25, "0.35"),
        "FROC25_0425": _get(froc25, "0.425"),
        "FROC50_015": _get(froc50, "0.15"),
        "FROC50_025": _get(froc50, "0.25"),
        "FROC50_030": _get(froc50, "0.3"),
        "FROC50_035": _get(froc50, "0.35"),
        "FROC50_0425": _get(froc50, "0.425"),
        "ctr_err25_px": _get(op25, "center_error_px_median"),
        "ctr_err50_px": _get(op50, "center_error_px_median"),
        "area_ratio25": _get(op25, "pred_to_gt_area_ratio_median"),
        "area_ratio50": _get(op50, "pred_to_gt_area_ratio_median"),
        "R20_iou25": _get(bv.get("20", {}), "recall_iou25"),
        "R40_iou25": _get(bv.get("40", {}), "recall_iou25"),
        "R70_iou25": _get(bv.get("70", {}), "recall_iou25"),
        "R100_iou25": _get(bv.get("100", {}), "recall_iou25"),
        "R20_iou50": _get(bv.get("20", {}), "recall_iou50"),
        "R40_iou50": _get(bv.get("40", {}), "recall_iou50"),
        "AP25_vis20": _get(bv.get("20", {}), "AP25"),
        "AP25_vis40": _get(bv.get("40", {}), "AP25"),
        "AP50_vis20": _get(bv.get("20", {}), "AP50"),
        "AP50_vis40": _get(bv.get("40", {}), "AP50"),
        "small_R25": _get(bs["iou25"], "small_recall"),
        "small_R50": _get(bs["iou50"], "small_recall"),
        "recovered_persons_50_to_25": go["recovered_unique_persons_iou50_to_iou25"],
        "op_tp_iou75": go["op_tp_iou75"],
        "op_tp_iou50_75": go["op_tp_iou50_75"],
        "op_approx_iou25_50": go["op_approx_iou25_50"],
        "op_weak_iou10_25": go["op_weak_iou10_25"],
        "op_missed_lt10": go["op_missed_lt10"],
        "saved_cand25_missed_at_op": go["saved_cand_iou25_missed_at_op"],
        "approx_oversized": ga["oversized_gt_1_5x"],
        "approx_undersized": ga["undersized_lt_0_67x"],
        "approx_center_shift": ga["center_shifted_norm_gt_0_20"],
        "fp50_background": ed["fp_taxonomy_iou50"]["background_lt_010"],
        "fp50_duplicate": ed["fp_taxonomy_iou50"]["duplicate_iou50"] + ed["fp_taxonomy_iou50"]["duplicate_iou25"],
        "fp25_background": ed["fp_taxonomy_iou25"]["background_lt_010"],
        "fp25_duplicate": ed["fp_taxonomy_iou25"]["duplicate_iou25"],
        "sha256_prefix": aud["sha256"][:12],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def update_workbook(
    wb_in: Path,
    wb_out: Path,
    all_rows: list[dict[str, Any]],
    boot_rows: list[dict[str, Any]],
    err_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(wb_in)
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    def _add_sheet(name: str, rows: list[dict[str, Any]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for r in rows:
            ws.append([r.get(c) for c in cols])

    _add_sheet("MR24 SAR_AllFamilies", all_rows)
    combined_err = []
    for r in boot_rows:
        combined_err.append({"section": "paired_bootstrap", **r})
    for r in err_rows:
        combined_err.append({"section": "error_decomp", **r})
    # Write clean 2-section sheet with unified columns
    if "MR24 ErrDecomp_Bootstrap" in wb.sheetnames:
        del wb["MR24 ErrDecomp_Bootstrap"]
    ws = wb.create_sheet(title="MR24 ErrDecomp_Bootstrap")
    if boot_rows:
        bcols = list(boot_rows[0].keys())
        ws.append(bcols)
        for c in ws[1]:
            c.fill = header_fill
            c.font = header_font
        for r in boot_rows:
            ws.append([r.get(k) for k in bcols])
    ws.append([])
    if err_rows:
        start_r = ws.max_row + 1
        ecols = list(err_rows[0].keys())
        ws.append(ecols)
        for c in ws[start_r]:
            c.fill = header_fill
            c.font = header_font
        for r in err_rows:
            ws.append([r.get(k) for k in ecols])

    wb_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(wb_out)
    n_sheets = len(wb.sheetnames)
    wb.close()
    return n_sheets


# ---------------------------------------------------------------------------
# Programmatic Visualizations (8 charts, 100% measured results)
# ---------------------------------------------------------------------------


def generate_visualizations(
    vis_dir: Path,
    by_id: dict[str, dict[str, Any]],
    boot_all: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. AP25 / AP50 / AP75 grouped bars (RGB holdout1200 + Thermal val600)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rgb_ids = ["rgb_h1200_yolo11s", "rgb_h1200_frozen_mvr", "rgb_h1200_lora_mvr"]
    rgb_labels = ["YOLO11s\n(train5000)", "Frozen MVR\n(train5000)", "LoRA MVR\n(train5000)"]
    ir_ids = ["ir_val600_yolo_t1000", "ir_val600_frozen_t1000", "ir_val600_lora_t3000", "ir_val600_dino_unet_pseudo_16c6", "ir_val600_dino_unet_box_16c6"]
    ir_labels = ["YOLO11s\n(t1000)", "Frozen MVR\n(t1000)", "LoRA MVR\n(t3000)", "DinoUNet\nPseudo (t400)", "DinoUNet\nBox (t400)"]

    for ax, ids, labels, title in [
        (axes[0], rgb_ids, rgb_labels, "ForestPersons RGB holdout1200 (1,200 imgs, 1,461 GT)"),
        (axes[1], ir_ids, ir_labels, "ForestPersonsIR Thermal val600 (600 imgs, 600 GT)"),
    ]:
        x = np.arange(len(ids))
        w = 0.25
        for idx, (mk, col) in enumerate([("AP25", "#2ca02c"), ("AP50", "#1f77b4"), ("AP75", "#d62728")]):
            vals = [by_id[i]["ranked"][mk] for i in ids]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=mk, color=col, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Average Precision (AP25 separate from COCO AP)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle("MR-24: AP25 vs. AP50 vs. AP75 Across RGB and Thermal Reference Models", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "01_rgb_and_thermal_ap25_ap50_ap75_grouped.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 2. FROC25 & FROC50 curves (RGB holdout1200 + Thermal val600)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    budgets = [0.15, 0.25, 0.30, 0.35, 0.425]
    bkeys = ["0.15", "0.25", "0.3", "0.35", "0.425"]
    palette = {"yolo": "#1f77b4", "frozen": "#ff7f0e", "lora": "#2ca02c", "pseudo": "#d62728", "box": "#9467bd"}
    for ax, specs, title in [
        (
            axes[0],
            [
                ("rgb_h1200_yolo11s", "YOLO11s", palette["yolo"]),
                ("rgb_h1200_frozen_mvr", "Frozen MVR", palette["frozen"]),
                ("rgb_h1200_lora_mvr", "LoRA MVR", palette["lora"]),
            ],
            "RGB holdout1200 — FROC@IoU25 (solid) vs FROC@IoU50 (dashed)",
        ),
        (
            axes[1],
            [
                ("ir_val600_yolo_t1000", "YOLO11s (t1000)", palette["yolo"]),
                ("ir_val600_frozen_t1000", "Frozen MVR (t1000)", palette["frozen"]),
                ("ir_val600_lora_t3000", "LoRA MVR (t3000)", palette["lora"]),
                ("ir_val600_dino_unet_pseudo_16c6", "DinoUNet Pseudo (t400)", palette["pseudo"]),
                ("ir_val600_dino_unet_box_16c6", "DinoUNet Box (t400)", palette["box"]),
            ],
            "Thermal val600 — FROC@IoU25 (solid) vs FROC@IoU50 (dashed)",
        ),
    ]:
        for rid, lbl, col in specs:
            f25 = [by_id[rid]["ranked"]["froc25"][k] for k in bkeys]
            f50 = [by_id[rid]["ranked"]["froc50"][k] for k in bkeys]
            ax.plot(budgets, f25, "-o", color=col, linewidth=2.0, label=f"{lbl} (IoU25)")
            ax.plot(budgets, f50, "--s", color=col, linewidth=1.4, alpha=0.75, label=f"{lbl} (IoU50)")
        ax.set_xlabel("False Positives / Image Budget")
        ax.set_ylabel("Recall")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    fig.suptitle("MR-24: Search-and-Rescue FROC Curves at IoU25 vs. IoU50", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "02_froc25_and_froc50_curves.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 3. YOLO - DINOv3 gap across IoU thresholds with 95% paired bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    rgb_boot = boot_all["rgb_holdout1200"]["pairwise"]
    metrics_gap = ["AP25", "AP50", "AP75", "FROC25_0.425", "FROC50_0.425"]
    mlbls = ["AP25", "AP50", "AP75", "FROC25\n@0.425", "FROC50\n@0.425"]
    x = np.arange(len(metrics_gap))
    w = 0.35
    for idx, (sec, lbl, col) in enumerate([("frozen_mvr", "YOLO11s − Frozen MVR", "#ff7f0e"), ("lora_mvr", "YOLO11s − LoRA MVR", "#2ca02c")]):
        rows = {r["metric"]: r for r in rgb_boot if r["first"] == "yolo11s" and r["second"] == sec}
        diffs = [rows[m]["diff_pp"] for m in metrics_gap]
        lo = [rows[m]["diff_pp"] - rows[m]["ci95_low_pp"] for m in metrics_gap]
        hi = [rows[m]["ci95_high_pp"] - rows[m]["diff_pp"] for m in metrics_gap]
        axes[0].bar(x + (idx - 0.5) * w, diffs, w, yerr=[lo, hi], capsize=4, label=lbl, color=col, alpha=0.88)
        for xi, dv in zip(x + (idx - 0.5) * w, diffs):
            axes[0].text(xi, dv + 1.8, f"{dv:+.1f}pp", ha="center", va="bottom", fontsize=7.5)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mlbls)
    axes[0].set_ylabel("Percentage-Point Gap (pp, 95% Folder Bootstrap CI)")
    axes[0].set_title("RGB holdout1200 (10,000 paired 50-folder resamples)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    ir_boot = boot_all["ir_val600"]["pairwise"]
    for idx, (sec, lbl, col) in enumerate([
        ("frozen_t1000", "YOLO11s − Frozen (t1000)", "#ff7f0e"),
        ("lora_t3000", "YOLO11s − LoRA (t3000)", "#2ca02c"),
        ("dino_unet_pseudo", "YOLO11s − DinoUNet Pseudo", "#d62728"),
    ]):
        rows = {r["metric"]: r for r in ir_boot if r["first"] == "yolo_t1000" and r["second"] == sec}
        diffs = [rows[m]["diff_pp"] for m in metrics_gap]
        lo = [rows[m]["diff_pp"] - rows[m]["ci95_low_pp"] for m in metrics_gap]
        hi = [rows[m]["ci95_high_pp"] - rows[m]["diff_pp"] for m in metrics_gap]
        w3 = 0.26
        axes[1].bar(x + (idx - 1) * w3, diffs, w3, yerr=[lo, hi], capsize=3, label=lbl, color=col, alpha=0.88)
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mlbls)
    axes[1].set_ylabel("Percentage-Point Gap (pp, 95% Paired Image Bootstrap CI)")
    axes[1].set_title("Thermal val600 (2,000 paired image resamples)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-24: How the YOLO11s − DINOv3 Gap Changes from IoU75 to IoU25", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "03_yolo_dinov3_gap_across_ious_with_ci.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 4. Visibility-specific AP25 & Recall@IoU25/50 (RGB holdout1200 + Thermal val600)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    vis_keys = ["20", "40", "70", "100"]
    vx = np.arange(len(vis_keys))
    for rid, lbl, col in [
        ("rgb_h1200_yolo11s", "YOLO11s", "#1f77b4"),
        ("rgb_h1200_frozen_mvr", "Frozen MVR", "#ff7f0e"),
        ("rgb_h1200_lora_mvr", "LoRA MVR", "#2ca02c"),
    ]:
        bv = by_id[rid]["visibility_and_size"]["by_visibility"]
        r25 = [bv[k]["recall_iou25"] for k in vis_keys]
        r50 = [bv[k]["recall_iou50"] for k in vis_keys]
        axes[0].plot(vx, r25, "-o", color=col, linewidth=2.0, label=f"{lbl} R@IoU25")
        axes[0].plot(vx, r50, "--s", color=col, linewidth=1.3, alpha=0.75, label=f"{lbl} R@IoU50")
    axes[0].set_xticks(vx)
    axes[0].set_xticklabels(["vis=20%\n(Heavy Veg)", "vis=40%\n(Occluded)", "vis=70%", "vis=100%\n(Clear)"])
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_ylabel("Locked Operating-Point Recall")
    axes[0].set_title("RGB holdout1200 — Recall by Visibility Level", fontsize=10, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, ncol=2)

    for rid, lbl, col in [
        ("ir_val600_yolo_t1000", "YOLO11s (t1000)", "#1f77b4"),
        ("ir_val600_frozen_t1000", "Frozen MVR (t1000)", "#ff7f0e"),
        ("ir_val600_lora_t3000", "LoRA MVR (t3000)", "#2ca02c"),
        ("ir_val600_dino_unet_pseudo_16c7_0425", "DinoUNet Pseudo (16C.7)", "#d62728"),
    ]:
        bv = by_id[rid]["visibility_and_size"]["by_visibility"]
        r25 = [bv[k]["recall_iou25"] for k in vis_keys]
        r50 = [bv[k]["recall_iou50"] for k in vis_keys]
        axes[1].plot(vx, r25, "-o", color=col, linewidth=2.0, label=f"{lbl} R@IoU25")
        axes[1].plot(vx, r50, "--s", color=col, linewidth=1.3, alpha=0.75, label=f"{lbl} R@IoU50")
    axes[1].set_xticks(vx)
    axes[1].set_xticklabels(["vis=20%", "vis=40%", "vis=70%", "vis=100%"])
    axes[1].set_ylim(0.75, 1.02)
    axes[1].set_ylabel("Locked Operating-Point Recall")
    axes[1].set_title("Thermal val600 — Recall by Visibility Level", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.5, ncol=2)
    fig.suptitle("MR-24: Visibility-Stratified Person Detection Recall (IoU25 vs. IoU50)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "04_visibility_ap25_and_recall_comparison.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 5. Localization error distribution (stacked GT outcome bands + FP taxonomy)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    err_ids = [
        ("rgb_h1200_yolo11s", "RGB YOLO11s"),
        ("rgb_h1200_frozen_mvr", "RGB Frozen"),
        ("rgb_h1200_lora_mvr", "RGB LoRA"),
        ("ir_val600_yolo_t1000", "IR YOLO11s"),
        ("ir_val600_frozen_t1000", "IR Frozen"),
        ("ir_val600_lora_t3000", "IR LoRA"),
        ("ir_val600_dino_unet_pseudo_16c7_0425", "IR DinoUNet 16C.7"),
    ]
    ex = np.arange(len(err_ids))
    bands = [
        ("op_tp_iou75", "Strict TP (IoU≥0.75)", "#2ca02c"),
        ("op_tp_iou50_75", "Moderate TP (0.50–0.75)", "#66c2a5"),
        ("op_approx_iou25_50", "Approx-Only (0.25–0.50)", "#ffbf00"),
        ("op_weak_iou10_25", "Weak Overlap (0.10–0.25)", "#ff7f0e"),
        ("op_missed_lt10", "Completely Missed (<0.10)", "#d62728"),
    ]
    bottom = np.zeros(len(err_ids))
    for key, lbl, col in bands:
        vals = np.array([100.0 * by_id[i]["error_decomposition"]["gt_outcomes"][key] / by_id[i]["error_decomposition"]["gt_outcomes"]["total_gt"] for i, _ in err_ids])
        axes[0].bar(ex, vals, bottom=bottom, label=lbl, color=col, alpha=0.9)
        bottom += vals
    axes[0].set_xticks(ex)
    axes[0].set_xticklabels([l for _, l in err_ids], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("% of Ground-Truth People")
    axes[0].set_title("GT Person Outcome Breakdown (Locked Threshold)", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=7.5, loc="lower left")

    # Right panel: FP per image breakdown at IoU50
    fp_bands = [
        ("approx_loc_025_050", "Approx-Loc FP (0.25–0.50 -> TP@25)", "#ffbf00"),
        ("weak_loc_010_025", "Weak-Loc FP (0.10–0.25)", "#ff7f0e"),
        ("dup_total", "Duplicate FP", "#9467bd"),
        ("background_lt_010", "Background FP (<0.10)", "#d62728"),
    ]
    bottom2 = np.zeros(len(err_ids))
    for key, lbl, col in fp_bands:
        vals = []
        for i, _ in err_ids:
            ed = by_id[i]["error_decomposition"]
            ft = ed["fp_taxonomy_iou50"]
            n_img = ed["n_images"]
            cnt = (ft["duplicate_iou50"] + ft["duplicate_iou25"]) if key == "dup_total" else ft[key]
            vals.append(cnt / n_img)
        vals_arr = np.array(vals)
        axes[1].bar(ex, vals_arr, bottom=bottom2, label=lbl, color=col, alpha=0.9)
        bottom2 += vals_arr
    axes[1].axhline(0.425, color="black", linestyle="--", linewidth=1.0, label="0.425 FP/img budget")
    axes[1].set_xticks(ex)
    axes[1].set_xticklabels([l for _, l in err_ids], rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("False Positives / Image (at IoU50)")
    axes[1].set_title("Operating-Point FP Taxonomy at IoU50", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("MR-24: Localization Error Decomposition & FP Taxonomy", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "05_localization_error_decomposition.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 6. Recovered unique persons at IoU25 (RGB holdout1200 by visibility + geometric cause)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    rec_ids = ["rgb_h1200_yolo11s", "rgb_h1200_frozen_mvr", "rgb_h1200_lora_mvr"]
    rlbls = ["YOLO11s", "Frozen MVR", "LoRA MVR"]
    rx = np.arange(len(rec_ids))
    bottom_v = np.zeros(len(rec_ids))
    for vk, col in [("20", "#d62728"), ("40", "#ff7f0e"), ("70", "#1f77b4"), ("100", "#2ca02c")]:
        vals = np.array([by_id[i]["error_decomposition"]["recovered_by_visibility"].get(vk, 0) for i in rec_ids])
        axes[0].bar(rx, vals, bottom=bottom_v, label=f"vis={vk}%", color=col, alpha=0.9)
        bottom_v += vals
    for xi, tot in zip(rx, bottom_v):
        axes[0].text(xi, tot + 2.0, f"+{int(tot)} people", ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(rlbls)
    axes[0].set_ylabel("Additional Unique People Detected (IoU50 → IoU25)")
    axes[0].set_title("RGB holdout1200: Recovered People by Visibility", fontsize=10, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Geometric cause of approximate-only (0.25<=IoU<0.50) boxes on RGB holdout1200
    g_keys = [("oversized_gt_1_5x", "Oversized (>1.5×)", "#1f77b4"), ("undersized_lt_0_67x", "Undersized (<0.67×)", "#ff7f0e"), ("center_shifted_norm_gt_0_20", "Center Shift (>0.20 diag)", "#d62728"), ("shape_or_edge_only", "Edge/Aspect Only", "#7f7f7f")]
    gw = 0.2
    for idx, (gk, gl, col) in enumerate(g_keys):
        vals = [by_id[i]["error_decomposition"]["approx_iou25_50_geometry"][gk] for i in rec_ids]
        axes[1].bar(rx + (idx - 1.5) * gw, vals, gw, label=gl, color=col, alpha=0.9)
    axes[1].set_xticks(rx)
    axes[1].set_xticklabels(rlbls)
    axes[1].set_ylabel("Count of Approx-Only Detections (0.25 ≤ IoU < 0.50)")
    axes[1].set_title("RGB holdout1200: Geometric Error Cause of Approx-Only Boxes", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("MR-24: Recovered Unique People & Geometric Cause Analysis at IoU25", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "06_recovered_persons_iou50_to_iou25.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 7. Recall@IoU25 vs FP25/image vs Latency bubble plot
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    pts = [
        ("rgb_h1200_yolo11s", "RGB YOLO11s", "#1f77b4", "o"),
        ("rgb_h1200_frozen_mvr", "RGB Frozen MVR", "#ff7f0e", "o"),
        ("rgb_h1200_lora_mvr", "RGB LoRA MVR", "#2ca02c", "o"),
        ("ir_val600_yolo_t1000", "IR YOLO11s (t1000)", "#1f77b4", "^"),
        ("ir_val600_frozen_t1000", "IR Frozen (t1000)", "#ff7f0e", "^"),
        ("ir_val600_lora_t3000", "IR LoRA (t3000)", "#2ca02c", "^"),
        ("ir_val600_dino_unet_pseudo_16c7_0425", "IR DinoUNet Pseudo 16C.7", "#d62728", "D"),
        ("ir_val600_dino_unet_box_16c7_0425", "IR DinoUNet Box 16C.7", "#9467bd", "D"),
    ]
    for rid, lbl, col, mk in pts:
        r = by_id[rid]
        fp25 = r["operating_point_by_iou"]["iou25"]["fp_per_image"]
        r25 = r["operating_point_by_iou"]["iou25"]["recall"]
        lat = r["latency_ms_img"] or 100.0
        sz = max(70.0, min(650.0, lat * 2.0))
        ax.scatter(fp25, r25, s=sz, c=col, marker=mk, alpha=0.82, edgecolors="black", linewidths=0.8, label=f"{lbl} ({lat:.0f} ms)")
        ax.annotate(f"{lbl}\n({lat:.0f}ms)", (fp25, r25), xytext=(6, -4), textcoords="offset points", fontsize=7.5)
    ax.axvline(0.425, color="black", linestyle="--", linewidth=1.0, label="0.425 FP/img budget")
    ax.set_xlabel("Operating-Point FP / Image at IoU25")
    ax.set_ylabel("Operating-Point Recall at IoU25")
    ax.set_title("MR-24: SAR Recall@IoU25 vs. FP25/Image vs. Measured Latency (marker size ∝ ms/img)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    p = vis_dir / "07_recall_fp_latency_tradeoff.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 8. Cross-family summary: RGB Scaling + POP SAHI + AOS MR-18A
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    # Panel A: Phase 13 Frozen vs YOLO scaling AP25 & AP50
    f_budgets = [100, 400, 1000, 3000, 5000]
    f_ids = [f"rgb_scale_frozen_b{b}" for b in f_budgets]
    axes[0].plot(f_budgets, [by_id[i]["ranked"]["AP25"] for i in f_ids], "-o", color="#ff7f0e", label="Frozen AP25")
    axes[0].plot(f_budgets, [by_id[i]["ranked"]["AP50"] for i in f_ids], "--o", color="#ff7f0e", alpha=0.7, label="Frozen AP50")
    y_budgets = [100, 1000, 5000]
    y_ids = ["rgb_scale_yolo_b100", "rgb_scale_yolo_b1000", "rgb_val600_yolo11s"]
    axes[0].plot(y_budgets, [by_id[i]["ranked"]["AP25"] for i in y_ids], "-s", color="#1f77b4", label="YOLO11s AP25")
    axes[0].plot(y_budgets, [by_id[i]["ranked"]["AP50"] for i in y_ids], "--s", color="#1f77b4", alpha=0.7, label="YOLO11s AP50")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("RGB Training Images (log scale)")
    axes[0].set_ylabel("AP25 / AP50 (val600)")
    axes[0].set_title("RGB Data Scaling (Phase 13)", fontsize=9.5, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)

    # Panel B: POP SAHI dev200
    sahi_ids = [
        "pop_sahi_frozen_full", "pop_sahi_frozen_tiled", "pop_sahi_frozen_full_tiled",
        "pop_sahi_mixed_full", "pop_sahi_mixed_tiled", "pop_sahi_mixed_full_tiled",
    ]
    slbls = ["Frz\nFull", "Frz\nTile", "Frz\nF+T", "Mix\nFull", "Mix\nTile", "Mix\nF+T"]
    sx = np.arange(len(sahi_ids))
    axes[1].bar(sx - 0.18, [by_id[i]["ranked"]["AP25"] for i in sahi_ids], 0.35, label="AP25", color="#2ca02c")
    axes[1].bar(sx + 0.18, [by_id[i]["ranked"]["AP50"] for i in sahi_ids], 0.35, label="AP50", color="#1f77b4")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(slbls, fontsize=8)
    axes[1].set_ylabel("AP25 / AP50 (POP dev200)")
    axes[1].set_title("POP High-Altitude SAHI (Phase 16C.5)", fontsize=9.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel C: AOS MR-18A Slice A
    aos_ids = ["aos_mr18a_frozen", "aos_mr18a_lora", "aos_mr18a_yolo", "aos_mr18a_dino_unet"]
    albls = ["Frozen\nMVR", "LoRA\nMVR", "YOLO11s", "DinoUNet\n16C.7"]
    ax_x = np.arange(len(aos_ids))
    axes[2].bar(ax_x - 0.18, [by_id[i]["ranked"]["AP25"] for i in aos_ids], 0.35, label="AP25", color="#2ca02c")
    axes[2].bar(ax_x + 0.18, [by_id[i]["ranked"]["AP50"] for i in aos_ids], 0.35, label="AP50", color="#1f77b4")
    axes[2].set_xticks(ax_x)
    axes[2].set_xticklabels(albls, fontsize=8)
    axes[2].set_ylabel("AP25 / AP50 (AOS Slice A)")
    axes[2].set_title("AOS Integral Slice A (MR-18A, TRAIN+VALID)", fontsize=9.5, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle("MR-24: Cross-Family SAR Comparison (Scaling, POP SAHI, AOS Integral)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "08_cross_family_scaling_sahi_aos_sar.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    return created


# ---------------------------------------------------------------------------
# Main Audit Execution
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("MR-24 requires mandatory online W&B tracking (--wandb-mode online).")

    t0 = time.perf_counter()
    art = args.artifact_root
    out_root = art / "outputs"
    data_root = art / "data"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"

    # Initialize mandatory online W&B before any evaluation
    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="mr24_historical_sar_reevaluation",
            group="mr24_historical_sar_reevaluation",
            phase="mr24",
            tags=("mr24", "sar", "iou25", "saved-predictions", "bootstrap", "error-analysis"),
        ),
        config={
            "phase": "MR-24",
            "mode": "saved_predictions_only_zero_inference",
            "protected_test_untouched": True,
            "rgb_holdout_resamples": args.rgb_holdout_resamples,
            "secondary_resamples": args.secondary_resamples,
            "seed": args.seed,
        },
        job_type="evaluation",
    )

    try:
        print("[MR-24] Loading non-TEST ground-truth annotations & manifests...")
        val_coco_path = data_root / "annotations" / "val.json"
        assert_mr24_split_allowed(val_coco_path)
        rgb_val_coco = json.loads(val_coco_path.read_text(encoding="utf-8"))

        h1200_ids, h1200_gt, h1200_grp = load_forestpersons_rgb_split(
            rgb_val_coco, out_root / "subsets" / "forestpersons_val_fusion_independent_1200_seed20261015_manifest.json"
        )
        cal200_ids, cal200_gt, _ = load_forestpersons_rgb_split(
            rgb_val_coco, out_root / "subsets" / "forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
        )
        val600_ids, val600_gt, val600_grp = load_forestpersons_rgb_split(
            rgb_val_coco, out_root / "subsets" / "forestpersons_val_600_seed20261010_manifest.json"
        )
        train_coco_path = data_root / "annotations" / "train.json"
        assert_mr24_split_allowed(train_coco_path)
        rgb_train_coco = json.loads(train_coco_path.read_text(encoding="utf-8"))
        sd_eval200_ids, sd_eval200_gt, sd_eval200_grp = load_forestpersons_rgb_split(
            rgb_train_coco, out_root / "phase16a15_scene_disjoint_20261207" / "protocol_v8" / "locked_evaluation200.json"
        )
        sd_cal100_ids, sd_cal100_gt, _ = load_forestpersons_rgb_split(
            rgb_train_coco, out_root / "phase16a15_scene_disjoint_20261207" / "protocol_v8" / "calibration100.json"
        )

        ir_ann_dir = data_root / "forestpersons_ir" / "pilot_400_100_600_20261110" / "annotations"
        ir_val_ids, ir_val_gt, ir_val_grp = load_coco_annotation_split(ir_ann_dir / "val.json")
        ir_cal_ids, ir_cal_gt, _ = load_coco_annotation_split(ir_ann_dir / "calibration.json")

        pop_root = data_root / "pop_song_2024"
        pop_man_dir = pop_root / "phase16a5_adaptation_20261126_v2" / "manifests"
        pop_dev_ids, pop_dev_gt, pop_dev_grp = load_pop_split(pop_root, pop_man_dir / "development200.json")
        pop_val_ids, pop_val_gt, pop_val_grp = load_pop_split(
            pop_root, [pop_man_dir / "calibration200.json", pop_man_dir / "development200.json"]
        )

        aos_root = data_root / "aos" / "integral_images" / "Integral Images" / "data" / "SARAOS_thermal" / "AOS"
        aos_ids, aos_gt, aos_grp = load_mr18a_slice_a(aos_root)
        print(
            f"[MR-24] Loaded splits: RGB h1200={len(h1200_ids)}/{len(h1200_gt)}GT, "
            f"val600={len(val600_ids)}/{len(val600_gt)}GT, sd200={len(sd_eval200_ids)}/{len(sd_eval200_gt)}GT, "
            f"IR val600={len(ir_val_ids)}/{len(ir_val_gt)}GT, POP dev200={len(pop_dev_ids)}/{len(pop_dev_gt)}GT, "
            f"POP val400={len(pop_val_ids)}/{len(pop_val_gt)}GT, AOS SliceA={len(aos_ids)}/{len(aos_gt)}GT"
        )

        # Helper to extract historical IR metrics from summary.json
        def _ir_hist(summary_rel: str) -> tuple[float, dict[str, float], float | None]:
            d = json.loads((out_root / summary_rel).read_text(encoding="utf-8"))
            thr = float(d["threshold_from_calibration100"])
            vr = d["results"]["val"]
            op = vr.get("locked_operating_point", {})
            lat_s = vr.get("latency_median_seconds")
            hist = {
                "AP": vr.get("AP"),
                "AP50": vr.get("AP50"),
                "AP75": vr.get("AP75"),
                "recall": op.get("overall", {}).get("recall"),
                "FP_per_image": op.get("false_positives_per_image"),
            }
            return thr, hist, (round(float(lat_s) * 1000.0, 2) if lat_s is not None else None)

        # Build complete run specification list (ALL non-TEST)
        p16c1_cfg = json.loads((args.repo_root / "configs" / "phase16c1_statistical_validation_20261209.json").read_text())
        specs: list[dict[str, Any]] = []

        # --- Family 1: ForestPersons RGB holdout1200 ---
        specs.extend([
            {
                "run_id": "rgb_h1200_yolo11s", "family": "1_rgb_holdout1200", "model_name": "YOLO11s",
                "training_budget": "RGB train5000 (47ep)", "latency_ms": 21.0,
                "pred_rel": "fusion/yolo_dino_selective_independent1200_20261015/yolo/coco_results.json",
                "cal_rel": "fusion/yolo_dino_selective_20261015/calibration200_yolo/coco_results.json",
                "split": (h1200_ids, h1200_gt, h1200_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.04, "stage": "post_nms_ranked", "hist": p16c1_cfg["models"]["yolo11s"]["historical"],
            },
            {
                "run_id": "rgb_h1200_frozen_mvr", "family": "1_rgb_holdout1200", "model_name": "Frozen Full-MVR",
                "training_budget": "RGB train5000 (20ep)", "latency_ms": 250.0,
                "pred_rel": "dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical/frozen_baseline_holdout_predictions_coco.json",
                "cal_rel": "dinov3_mvr/postprocessing_20261025/calibration200_frozen/canonical_predictions_coco.json",
                "split": (h1200_ids, h1200_gt, h1200_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.59, "stage": "post_nms_top300_ranked", "hist": p16c1_cfg["models"]["frozen_mvr"]["historical"],
            },
            {
                "run_id": "rgb_h1200_lora_mvr", "family": "1_rgb_holdout1200", "model_name": "LoRA Full-MVR",
                "training_budget": "RGB train5000 (r4 q/v)", "latency_ms": 250.0,
                "pred_rel": "dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical/lora_baseline_holdout_predictions_coco.json",
                "cal_rel": "dinov3_mvr/postprocessing_20261025/calibration200_lora/canonical_predictions_coco.json",
                "split": (h1200_ids, h1200_gt, h1200_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.59, "stage": "post_nms_top300_ranked", "hist": p16c1_cfg["models"]["lora_mvr"]["historical"],
            },
        ])

        # --- Family 2: ForestPersons RGB val600 ---
        specs.extend([
            {
                "run_id": "rgb_val600_yolo11s", "family": "2_rgb_val600", "model_name": "YOLO11s",
                "training_budget": "RGB train5000 (47ep)", "latency_ms": 21.0,
                "pred_rel": "evaluation_framework/val600_yolo11s_finetuned/coco_results.json",
                "cal_rel": "fusion/yolo_dino_selective_20261015/calibration200_yolo/coco_results.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.05, "stage": "post_nms_ranked", "hist": {"AP": 0.5541, "AP50": 0.8941, "AP75": 0.5687},
            },
            {
                "run_id": "rgb_val600_frozen_mvr", "family": "2_rgb_val600", "model_name": "Frozen Full-MVR",
                "training_budget": "RGB train5000", "latency_ms": 250.0,
                "pred_rel": "dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/frozen_predictions_coco.json",
                "cal_rel": "dinov3_mvr/postprocessing_20261025/calibration200_frozen/canonical_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.58, "stage": "post_nms_top300_ranked", "hist": {"AP": 0.3533, "AP50": 0.8082, "AP75": 0.2362, "recall": 0.8505, "FP_per_image": 0.4167},
            },
            {
                "run_id": "rgb_val600_lora_mvr", "family": "2_rgb_val600", "model_name": "LoRA Full-MVR",
                "training_budget": "RGB train5000 (r4 q/v)", "latency_ms": 250.0,
                "pred_rel": "dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/lora_predictions_coco.json",
                "cal_rel": "dinov3_mvr/postprocessing_20261025/calibration200_lora/canonical_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.59, "stage": "post_nms_top300_ranked", "hist": {"AP": 0.3652, "AP50": 0.8144, "AP75": 0.2722, "recall": 0.8531, "FP_per_image": 0.4000},
            },
            {
                "run_id": "rgb_val600_dinov3_fcos_b12", "family": "2_rgb_val600", "model_name": "DINOv3 FCOS (block12)",
                "training_budget": "RGB train5000", "latency_ms": 240.0,
                "pred_rel": "evaluation_framework/val600_dinov3_fcos5k/coco_results.json",
                "cal_rel": None,
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": None,
                "thr": 0.60, "stage": "post_nms_top300_ranked", "hist": {"AP": 0.3113, "AP50": 0.7564, "AP75": 0.1738},
            },
            {
                "run_id": "rgb_val600_rtdetr_l_t400", "family": "2_rgb_val600", "model_name": "RT-DETR-L (sys baseline)",
                "training_budget": "RGB train400 (20ep)", "latency_ms": None,
                "pred_rel": "phase14_alternative_detectors_efficientad_20261120/evaluation_rtdetr_l_train400_e20_cal200_val600/evaluation_predictions_coco.json",
                "cal_rel": "phase14_alternative_detectors_efficientad_20261120/evaluation_rtdetr_l_train400_e20_cal200_val600/calibration_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.26, "stage": "post_nms_ranked", "hist": {"AP": 0.4443, "AP50": 0.7861, "AP75": 0.4433, "recall": 0.7957, "FP_per_image": 0.4617},
            },
        ])

        # --- Family 3: RGB Training-Data Scaling (Phase 13 nested + Phase 16A.16 Clean-B400) ---
        p13_frz = json.loads((out_root / "phase13_few_shot_label_efficiency_20261120/evaluation/frozen/summary.json").read_text())
        for r in p13_frz:
            b = int(r["training_images"])
            specs.append({
                "run_id": f"rgb_scale_frozen_b{b}", "family": "3_rgb_scaling_val600",
                "model_name": f"Frozen MVR (nested b{b})", "training_budget": f"Phase13 nested b{b}",
                "latency_ms": 250.0,
                "pred_rel": f"phase13_few_shot_label_efficiency_20261120/evaluation/frozen/frozen_b{b}/evaluation_predictions_coco.json",
                "cal_rel": f"phase13_few_shot_label_efficiency_20261120/evaluation/frozen/frozen_b{b}/calibration_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": float(r["confidence_threshold"]), "stage": "post_nms_top300_ranked",
                "hist": {"AP": r["AP"], "AP50": r["AP50"], "AP75": r["AP75"], "recall": r["recall"]},
            })
        for sub, mname, bud, thr_fb in [
            ("lora_b100", "LoRA MVR (nested b100)", "Phase13 nested b100", 0.60),
            ("yolo_b100", "YOLO11s (nested b100)", "Phase13 nested b100", 0.29),
            ("yolo_b1000", "YOLO11s (nested b1000)", "Phase13 nested b1000", 0.10),
        ]:
            mp = out_root / f"phase13_few_shot_label_efficiency_20261120/evaluation/{sub}/metrics.json"
            hist = {}
            thr = thr_fb
            if mp.exists():
                md = json.loads(mp.read_text())
                thr = float(md.get("confidence_threshold", thr_fb))
                hist = {"AP": md["AP"], "AP50": md["AP50"], "AP75": md["AP75"], "recall": md["recall"]}
            specs.append({
                "run_id": f"rgb_scale_{sub}", "family": "3_rgb_scaling_val600",
                "model_name": mname, "training_budget": bud,
                "latency_ms": 21.0 if "yolo" in sub else 250.0,
                "pred_rel": f"phase13_few_shot_label_efficiency_20261120/evaluation/{sub}/evaluation_predictions_coco.json",
                "cal_rel": f"phase13_few_shot_label_efficiency_20261120/evaluation/{sub}/calibration_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": thr, "stage": "post_nms_top300_ranked", "hist": hist,
            })
        # Phase 16A.16 Clean-B400 (strictly separate protocol)
        specs.extend([
            {
                "run_id": "rgb_clean_b400_frozen", "family": "3b_rgb_clean_b400_val600",
                "model_name": "Frozen MVR (Clean-B400)", "training_budget": "Clean-B400 (20ep)", "latency_ms": 250.0,
                "pred_rel": "phase16a16_few_shot_completion_20261208/evaluation/frozen_b400/evaluation_predictions_coco.json",
                "cal_rel": "phase16a16_few_shot_completion_20261208/evaluation/frozen_b400/calibration_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.64, "stage": "post_nms_top300_ranked",
                "hist": {"AP": 0.2088, "AP50": 0.6036, "AP75": 0.0633, "recall": 0.6182, "FP_per_image": 0.3967},
            },
            {
                "run_id": "rgb_clean_b400_yolo11s", "family": "3b_rgb_clean_b400_val600",
                "model_name": "YOLO11s (Clean-B400)", "training_budget": "Clean-B400 (20ep)", "latency_ms": 21.0,
                "pred_rel": "phase16a16_few_shot_completion_20261208/evaluation/yolo_b400/evaluation_predictions_coco.json",
                "cal_rel": "phase16a16_few_shot_completion_20261208/evaluation/yolo_b400/calibration_predictions_coco.json",
                "split": (val600_ids, val600_gt, val600_grp), "cal_split": (cal200_ids, cal200_gt),
                "thr": 0.15, "stage": "post_nms_top300_ranked",
                "hist": {"AP": 0.4171, "AP50": 0.7880, "AP75": 0.3829, "recall": 0.7984, "FP_per_image": 0.4317},
            },
        ])

        # --- Family 4: RGB Scene-Disjoint (Phase 16A.15) ---
        specs.extend([
            {
                "run_id": "rgb_sd_image_disjoint", "family": "4_rgb_scene_disjoint_eval200",
                "model_name": "Frozen MVR (Image-Disjoint)", "training_budget": "RGB train400 (20ep)", "latency_ms": 250.0,
                "pred_rel": "phase16a15_scene_disjoint_20261207/matched_evaluation/baseline_locked_evaluation200_predictions_coco.json",
                "cal_rel": "phase16a15_scene_disjoint_20261207/matched_evaluation/baseline_calibration100_predictions_coco.json",
                "split": (sd_eval200_ids, sd_eval200_gt, sd_eval200_grp), "cal_split": (sd_cal100_ids, sd_cal100_gt),
                "thr": 0.62, "stage": "post_nms_top300_ranked",
                "hist": {"AP": 0.2276, "AP50": 0.5685, "AP75": 0.1100, "recall": 0.6256, "FP_per_image": 0.5600},
            },
            {
                "run_id": "rgb_sd_scene_disjoint", "family": "4_rgb_scene_disjoint_eval200",
                "model_name": "Frozen MVR (Scene-Disjoint)", "training_budget": "RGB train400 (20ep)", "latency_ms": 250.0,
                "pred_rel": "phase16a15_scene_disjoint_20261207/matched_evaluation/scene_disjoint_locked_evaluation200_predictions_coco.json",
                "cal_rel": "phase16a15_scene_disjoint_20261207/matched_evaluation/scene_disjoint_calibration100_predictions_coco.json",
                "split": (sd_eval200_ids, sd_eval200_gt, sd_eval200_grp), "cal_split": (sd_cal100_ids, sd_cal100_gt),
                "thr": 0.60, "stage": "post_nms_top300_ranked",
                "hist": {"AP": 0.1453, "AP50": 0.4558, "AP75": 0.0491, "recall": 0.5251, "FP_per_image": 0.6050},
            },
        ])

        # --- Family 5: ForestPersonsIR Thermal val600 (Zero-shot, Scaling, LoRA, YOLO, U-Net, DinoUNet 16C.6/16C.7) ---
        ir_dirs = [
            ("ir_val600_zs_frozen", "Zero-shot RGB Frozen MVR", "RGB train5000 (0 IR)", "forestpersons_ir/zero_shot_dinov3_mvr_20261110"),
            ("ir_val600_zs_yolo", "Zero-shot RGB YOLO11s", "RGB train5000 (0 IR)", "forestpersons_ir/zero_shot_yolo11s_20261110"),
            ("ir_val600_frozen_t400", "Thermal Frozen MVR (t400)", "IR train400", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train400_frozen_cal100_val600"),
            ("ir_val600_lora_t400", "Thermal LoRA MVR (t400)", "IR train400 (r4 q/v)", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train400_lora_cal100_val600"),
            ("ir_val600_yolo_t400", "Thermal YOLO11s (t400)", "IR train400 (20ep)", "forestpersons_ir/phase16a6_thermal_yolo_20261126/eval_train400_cal100_val600"),
            ("ir_val600_frozen_t1000", "Thermal Frozen MVR (t1000)", "IR train1000", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train1000_frozen_cal100_val600"),
            ("ir_val600_lora_t1000", "Thermal LoRA MVR (t1000)", "IR train1000 (r4 q/v)", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train1000_lora_cal100_val600"),
            ("ir_val600_yolo_t1000", "Thermal YOLO11s (t1000)", "IR train1000 (20ep)", "forestpersons_ir/phase16a6_thermal_yolo_20261126/eval_train1000_cal100_val600"),
            ("ir_val600_frozen_t3000", "Thermal Frozen MVR (t3000)", "IR train3000", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train3000_frozen_cal100_val600"),
            ("ir_val600_lora_t3000", "Thermal LoRA MVR (t3000)", "IR train3000 (r4 q/v)", "forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train3000_lora_cal100_val600"),
        ]
        for rid, mname, bud, sdir in ir_dirs:
            thr, hist, lat = _ir_hist(f"{sdir}/summary.json")
            specs.append({
                "run_id": rid, "family": "5_ir_thermal_val600",
                "model_name": mname, "training_budget": bud, "latency_ms": lat,
                "pred_rel": f"{sdir}/val_predictions_coco.json",
                "cal_rel": f"{sdir}/calibration_predictions_coco.json",
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": (ir_cal_ids, ir_cal_gt),
                "thr": thr, "stage": "post_nms_ranked", "hist": hist,
            })
        # Legacy Thermal U-Net & nnU-Net (Phase 16 supervisor pilots)
        nn_sum = json.loads((out_root / "forestpersons_ir/thermal_nnunet_supervisor_20261116/evaluation_cal100_val600/summary.json").read_text())
        for mkey, rid, mname, prel, crel in [
            ("thermal_unet", "ir_val600_legacy_unet", "Legacy Thermal U-Net FCOS",
             "forestpersons_ir/thermal_nnunet_supervisor_20261116/evaluation_cal100_val600/thermal_unet_val600_predictions_coco.json",
             "forestpersons_ir/thermal_nnunet_supervisor_20261116/evaluation_cal100_val600/thermal_unet_calibration100_predictions_coco.json"),
            ("thermal_nnunet", "ir_val600_legacy_nnunet", "Legacy Thermal nnU-Net FCOS",
             "forestpersons_ir/thermal_nnunet_supervisor_20261116/evaluation_cal100_val600/thermal_nnunet_val600_predictions_coco.json",
             "forestpersons_ir/thermal_nnunet_supervisor_20261116/evaluation_cal100_val600/thermal_nnunet_calibration100_predictions_coco.json"),
        ]:
            ev = nn_sum["models"][mkey]["val600"]
            lm = ev["locked_metrics"]["0.425"]
            specs.append({
                "run_id": rid, "family": "5_ir_thermal_val600",
                "model_name": mname, "training_budget": "IR train400 (legacy)", "latency_ms": None,
                "pred_rel": prel, "cal_rel": crel,
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": (ir_cal_ids, ir_cal_gt),
                "thr": float(lm["confidence_threshold"]), "stage": "post_nms_ranked",
                "hist": {"AP": ev["AP"], "AP50": ev["AP50"], "AP75": ev["AP75"], "recall": lm["overall"]["recall"], "FP_per_image": lm["false_positives_per_image"]},
            })
        # DinoUNetInspired (Phase 16C.6 unthresholded CC ranked + Phase 16C.7 calibrated operating point)
        specs.extend([
            {
                "run_id": "ir_val600_dino_unet_box_16c6", "family": "5_ir_thermal_val600",
                "model_name": "DinoUNetInspired Box-Mask (16C.6)", "training_budget": "IR train400 (10ep, 256x320)", "latency_ms": 24.0,
                "pred_rel": "phase16c6_dino_unet_thermal/dino_unet_box_mask/val600_predictions.json",
                "cal_rel": None,
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": None,
                "thr": 0.05, "stage": "post_component_ranked",
                "hist": {"AP": 0.4610, "AP50": 0.9633, "AP75": 0.3449, "recall": 0.9783, "FP_per_image": 1.0267},
            },
            {
                "run_id": "ir_val600_dino_unet_pseudo_16c6", "family": "5_ir_thermal_val600",
                "model_name": "DinoUNetInspired Pseudo-Mask (16C.6)", "training_budget": "IR train400 (10ep, 256x320)", "latency_ms": 24.0,
                "pred_rel": "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/val600_predictions.json",
                "cal_rel": None,
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": None,
                "thr": 0.60, "stage": "post_component_ranked",
                "hist": {"AP": 0.6809, "AP50": 0.9203, "AP75": 0.8119, "recall": 0.9550, "FP_per_image": 2.7700},
            },
            {
                "run_id": "ir_val600_dino_unet_box_16c7_0425", "family": "5_ir_thermal_val600",
                "model_name": "DinoUNetInspired Box-Mask (16C.7 HPO)", "training_budget": "IR train400 (16C.7 cal<=0.425)", "latency_ms": 24.1,
                "pred_rel": "phase16c7_dino_unet_calibration/val600_predictions/box_cal_0425_val600_predictions.json",
                "cal_rel": None,
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": None,
                "thr": 0.97, "stage": "post_component_ranked",
                "hist": {"AP": 0.4866, "AP50": 0.9740, "AP75": 0.3971, "recall": 0.9817, "FP_per_image": 0.2233},
            },
            {
                "run_id": "ir_val600_dino_unet_pseudo_16c7_0425", "family": "5_ir_thermal_val600",
                "model_name": "DinoUNetInspired Pseudo-Mask (16C.7 HPO)", "training_budget": "IR train400 (16C.7 cal<=0.425)", "latency_ms": 24.1,
                "pred_rel": "phase16c7_dino_unet_calibration/val600_predictions/pseudo_cal_0425_val600_predictions.json",
                "cal_rel": None,
                "split": (ir_val_ids, ir_val_gt, ir_val_grp), "cal_split": None,
                "thr": 0.99, "stage": "post_component_ranked",
                "hist": {"AP": 0.6673, "AP50": 0.9237, "AP75": 0.7938, "recall": 0.9550, "FP_per_image": 0.3067},
            },
        ])

        # --- Family 6: POP Adaptation (val400 = cal200+dev200 ONLY; test900 untouched) & POP Thermal SAHI (dev200 ONLY) ---
        for rid, mname, bud, sdir, check_hist in [
            ("pop_val400_zeroshot", "Thermal Frozen (POP Zero-Shot)", "IR train1000 (0 POP)", "phase16a5_domain_adaptation_20261126/pop_zero_shot_manifest_v2", False),
            ("pop_val400_adapt100", "Thermal Frozen (POP Adapt100)", "IR->POP adapt100", "phase16a5_domain_adaptation_20261126/pop_adapt100_evaluation", True),
            ("pop_val400_mixed1to1", "Thermal Frozen (POP Mixed 1:1)", "IR+POP mixed 1:1", "phase16a5_1_mixed_domain_adaptation_20261126/pop_mixed_1to1_evaluation_v2", True),
        ]:
            ps = json.loads((out_root / f"{sdir}/summary.json").read_text())
            sv = ps["splits"]["val"]
            sop = sv["source_threshold_operating"]
            specs.append({
                "run_id": rid, "family": "6a_pop_adaptation_val400",
                "model_name": mname, "training_budget": bud,
                "latency_ms": round(float(sv["latency_median_seconds"]) * 1000.0, 2) if sv.get("latency_median_seconds") else None,
                "pred_rel": f"{sdir}/val_predictions_coco.json", "cal_rel": None,
                "split": (pop_val_ids, pop_val_gt, pop_val_grp), "cal_split": None,
                "thr": float(sop["confidence_threshold"]), "stage": "post_nms_ranked",
                "hist": ({"AP": sv["AP"], "AP50": sv["AP50"], "AP75": sv["AP75"], "recall": sop["overall"]["recall"], "FP_per_image": sop["false_positives_per_image"]} if check_hist else None),
            })

        c5 = json.loads((out_root / "phase16c5_thermal_sahi_pop/aggregate.json").read_text())
        sahi_map = {
            ("thermal_frozen_source", "full_frame"): ("pop_sahi_frozen_full", "Frozen Source — Full Frame", 250.0),
            ("thermal_frozen_source", "tiled_2x2"): ("pop_sahi_frozen_tiled", "Frozen Source — Tiled 2x2", 1030.0),
            ("thermal_frozen_source", "full_plus_tiled_2x2"): ("pop_sahi_frozen_full_tiled", "Frozen Source — Full+Tiled 2x2", 1280.0),
            ("thermal_mixed_1to1", "full_frame"): ("pop_sahi_mixed_full", "Mixed 1:1 — Full Frame", 250.0),
            ("thermal_mixed_1to1", "tiled_2x2"): ("pop_sahi_mixed_tiled", "Mixed 1:1 — Tiled 2x2", 1030.0),
            ("thermal_mixed_1to1", "full_plus_tiled_2x2"): ("pop_sahi_mixed_full_tiled", "Mixed 1:1 — Full+Tiled 2x2", 1280.0),
        }
        for row in c5["rows"]:
            key = (row["model"], row["mode"])
            rid, mname, lat = sahi_map[key]
            specs.append({
                "run_id": rid, "family": "6b_pop_sahi_dev200",
                "model_name": mname, "training_budget": row["model"], "latency_ms": lat,
                "pred_rel": f"phase16c5_thermal_sahi_pop/{row['model']}_{row['mode']}_dev200_predictions.json",
                "cal_rel": None,
                "split": (pop_dev_ids, pop_dev_gt, pop_dev_grp), "cal_split": None,
                "thr": float(row.get("cal_threshold", row["fixed_threshold"])),
                "stage": "post_nms_ranked",
                "hist": {"AP": row["AP"], "AP50": row["AP50"], "AP75": row["AP75"]},
            })

        # --- Family 7: AOS MR-18A Slice A (432 TRAIN+VALID images ONLY) ---
        mr18a_agg = json.loads((out_root / "mr18a_aos_image_formation_sensitivity/aggregate.json").read_text())
        mr18a_slice_a = {r["model"]: r for r in mr18a_agg["overall_slices"] if r.get("slice") == "slice_a_optical_factorial"}
        for rid, mkey, mname, thr, lat in [
            ("aos_mr18a_frozen", "thermal_frozen_full_mvr", "Thermal Frozen MVR (AOS Slice A)", 0.61, 250.0),
            ("aos_mr18a_lora", "thermal_lora_full_mvr", "Thermal LoRA MVR (AOS Slice A)", 0.58, 250.0),
            ("aos_mr18a_yolo", "thermal_yolo11s", "Thermal YOLO11s (AOS Slice A)", 0.02, 21.0),
            ("aos_mr18a_dino_unet", "dino_unet_pseudo_mask_p16c7", "DinoUNet Pseudo 16C.7 (AOS Slice A)", 0.99, 25.5),
        ]:
            hr = mr18a_slice_a.get(mkey, {})
            specs.append({
                "run_id": rid, "family": "7_aos_mr18a_slice_a",
                "model_name": mname, "training_budget": "Zero-shot AOS TRAIN+VALID", "latency_ms": lat,
                "pred_rel": f"mr18a_aos_image_formation_sensitivity/predictions/{mkey}_predictions.json",
                "cal_rel": None,
                "split": (aos_ids, aos_gt, aos_grp), "cal_split": None,
                "thr": thr, "stage": "post_component_ranked" if "dino_unet" in mkey else "post_nms_ranked",
                "hist": {"AP": hr.get("AP"), "AP50": hr.get("AP50"), "AP75": hr.get("AP75"), "recall": hr.get("recall"), "FP_per_image": hr.get("fp_per_image")},
            })

        # Execute all saved-prediction SAR evaluations!
        results: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        preds_cache: dict[str, list[EvaluationPrediction]] = {}
        repro_failures: list[str] = []

        for sp in specs:
            pred_path = out_root / sp["pred_rel"]
            assert_mr24_split_allowed(pred_path)
            ids, gts, grp = sp["split"]
            preds = load_coco_predictions(pred_path, set(ids))
            preds_cache[sp["run_id"]] = preds

            cal_gt = cal_preds = cal_ids = None
            if sp["cal_rel"] is not None and sp["cal_split"] is not None:
                cpath = out_root / sp["cal_rel"]
                assert_mr24_split_allowed(cpath)
                cal_ids, cal_gt = sp["cal_split"]
                cal_preds = load_coco_predictions(cpath, set(cal_ids))

            res = evaluate_mr24_run(
                run_id=sp["run_id"],
                family=sp["family"],
                model_name=sp["model_name"],
                ground_truth=gts,
                predictions=preds,
                image_ids=ids,
                locked_threshold=sp["thr"],
                pred_path=pred_path,
                provenance_stage=sp["stage"],
                historical_expected=sp["hist"],
                group_of=grp,
                cal_ground_truth=cal_gt,
                cal_predictions=cal_preds,
                cal_image_ids=cal_ids,
                latency_ms_img=sp["latency_ms"],
                training_budget=sp["training_budget"],
            )
            results.append(res)
            by_id[sp["run_id"]] = res
            rk = res["ranked"]
            op25 = res["operating_point_by_iou"]["iou25"]
            op50 = res["operating_point_by_iou"]["iou50"]
            ok_str = "OK" if res["reproduction_check"]["passed"] else "MISMATCH"
            if not res["reproduction_check"]["passed"]:
                repro_failures.append(sp["run_id"])
            print(
                f"  [{ok_str:8s}] {sp['run_id']:38s} | "
                f"AP25={rk['AP25'] if rk['AP25'] is not None else -1:.4f} AP50={rk['AP50'] if rk['AP50'] is not None else -1:.4f} AP75={rk['AP75'] if rk['AP75'] is not None else -1:.4f} | "
                f"R25={op25['recall']:.4f}(FP={op25['fp_per_image']:.3f}) R50={op50['recall']:.4f}(FP={op50['fp_per_image']:.3f}) | "
                f"+{res['error_decomposition']['gt_outcomes']['recovered_unique_persons_iou50_to_iou25']} ppl"
            )

        if repro_failures:
            print(f"[MR-24] WARNING — historical reproduction tolerance exceeded on: {repro_failures}")
            for fid in repro_failures:
                print(f"  detail {fid}:", by_id[fid]["reproduction_check"])

        # -------------------------------------------------------------------
        # Paired Bootstrap Statistical Comparisons (Section 7)
        # -------------------------------------------------------------------
        print(f"[MR-24] Running paired folder bootstrap on RGB holdout1200 ({args.rgb_holdout_resamples} resamples, 50 folders)...")
        boot_rgb_h1200 = paired_sar_bootstrap(
            models_preds={
                "yolo11s": preds_cache["rgb_h1200_yolo11s"],
                "frozen_mvr": preds_cache["rgb_h1200_frozen_mvr"],
                "lora_mvr": preds_cache["rgb_h1200_lora_mvr"],
            },
            ground_truth=h1200_gt,
            image_ids=h1200_ids,
            group_of=h1200_grp,
            pairs=[("yolo11s", "frozen_mvr"), ("yolo11s", "lora_mvr"), ("lora_mvr", "frozen_mvr")],
            resamples=args.rgb_holdout_resamples,
            seed=args.seed,
            fp_budgets=(0.30, 0.425),
            bonferroni_comparisons=3,
        )

        print(f"[MR-24] Running paired folder bootstrap on RGB val600 & Clean-B400 ({args.secondary_resamples} resamples)...")
        boot_rgb_val600 = paired_sar_bootstrap(
            models_preds={
                "yolo11s": preds_cache["rgb_val600_yolo11s"],
                "frozen_mvr": preds_cache["rgb_val600_frozen_mvr"],
                "lora_mvr": preds_cache["rgb_val600_lora_mvr"],
            },
            ground_truth=val600_gt,
            image_ids=val600_ids,
            group_of=val600_grp,
            pairs=[("yolo11s", "frozen_mvr"), ("yolo11s", "lora_mvr"), ("lora_mvr", "frozen_mvr")],
            resamples=args.secondary_resamples,
            seed=args.seed,
            fp_budgets=(0.30, 0.425),
            bonferroni_comparisons=3,
        )

        boot_clean_b400 = paired_sar_bootstrap(
            models_preds={
                "yolo_b400": preds_cache["rgb_clean_b400_yolo11s"],
                "frozen_b400": preds_cache["rgb_clean_b400_frozen"],
            },
            ground_truth=val600_gt,
            image_ids=val600_ids,
            group_of=val600_grp,
            pairs=[("yolo_b400", "frozen_b400")],
            resamples=args.secondary_resamples,
            seed=args.seed,
            fp_budgets=(0.30, 0.425),
            bonferroni_comparisons=1,
        )

        # Thermal val600 has only 3 sequences (052/073/077), so we pair at image level
        # (600 paired images) AND report exact per-sequence metrics separately!
        print(f"[MR-24] Running paired image bootstrap on Thermal IR val600 ({args.secondary_resamples} resamples; 3-seq caveat noted)...")
        ir_img_grp = {iid: str(iid) for iid in ir_val_ids}
        boot_ir_val600 = paired_sar_bootstrap(
            models_preds={
                "yolo_t1000": preds_cache["ir_val600_yolo_t1000"],
                "frozen_t1000": preds_cache["ir_val600_frozen_t1000"],
                "lora_t3000": preds_cache["ir_val600_lora_t3000"],
                "dino_unet_pseudo": preds_cache["ir_val600_dino_unet_pseudo_16c6"],
                "dino_unet_box": preds_cache["ir_val600_dino_unet_box_16c6"],
            },
            ground_truth=ir_val_gt,
            image_ids=ir_val_ids,
            group_of=ir_img_grp,
            pairs=[
                ("yolo_t1000", "frozen_t1000"),
                ("yolo_t1000", "lora_t3000"),
                ("yolo_t1000", "dino_unet_pseudo"),
                ("dino_unet_pseudo", "frozen_t1000"),
                ("dino_unet_pseudo", "lora_t3000"),
                ("lora_t3000", "frozen_t1000"),
            ],
            resamples=args.secondary_resamples,
            seed=args.seed,
            fp_budgets=(0.30, 0.425),
            bonferroni_comparisons=6,
        )

        boot_all = {
            "rgb_holdout1200": boot_rgb_h1200,
            "rgb_val600": boot_rgb_val600,
            "rgb_clean_b400": boot_clean_b400,
            "ir_val600": boot_ir_val600,
        }

        # -------------------------------------------------------------------
        # Reference Integration: Already-Evaluated SAR Suites (MR-23 & MR-18C)
        # + Read-Only Historical Protected TEST Record (ZERO recomputation)
        # -------------------------------------------------------------------
        mr23_ref = json.loads((args.repo_root / "docs/benchmarks/mr23_joint_dino_unet_fcos_2026-12-11.json").read_text())
        mr18c_ref = json.loads((args.repo_root / "docs/benchmarks/mr18c_aos_pose_correction_2026-12-11.json").read_text())

        # Historical Phase 16A.17 raw pre-NMS vs post-NMS note
        p16a17_path = out_root / "phase16a17_error_decomposition_20261208_final/summary.json"
        raw_cand_note = (
            "Saved historical predictions on disk are post-NMS (YOLO conf>=0.001, DINOv3 Full-MVR top-300 post-NMS conf>=~0.09). "
            "Pre-NMS raw grid logits were not persisted; Phase 16A.17 audited post-NMS candidate coverage and established that "
            "confidence ranking / thresholding — not total candidate absence — accounts for most missed GTs at locked operating points."
        )
        if p16a17_path.exists():
            p17 = json.loads(p16a17_path.read_text())
            raw_cand_note += f" (Phase 16A.17 verified W&B run: {p17.get('wandb_run_id', 'preserved')})."

        protected_test_readonly_record = [
            {
                "dataset": "ForestPersonsIR test1376 (PROTECTED — NOT RECOMPUTED)",
                "recomputed": False,
                "models": "Thermal YOLO11s t1000: AP 0.6172 / R50 0.996 / FP 0.7253; Thermal Frozen t1000: AP 0.3678 / R50 0.961 / FP 0.4397; Thermal LoRA t3000: AP 0.3511 / R50 0.962 / FP 0.4520",
                "source_report": "docs/reports/phase6_thermal_generalization & Phase 16A.6",
            },
            {
                "dataset": "POP protected_test900 (PROTECTED — NOT RECOMPUTED)",
                "recomputed": False,
                "models": "Zero-shot Frozen AP 0.044; Adapt100 AP 0.256; Mixed 1:1 Replay AP 0.260 (preserved IR source retention)",
                "source_report": "Phase 16A.5 / 16A.5.1 POP adaptation reports",
            },
            {
                "dataset": "AIResQ Benchmark 1,988 images (PROTECTED INDEPENDENT — NOT RECOMPUTED)",
                "recomputed": False,
                "models": "Source-locked recall on 2,643 GT: Thermal YOLO11s 76/2643 (2.88%), Frozen 20/2643 (0.76%), LoRA 20/2643 (0.76%); all exceeded 0.425 FP/image",
                "source_report": "docs/reports/phase16c2_airesq_locked_transfer_2026-12-10.md",
            },
            {
                "dataset": "AOS TEST split F0-F7/F9/F11 (PROTECTED — NOT RECOMPUTED)",
                "recomputed": False,
                "models": "Published Schedl/Kurmi/Bimber YOLOv3-SPP TEST-only JSONs evaluated at IoU=0.25 in original paper; strictly separated from MR-18A/B/C TRAIN+VALID benchmarks",
                "source_report": "docs/reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md",
            },
        ]

        missing_predictions_audit = [
            {
                "experiment": "MR-08 / MR-17 Stage 1 (AOS Single vs Integral Fusion, 80 TRAIN+VALID pairs)",
                "status": "aggregate_only_no_saved_raw_preds",
                "note": "Only aggregate IoU50/75 metrics were stored in aggregate.json (no per-box prediction JSON persisted); preserved honestly without rerunning inference.",
            },
            {
                "experiment": "MR-18B (AOS Automatic Visibility Optimization, 40 TRAIN+VALID viewpoints)",
                "status": "aggregate_only_no_saved_raw_preds",
                "note": "Superseded on exact same 40 viewpoints by MR-18C, which already evaluated all 22 controlled arms with the full SAR IoU25/50/75 suite.",
            },
            {
                "experiment": "Phase 16C.7 DinoUNetInspired calibrated predictions (cal_0425/cal_030)",
                "status": "post_component_unthresholded_verified",
                "note": "Saved val600_predictions JSONs retain all post-component candidates (min_score=0.3734 for pseudo, 0.8723 for box), enabling exact reproduction of Phase 16C.7 AP/AP50/AP75/Recall/FP.",
            },
        ]

        # Build flat tables
        all_flat_rows = [flatten_run_row(r) for r in results]
        boot_flat_rows: list[dict[str, Any]] = []
        for bname, bobj in boot_all.items():
            for pr in bobj["pairwise"]:
                boot_flat_rows.append({"benchmark": bname, "n_groups": bobj["n_groups"], "resamples": bobj["resamples"], **pr})

        err_flat_rows: list[dict[str, Any]] = []
        cal_sar_rows: list[dict[str, Any]] = []
        for r in results:
            ed = r["error_decomposition"]
            go = ed["gt_outcomes"]
            ga = ed["approx_iou25_50_geometry"]
            f50 = ed["fp_taxonomy_iou50"]
            f25 = ed["fp_taxonomy_iou25"]
            err_flat_rows.append({
                "family": r["family"],
                "run_id": r["run_id"],
                "model_name": r["model_name"],
                "total_gt": go["total_gt"],
                "tp_iou75": go["op_tp_iou75"],
                "tp_iou50_75": go["op_tp_iou50_75"],
                "approx_iou25_50": go["op_approx_iou25_50"],
                "weak_iou10_25": go["op_weak_iou10_25"],
                "missed_lt10": go["op_missed_lt10"],
                "recovered_50_to_25": go["recovered_unique_persons_iou50_to_iou25"],
                "rec_vis20": ed["recovered_by_visibility"].get("20", 0),
                "rec_vis40": ed["recovered_by_visibility"].get("40", 0),
                "rec_vis70": ed["recovered_by_visibility"].get("70", 0),
                "rec_vis100": ed["recovered_by_visibility"].get("100", 0),
                "rec_small": ed["recovered_small_gt"],
                "saved_cand50_missed_op": go["saved_cand_iou50_missed_at_op"],
                "saved_cand25_missed_op": go["saved_cand_iou25_missed_at_op"],
                "no_saved_cand25": go["no_saved_cand_iou25"],
                "approx_oversized": ga["oversized_gt_1_5x"],
                "approx_undersized": ga["undersized_lt_0_67x"],
                "approx_center_shift": ga["center_shifted_norm_gt_0_20"],
                "approx_shape_only": ga["shape_or_edge_only"],
                "fp50_approx_loc": f50["approx_loc_025_050"],
                "fp50_weak_loc": f50["weak_loc_010_025"],
                "fp50_dup": f50["duplicate_iou50"] + f50["duplicate_iou25"],
                "fp50_bg": f50["background_lt_010"],
                "fp25_weak_loc": f25["weak_loc_010_025"],
                "fp25_dup": f25["duplicate_iou25"],
                "fp25_bg": f25["background_lt_010"],
            })
            for ck, cv in r["calibration_sar_operating_points"].items():
                cal_sar_rows.append({"family": r["family"], "run_id": r["run_id"], "model_name": r["model_name"], "cal_spec": ck, **cv})

        # Generate all 8 programmatic visualizations
        print("[MR-24] Generating 8 visualizations...")
        charts = generate_visualizations(vis_dir, by_id, boot_all)

        # Update cumulative workbook (51 -> 53 sheets)
        wb_out = args.output_dir / "LogXY_Benchmark_20261212_mr24.xlsx"
        n_sheets = update_workbook(args.workbook_in, wb_out, all_flat_rows, boot_flat_rows, err_flat_rows)
        print(f"[MR-24] Updated cumulative workbook ({n_sheets} sheets): {wb_out.name}")

        # Export local + sanitized repo CSVs/JSON
        repo_bench = args.repo_root / "docs" / "benchmarks"
        for target_dir, suffix in [(args.output_dir, ""), (repo_bench, "_2026-12-12")]:
            write_csv(target_dir / f"mr24_sar_all_families{suffix}.csv", all_flat_rows)
            write_csv(target_dir / f"mr24_paired_bootstrap_gaps{suffix}.csv", boot_flat_rows)
            write_csv(target_dir / f"mr24_localization_error_decomposition{suffix}.csv", err_flat_rows)
            write_csv(target_dir / f"mr24_calibration_iou25_vs_iou50{suffix}.csv", cal_sar_rows)

        # Sanitized aggregate JSON (zero personal paths)
        aggregate = {
            "phase": "MR-24 Historical SAR Benchmark Re-evaluation",
            "date": "2026-12-12",
            "mode": "saved_predictions_only_zero_retraining_zero_inference",
            "protected_test_untouched": True,
            "reproduction_all_passed": len(repro_failures) == 0,
            "reproduction_failures": repro_failures,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "n_runs_evaluated": len(results),
            "visualizations_count": len(charts),
            "visualizations": charts,
            "workbook_sheets": n_sheets,
            "raw_candidate_provenance_note": raw_cand_note,
            "runs": all_flat_rows,
            "paired_bootstrap": {
                k: {"n_groups": v["n_groups"], "resamples": v["resamples"], "seed": v["seed"], "model_points": v["model_points"], "pairwise": v["pairwise"]}
                for k, v in boot_all.items()
            },
            "error_decomposition_rows": err_flat_rows,
            "calibration_sar_rows": cal_sar_rows,
            "mr23_sar_reference_summary": {
                "source": "docs/benchmarks/mr23_joint_dino_unet_fcos_2026-12-11.json",
                "arm_c_val600": next(r for r in mr23_ref["val600_sar_rows"] if r["arm_id"] == "arm_c_dino_unet_seg" and abs(r["cal_budget"] - 0.425) < 1e-6),
                "arm_d_lam1_fcos_val600": next(r for r in mr23_ref["val600_sar_rows"] if r["arm_id"] == "arm_d_joint_lam1.0" and r["infer_mode"] == "fcos_only" and abs(r["cal_budget"] - 0.425) < 1e-6),
            },
            "mr18c_sar_reference_summary": {
                "source": "docs/benchmarks/mr18c_aos_pose_correction_2026-12-11.json",
                "wandb_run_id": mr18c_ref.get("wandb", {}).get("run_id"),
                "note": "Already evaluated with identical evaluate_sar_detection_suite on 40 calibrated TRAIN+VALID AOS viewpoints across 22 R/N/norm arms.",
            },
            "missing_or_aggregate_only_audit": missing_predictions_audit,
            "protected_test_readonly_record": protected_test_readonly_record,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        (args.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
        (repo_bench / "mr24_historical_sar_reevaluation_2026-12-12.json").write_text(
            json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
        )

        # Log aggregate tables & native W&B charts (zero raw data/images/predictions)
        t_all = tracker.log_table(
            "mr24_sar_all_families",
            columns=list(all_flat_rows[0].keys()),
            rows=[[r[k] for k in all_flat_rows[0].keys()] for r in all_flat_rows],
        )
        t_boot = tracker.log_table(
            "mr24_paired_bootstrap_gaps",
            columns=list(boot_flat_rows[0].keys()),
            rows=[[r[k] for k in boot_flat_rows[0].keys()] for r in boot_flat_rows],
        )
        t_err = tracker.log_table(
            "mr24_localization_error_decomposition",
            columns=list(err_flat_rows[0].keys()),
            rows=[[r[k] for k in err_flat_rows[0].keys()] for r in err_flat_rows],
        )
        if cal_sar_rows:
            tracker.log_table(
                "mr24_calibration_iou25_vs_iou50",
                columns=list(cal_sar_rows[0].keys()),
                rows=[[r[k] for k in cal_sar_rows[0].keys()] for r in cal_sar_rows],
            )
        tracker.log_native_bar("mr24_ap25_by_run", t_all, label="run_id", value="AP25", title="MR-24 AP25 across Historical Non-TEST Benchmarks")
        tracker.log_native_bar("mr24_froc25_0425_by_run", t_all, label="run_id", value="FROC25_0425", title="MR-24 FROC@IoU25 (0.425 FP/img) across Runs")
        tracker.log_native_bar("mr24_recovered_persons", t_err, label="run_id", value="recovered_50_to_25", title="MR-24 Unique People Recovered (IoU50 -> IoU25)")
        tracker.log_native_bar("mr24_paired_gap_pp", t_boot, label="metric", value="diff_pp", title="MR-24 Paired Model Performance Gaps (pp)")

        # Headline W&B summary metrics
        tracker.update_summary({
            "n_runs_evaluated": len(results),
            "reproduction_all_passed": len(repro_failures) == 0,
            "rgb_h1200/yolo_AP25": by_id["rgb_h1200_yolo11s"]["ranked"]["AP25"],
            "rgb_h1200/frozen_AP25": by_id["rgb_h1200_frozen_mvr"]["ranked"]["AP25"],
            "rgb_h1200/lora_AP25": by_id["rgb_h1200_lora_mvr"]["ranked"]["AP25"],
            "rgb_h1200/yolo_FROC25_0425": by_id["rgb_h1200_yolo11s"]["ranked"]["froc25"]["0.425"],
            "rgb_h1200/frozen_FROC25_0425": by_id["rgb_h1200_frozen_mvr"]["ranked"]["froc25"]["0.425"],
            "rgb_h1200/lora_FROC25_0425": by_id["rgb_h1200_lora_mvr"]["ranked"]["froc25"]["0.425"],
            "ir_val600/yolo_t1000_AP25": by_id["ir_val600_yolo_t1000"]["ranked"]["AP25"],
            "ir_val600/frozen_t1000_AP25": by_id["ir_val600_frozen_t1000"]["ranked"]["AP25"],
            "ir_val600/lora_t3000_AP25": by_id["ir_val600_lora_t3000"]["ranked"]["AP25"],
            "ir_val600/dino_unet_pseudo_16c6_AP25": by_id["ir_val600_dino_unet_pseudo_16c6"]["ranked"]["AP25"],
            "workbook_sheets": n_sheets,
            "runtime_seconds": aggregate["runtime_seconds"],
        })
        print(f"[MR-24] COMPLETE in {aggregate['runtime_seconds']:.1f}s | W&B: {tracker.run_url}")
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
