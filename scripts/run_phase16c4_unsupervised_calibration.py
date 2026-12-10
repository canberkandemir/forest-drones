#!/usr/bin/env python3
"""Run Phase 16C.4 unsupervised per-sequence/flight threshold calibration on saved predictions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forestpersons import ForestPersonsDataset
from forestpersons.detection import xywh_to_xyxy
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.unsupervised_calibration import (
    METHODS,
    evaluate_grouped_unsupervised_calibration,
    fit_source_calibration_stats,
)


def load_coco_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_image: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in rows:
        iid = int(row["image_id"])
        box = xywh_to_xyxy([float(v) for v in row["bbox"]])
        by_image[iid].append(EvaluationPrediction(iid, box, float(row["score"])))
    return by_image


def load_sqlite_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    by_image: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for image_id, payload in db.execute("select id, boxes from predictions"):
        iid = int(image_id)
        for item in json.loads(payload):
            by_image[iid].append(
                EvaluationPrediction(iid, [float(v) for v in item["box"]], float(item["confidence"]))
            )
    db.close()
    return by_image


def load_coco_gt_and_groups(
    coco_path: Path,
    group_fn,
    image_id_filter: set[int] | None = None,
) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], dict[str, list[int]]]:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = coco["images"]
    if image_id_filter is not None:
        images = [img for img in images if int(img["id"]) in image_id_filter]
    image_ids = [int(img["id"]) for img in images]
    id_set = set(image_ids)
    groups: dict[str, list[int]] = defaultdict(list)
    for img in images:
        groups[group_fn(img)].append(int(img["id"]))
    gt_by_image: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid not in id_set:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        vis = ann.get("visibility_level")
        if vis is None and isinstance(ann.get("attributes"), dict):
            vis = ann["attributes"].get("visibility")
        gt_by_image[iid].append(
            EvaluationGroundTruth(
                image_id=iid,
                annotation_id=int(ann["id"]),
                box=[x, y, x + w, y + h],
                visibility_level=int(vis) if vis is not None else None,
            )
        )
    return image_ids, gt_by_image, dict(groups)


def load_forestpersons_manifest_gt(
    data_root: Path,
    split: str,
    manifest_path: Path,
    group_mode: str = "batch",
) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], dict[str, list[int]]]:
    dataset = ForestPersonsDataset(data_root, split=split)
    by_id = {int(s.image_id): s for s in dataset.samples}
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    image_ids: list[int] = []
    gt_by_image: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        iid = int(row["image_id"])
        sample = by_id[iid]
        image_ids.append(iid)
        gt_by_image[iid] = list(annotations_to_eval_ground_truth(iid, sample.annotations))
        gname = "evaluation_batch" if group_mode == "batch" else Path(sample.file_name).parent.as_posix()
        groups[gname].append(iid)
    return image_ids, gt_by_image, dict(groups)


def pop_scene_from_file(img: dict[str, Any]) -> str:
    stem = Path(str(img["file_name"])).stem
    return stem.split("_", 1)[0]


def ir_seq_from_file(img: dict[str, Any]) -> str:
    return Path(str(img["file_name"])).parts[0]


def make_charts(summary_rows: list[dict[str, Any]], ir_seq_rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    saved: list[str] = []
    methods = list(METHODS)
    colors = {
        "fixed_source": "#6B7280",
        "rate_match": "#2563EB",
        "bg_quantile_shift": "#0F766E",
        "bg_logit_shift": "#D97706",
        "bg_quantile_plus_rate_cap": "#7C3AED",
    }

    # 1. FP/image & Recall across regimes
    regimes = []
    seen = set()
    for row in summary_rows:
        key = row["case_id"]
        if key not in seen:
            seen.add(key)
            regimes.append(key)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.0), sharex=True)
    x = np.arange(len(regimes))
    w = 0.16
    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2.0) * w
        fp_vals = [next(r["fp_per_image"] for r in summary_rows if r["case_id"] == c and r["method"] == method) for c in regimes]
        rec_vals = [next(r["recall"] for r in summary_rows if r["case_id"] == c and r["method"] == method) for c in regimes]
        axes[0].bar(x + offset, fp_vals, width=w, label=method, color=colors[method])
        axes[1].bar(x + offset, rec_vals, width=w, label=method, color=colors[method])
    axes[0].axhline(0.425, color="#DC2626", ls="--", lw=1.3, label="0.425 FP budget")
    axes[0].set_ylabel("FP / image")
    axes[0].set_title("Phase 16C.4 Unsupervised Threshold Adaptation — Transferred FP/image")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_ylabel("Recall (IoU ≥ 0.50)")
    axes[1].set_title("Operating Recall Across Shift Regimes")
    axes[1].set_xticks(x, regimes, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.0, 1.05)
    fig.tight_layout()
    p1 = out_dir / "unsupervised_calibration_overview.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(str(p1))

    # 2. ForestPersonsIR test1376 per-sequence Seq 055 / 076 / 084 spotlight
    if ir_seq_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
        ir_models = ["ir_frozen_t1000", "ir_lora_t3000", "ir_yolo_t1000"]
        seqs = ["055_FPV_Person_summer_forest", "076_FPV_Person_summer_forest", "084_FPV_Person_summer_forest"]
        seq_short = ["Seq 055", "Seq 076", "Seq 084"]
        sx = np.arange(len(seqs))
        for ax, model_id in zip(axes, ir_models):
            for idx, method in enumerate(methods):
                offset = (idx - (len(methods) - 1) / 2.0) * 0.16
                vals = [
                    next(
                        r["fp_per_image"]
                        for r in ir_seq_rows
                        if r["case_id"] == model_id and r["method"] == method and r["group"] == s
                    )
                    for s in seqs
                ]
                ax.bar(sx + offset, vals, width=0.16, label=method, color=colors[method])
            ax.axhline(0.425, color="#DC2626", ls="--", lw=1.2)
            ax.set_xticks(sx, seq_short)
            ax.set_title(model_id)
            ax.set_ylabel("FP / image")
        axes[0].legend(fontsize=7.5, loc="upper left")
        fig.suptitle("ForestPersonsIR test1376 Per-Sequence FP/image (Seq 076 Drift Containment)", y=1.02)
        fig.tight_layout()
        p2 = out_dir / "ir_test1376_per_sequence_fp.png"
        fig.savefig(p2, dpi=180, bbox_inches="tight")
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
        "--data-root",
        type=Path,
        default=default_paths.data,
        help="Dataset root (default: LOGXY_DATA_ROOT or <repo>/data)",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=default_paths.outputs,
        help="Historical outputs root containing saved predictions (default: LOGXY_OUTPUT_ROOT or <repo>/outputs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "phase16c4_unsupervised_calibration",
    )
    parser.add_argument("--fp-budget", type=float, default=0.425)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    if args.artifact_root is not None:
        data = args.artifact_root / "data"
        out = args.artifact_root / "outputs"
    else:
        data = args.data_root
        out = args.outputs_root

    # Load shared GT & group maps
    ir_cal_ids, _, _ = load_coco_gt_and_groups(
        data / "forestpersons_ir/pilot_400_100_600_20261110/annotations/calibration.json",
        ir_seq_from_file,
    )
    ir_test_ids, ir_test_gt, ir_test_groups = load_coco_gt_and_groups(
        data / "forestpersons_ir/official_test_1376_20261110/annotations/test.json",
        ir_seq_from_file,
    )

    p15_cal_ids, _, _ = load_forestpersons_manifest_gt(
        data, "train", out / "phase16a15_scene_disjoint_20261207/protocol_v8/calibration100.json", "batch"
    )
    _, p15_eval_gt, p15_eval_groups = load_forestpersons_manifest_gt(
        data, "train", out / "phase16a15_scene_disjoint_20261207/protocol_v8/locked_evaluation200.json", "batch"
    )

    pop_cal_manifest = json.loads(
        (data / "pop_song_2024/phase16a5_adaptation_20261126_v2/manifests/calibration200.json").read_text()
    )
    pop_cal_ids = [int(x["image_id"]) for x in pop_cal_manifest["images"]]
    pop_test_manifest = json.loads(
        (data / "pop_song_2024/phase16a5_adaptation_20261126_v2/manifests/protected_test900.json").read_text()
    )
    pop_test_id_set = {int(x["image_id"]) for x in pop_test_manifest["images"]}
    _, pop_test_gt, pop_test_groups = load_coco_gt_and_groups(
        data / "pop_song_2024/extracted/POP/test/Annotations/test.json",
        pop_scene_from_file,
        image_id_filter=pop_test_id_set,
    )

    airesq_ids, airesq_gt, airesq_groups = load_coco_gt_and_groups(
        out / "phase16c2_airesq/targets.json",
        lambda _img: "airesq_benchmark",
    )

    # Load calibration predictions
    ir_cal_frozen = load_coco_predictions(
        out / "forestpersons_ir/phase7_thermal_confidence_20261117/train1000_frozen_raw_cal100_val600/calibration_predictions_coco.json"
    )
    ir_cal_lora = load_coco_predictions(
        out / "forestpersons_ir/phase7_thermal_confidence_20261117/train3000_lora_raw_cal100_val600/calibration_predictions_coco.json"
    )
    ir_cal_yolo = load_coco_predictions(
        out / "forestpersons_ir/phase16a6_thermal_yolo_20261126/eval_train1000_cal100_val600/calibration_predictions_coco.json"
    )

    cases = [
        # Regime 1: ForestPersonsIR test1376 (per-sequence 055/076/084)
        {
            "case_id": "ir_frozen_t1000",
            "regime": "ForestPersonsIR test1376 (per-sequence)",
            "model": "Thermal Frozen train1000",
            "source_threshold": 0.61,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_frozen,
            "target_gt": ir_test_gt,
            "target_groups": ir_test_groups,
            "target_preds": load_coco_predictions(
                out / "forestpersons_ir/phase6_thermal_generalization_20261117/train1000_frozen_test055_076_084/test_predictions_coco.json"
            ),
        },
        {
            "case_id": "ir_lora_t3000",
            "regime": "ForestPersonsIR test1376 (per-sequence)",
            "model": "Thermal LoRA train3000",
            "source_threshold": 0.58,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_lora,
            "target_gt": ir_test_gt,
            "target_groups": ir_test_groups,
            "target_preds": load_coco_predictions(
                out / "forestpersons_ir/phase6_thermal_generalization_20261117/train3000_lora_test055_076_084/test_predictions_coco.json"
            ),
        },
        {
            "case_id": "ir_yolo_t1000",
            "regime": "ForestPersonsIR test1376 (per-sequence)",
            "model": "Thermal YOLO11s train1000",
            "source_threshold": 0.02,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_yolo,
            "target_gt": ir_test_gt,
            "target_groups": ir_test_groups,
            "target_preds": load_coco_predictions(
                out / "forestpersons_ir/phase16a6_thermal_yolo_20261126/eval_train1000_test1376/test_predictions_coco.json"
            ),
        },
        # Regime 2: ForestPersons RGB Phase 16A.15 evaluation200 (batch-level)
        {
            "case_id": "rgb_img_disjoint",
            "regime": "ForestPersons RGB eval200 (batch)",
            "model": "Frozen MVR image-disjoint",
            "source_threshold": 0.62,
            "cal_ids": p15_cal_ids,
            "cal_preds": load_coco_predictions(
                out / "phase16a15_scene_disjoint_20261207/matched_evaluation/baseline_calibration100_predictions_coco.json"
            ),
            "target_gt": p15_eval_gt,
            "target_groups": p15_eval_groups,
            "target_preds": load_coco_predictions(
                out / "phase16a15_scene_disjoint_20261207/matched_evaluation/baseline_locked_evaluation200_predictions_coco.json"
            ),
        },
        {
            "case_id": "rgb_scene_disjoint",
            "regime": "ForestPersons RGB eval200 (batch)",
            "model": "Frozen MVR folder-disjoint",
            "source_threshold": 0.61,
            "cal_ids": p15_cal_ids,
            "cal_preds": load_coco_predictions(
                out / "phase16a15_scene_disjoint_20261207/matched_evaluation/scene_disjoint_calibration100_predictions_coco.json"
            ),
            "target_gt": p15_eval_gt,
            "target_groups": p15_eval_groups,
            "target_preds": load_coco_predictions(
                out / "phase16a15_scene_disjoint_20261207/matched_evaluation/scene_disjoint_locked_evaluation200_predictions_coco.json"
            ),
        },
        # Regime 3: POP Thermal test900 (per-scene T1/T2/T3)
        {
            "case_id": "pop_zeroshot",
            "regime": "POP Thermal test900 (per-scene)",
            "model": "Thermal Frozen zero-shot",
            "source_threshold": 0.61,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_frozen,
            "target_gt": pop_test_gt,
            "target_groups": pop_test_groups,
            "target_preds": load_coco_predictions(
                out / "phase16a5_domain_adaptation_20261126/pop_zero_shot_manifest_v2/test_predictions_coco.json"
            ),
        },
        {
            "case_id": "pop_mixed_replay",
            "regime": "POP Thermal test900 (per-scene)",
            "model": "Thermal Mixed 1:1 replay",
            "source_threshold": 0.52,
            "cal_ids": pop_cal_ids,
            "cal_preds": load_coco_predictions(
                out / "phase16a5_1_mixed_domain_adaptation_20261126/pop_mixed_1to1_evaluation_v2/val_predictions_coco.json"
            ),
            "target_gt": pop_test_gt,
            "target_groups": pop_test_groups,
            "target_preds": load_coco_predictions(
                out / "phase16a5_1_mixed_domain_adaptation_20261126/pop_mixed_1to1_evaluation_v2/test_predictions_coco.json"
            ),
        },
        # Regime 4: AIResQ 1,988 thermal (zero-shot batch)
        {
            "case_id": "airesq_frozen",
            "regime": "AIResQ 1988 thermal (batch)",
            "model": "Thermal Frozen train1000",
            "source_threshold": 0.61,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_frozen,
            "target_gt": airesq_gt,
            "target_groups": airesq_groups,
            "target_preds": load_sqlite_predictions(out / "phase16c2_airesq/frozen.sqlite"),
        },
        {
            "case_id": "airesq_lora",
            "regime": "AIResQ 1988 thermal (batch)",
            "model": "Thermal LoRA train3000",
            "source_threshold": 0.58,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_lora,
            "target_gt": airesq_gt,
            "target_groups": airesq_groups,
            "target_preds": load_sqlite_predictions(out / "phase16c2_airesq/lora.sqlite"),
        },
        {
            "case_id": "airesq_yolo",
            "regime": "AIResQ 1988 thermal (batch)",
            "model": "Thermal YOLO11s train1000",
            "source_threshold": 0.02,
            "cal_ids": ir_cal_ids,
            "cal_preds": ir_cal_yolo,
            "target_gt": airesq_gt,
            "target_groups": airesq_groups,
            "target_preds": load_sqlite_predictions(out / "phase16c2_airesq/yolo.sqlite"),
        },
    ]

    # Verify Phase 16A.15 locked thresholds from summary.json directly so there is zero drift
    p15_summary = json.loads(
        (out / "phase16a15_scene_disjoint_20261207/matched_evaluation/summary.json").read_text()
    )
    for case in cases:
        if case["case_id"] == "rgb_img_disjoint":
            case["source_threshold"] = float(
                p15_summary["models"]["baseline"]["calibration100"]["locked_metrics"]["0.425"]["confidence_threshold"]
            )
        elif case["case_id"] == "rgb_scene_disjoint":
            case["source_threshold"] = float(
                p15_summary["models"]["scene_disjoint"]["calibration100"]["locked_metrics"]["0.425"]["confidence_threshold"]
            )

    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase16c4_unsupervised_per_sequence_calibration",
            group=tracking.group or "phase16c4_unsupervised_calibration",
            tags=(*tracking.tags, "phase16c4", "unsupervised-calibration", "saved-predictions"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="phase16c4_unsupervised_calibration",
        ),
        config={
            "phase": "16C.4",
            "methods": list(METHODS),
            "cases": [c["case_id"] for c in cases],
            "fp_budget": args.fp_budget,
            "label_free_target": True,
            "no_new_training_or_inference": True,
        },
        job_type="evaluation",
    )

    args.output_dir.mkdir(parents=True)
    summary_rows: list[dict[str, Any]] = []
    ir_seq_rows: list[dict[str, Any]] = []
    source_stats_map: dict[str, Any] = {}
    detailed_results: list[dict[str, Any]] = []

    for case in cases:
        stats = fit_source_calibration_stats(
            case["cal_preds"], case["cal_ids"], float(case["source_threshold"])
        )
        source_stats_map[case["case_id"]] = stats.to_dict()
        case_methods = []
        for method in METHODS:
            res = evaluate_grouped_unsupervised_calibration(
                case["target_gt"],
                case["target_preds"],
                case["target_groups"],
                stats,
                method,
                iou_threshold=0.50,
                fp_budget=args.fp_budget,
            )
            case_methods.append(res)
            summary_rows.append(
                {
                    "case_id": case["case_id"],
                    "regime": case["regime"],
                    "model": case["model"],
                    "method": method,
                    "source_threshold": stats.source_threshold,
                    "source_alert_rate": stats.source_alert_rate,
                    "recall": res["recall"],
                    "precision": res["precision"],
                    "F1": res["F1"],
                    "fp_per_image": res["fp_per_image"],
                    "max_group_fp_per_image": res["max_group_fp_per_image"],
                    "within_budget": res["within_budget"],
                    "all_groups_within_budget": res["all_groups_within_budget"],
                    "true_positives": res["true_positives"],
                    "false_positives": res["false_positives"],
                    "R20": res["R20"],
                    "R40": res["R40"],
                }
            )
            if case["case_id"].startswith("ir_"):
                for grp in res["per_group"]:
                    ir_seq_rows.append(
                        {"case_id": case["case_id"], "model": case["model"], "method": method, **grp}
                    )
        detailed_results.append(
            {
                "case_id": case["case_id"],
                "regime": case["regime"],
                "model": case["model"],
                "source_stats": stats.to_dict(),
                "methods": case_methods,
            }
        )

    charts = make_charts(summary_rows, ir_seq_rows, args.output_dir)

    # Aggregate W&B tables & charts
    cols = [
        "case_id", "regime", "model", "method", "recall", "precision", "F1",
        "fp_per_image", "max_group_fp_per_image", "within_budget", "all_groups_within_budget",
        "true_positives", "false_positives",
    ]
    tbl = tracker.log_table(
        "phase16c4_unsupervised_calibration",
        columns=cols,
        rows=[[row[c] for c in cols] for row in summary_rows],
    )
    method_summary_rows = []
    for method in METHODS:
        mrows = [r for r in summary_rows if r["method"] == method]
        method_summary_rows.append(
            [
                method,
                sum(1 for r in mrows if r["within_budget"]),
                len(mrows),
                float(np.mean([r["fp_per_image"] for r in mrows])),
                float(np.mean([r["recall"] for r in mrows])),
                float(np.mean([r["F1"] for r in mrows])),
            ]
        )
    method_tbl = tracker.log_table(
        "phase16c4_method_summary",
        columns=("method", "cases_within_budget", "total_cases", "mean_fp_per_image", "mean_recall", "mean_F1"),
        rows=method_summary_rows,
    )
    tracker.log_native_bar("phase16c4_mean_fp", method_tbl, label="method", value="mean_fp_per_image", title="Phase 16C.4 Mean FP/image across 10 shift cases")
    tracker.log_native_bar("phase16c4_mean_f1", method_tbl, label="method", value="mean_F1", title="Phase 16C.4 Mean F1 across 10 shift cases")
    tracker.log_native_bar("phase16c4_budget_compliance", method_tbl, label="method", value="cases_within_budget", title="Phase 16C.4 Cases meeting <=0.425 FP/image (of 10)")

    tracker.log_table(
        "phase16c4_ir_per_sequence",
        columns=("case_id", "method", "group", "threshold", "recall", "precision", "fp_per_image", "within_budget"),
        rows=[
            (r["case_id"], r["method"], r["group"], r["threshold"], r["recall"], r["precision"], r["fp_per_image"], r["within_budget"])
            for r in ir_seq_rows
        ],
    )
    tracker.update_summary(
        {
            "total_cases": len(cases),
            "fixed_source_within_budget": next(r[1] for r in method_summary_rows if r[0] == "fixed_source"),
            "best_within_budget_count": max(r[1] for r in method_summary_rows),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    aggregate = {
        "phase": "16C.4",
        "fp_budget": args.fp_budget,
        "wandb": wandb_meta,
        "method_summary": [
            {
                "method": r[0],
                "cases_within_budget": r[1],
                "total_cases": r[2],
                "mean_fp_per_image": r[3],
                "mean_recall": r[4],
                "mean_F1": r[5],
            }
            for r in method_summary_rows
        ],
        "summary_rows": summary_rows,
        "ir_per_sequence_rows": ir_seq_rows,
        "detailed": detailed_results,
        "charts": charts,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(json.dumps({"wandb": wandb_meta, "method_summary": aggregate["method_summary"]}, indent=2))


if __name__ == "__main__":
    main()
