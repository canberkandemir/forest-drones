#!/usr/bin/env python3
"""Complete Phase 16C.1 sensitivity tables, charts, and aggregate W&B evidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from forestpersons.detection import box_iou
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.statistical_validation import (
    folder_counts_at_threshold,
    froc_curve,
    froc_operating_point,
    load_json,
    match_ranked_outcomes,
    paired_folder_samples,
    partial_froc_area,
    percentile_interval,
    resolve_artifact_path,
    weighted_ap,
)
from scripts.consolidate_forestpersons_detector_benchmark import flatten, load_predictions, load_split

COLORS = {"yolo11s": "#008C95", "frozen_mvr": "#2563EB", "lora_mvr": "#7C3AED"}
LABELS = {"yolo11s": "YOLO11s", "frozen_mvr": "Frozen DINOv3", "lora_mvr": "LoRA DINOv3"}
PAIRS = (("yolo11s", "frozen_mvr"), ("yolo11s", "lora_mvr"), ("lora_mvr", "frozen_mvr"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    add_wandb_arguments(parser)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def interval(values: np.ndarray) -> tuple[float, float]:
    return percentile_interval(values, 0.95)


def save_figure(fig: Any, directory: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16C.1 final aggregation requires online W&B")
    config = load_json(args.config)
    summary_path = args.analysis_dir / "summary.json"
    summary = load_json(summary_path)
    if summary["population"] != {"images": 1200, "ground_truth": 1461, "folders": 50}:
        raise ValueError("Accepted analysis population changed")
    figures = args.analysis_dir / "figures"; figures.mkdir(exist_ok=True)
    manifest_path = resolve_artifact_path(config["manifest"], args.artifact_root)
    image_ids, gt_by_image, _samples, manifest = load_split(args.artifact_root / "data", manifest_path)
    folders = sorted({str(row["folder"]) for row in manifest["images"]})
    folder_index = {name: index for index, name in enumerate(folders)}
    image_folder = {int(row["image_id"]): folder_index[str(row["folder"])] for row in manifest["images"]}
    images_by = np.zeros(len(folders), dtype=int); gt_by = np.zeros(len(folders), dtype=int)
    visibility_by = {value: np.zeros(len(folders), dtype=int) for value in (20, 40, 70, 100)}
    for image_id in image_ids:
        folder = image_folder[image_id]; images_by[folder] += 1
        for gt in gt_by_image[image_id]:
            gt_by[folder] += 1; visibility_by[int(gt.visibility_level)][folder] += 1
    samples = paired_folder_samples(len(folders), config["bootstrap"]["resamples"], config["bootstrap"]["seed"])
    ones = np.ones(len(folders), dtype=int)

    outcomes: dict[str, dict[float, Any]] = {}; locked_arrays: dict[str, dict[str, np.ndarray]] = {}
    curve_rows: list[dict[str, Any]] = []; operating_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []; coverage_rows: list[dict[str, Any]] = []
    per_folder: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    grid = np.linspace(0.0, 0.425, 18)
    for model, spec in config["models"].items():
        predictions = load_predictions(resolve_artifact_path(spec["predictions"], args.artifact_root), image_ids)
        outcomes[model] = {
            iou: match_ranked_outcomes(gt_by_image, predictions, image_ids, image_folder, iou)
            for iou in (0.5, 0.75)
        }
        tp, fp, visibility_tp = folder_counts_at_threshold(outcomes[model][0.5], float(spec["locked_threshold"]), len(folders))
        locked_arrays[model] = {
            "recall": (samples @ tp) / (samples @ gt_by),
            "FP_per_image": (samples @ fp) / (samples @ images_by),
            **{f"R{v}": (samples @ visibility_tp[v]) / (samples @ visibility_by[v]) for v in visibility_by},
        }
        for metric, values in locked_arrays[model].items():
            low, high = interval(values)
            sensitivity_rows.append({"analysis": "locked_threshold", "model": model, "metric": metric, "estimate": summary["results"][model]["point"].get(metric), "ci95_low": low, "ci95_high": high})
        for iou in (0.5, 0.75):
            full_curve = froc_curve(outcomes[model][iou], ones, images_by, gt_by, visibility_by)
            area = partial_froc_area(full_curve, 0.425)
            sensitivity_rows.append({"analysis": "partial_froc", "model": model, "metric": f"pFROC_IoU{iou:.2f}", "estimate": area["normalized_area"], "ci95_low": None, "ci95_high": None})
            for budget in grid:
                point = froc_operating_point(outcomes[model][iou], ones, images_by, gt_by, visibility_by, float(budget))
                curve_rows.append({"model": model, "iou": iou, "budget": float(budget), **point})
            for source_row in summary["froc"]:
                if source_row["model"] != model or float(source_row["iou"]) != iou:
                    continue
                threshold = float(source_row["threshold"])
                threshold_tp, threshold_fp, threshold_vis = folder_counts_at_threshold(outcomes[model][iou], threshold, len(folders))
                recall_values = (samples @ threshold_tp) / (samples @ gt_by)
                fp_values = (samples @ threshold_fp) / (samples @ images_by)
                row = dict(source_row); row["normalized_partial_froc_area"] = area["normalized_area"]
                row["_recall_values"] = recall_values; row["_fp_values"] = fp_values
                for visibility in visibility_by:
                    row[f"_R{visibility}_values"] = (samples @ threshold_vis[visibility]) / (samples @ visibility_by[visibility])
                operating_rows.append(row)
        for folder_name, folder_id in folder_index.items():
            count = ones.copy(); count[folder_id] = 0
            ap75, _ = weighted_ap(outcomes[model][0.75], count, gt_by)
            denominator = gt_by.sum() - gt_by[folder_id]
            recall = (tp.sum() - tp[folder_id]) / denominator
            sensitivity_rows.append({"analysis": "leave_one_folder_out", "model": model, "metric": "AP75", "folder": folder_name, "estimate": ap75, "ci95_low": None, "ci95_high": None})
            sensitivity_rows.append({"analysis": "leave_one_folder_out", "model": model, "metric": "recall", "folder": folder_name, "estimate": recall, "ci95_low": None, "ci95_high": None})
            per_folder[model][folder_name] = {"recall": tp[folder_id] / gt_by[folder_id], "FP_per_image": fp[folder_id] / images_by[folder_id]}
        for iou in (0.5, 0.75):
            covered = np.zeros(len(folders), dtype=int)
            for image_id in image_ids:
                folder = image_folder[image_id]
                for gt in gt_by_image[image_id]:
                    best = max((box_iou(gt.box, pred.box) for pred in predictions[image_id]), default=0.0)
                    covered[folder] += int(best >= iou)
            values = (samples @ covered) / (samples @ gt_by); low, high = interval(values)
            coverage_rows.append({"model": model, "iou": iou, "covered": int(covered.sum()), "ground_truth": int(gt_by.sum()), "fraction": float(covered.sum()/gt_by.sum()), "ci95_low": low, "ci95_high": high})
            for folder_name, folder_id in folder_index.items(): per_folder[model][folder_name][f"IoU{iou:.2f}_coverage"] = covered[folder_id] / gt_by[folder_id]

    pairwise_rows = list(summary["pairwise"])
    for first, second in PAIRS:
        for metric in ("recall", "FP_per_image", "R20", "R40", "R70", "R100"):
            values = locked_arrays[first][metric] - locked_arrays[second][metric]; low, high = interval(values)
            pairwise_rows.append({"first": first, "second": second, "metric": metric, "point_difference": summary["results"][first]["point"][metric]-summary["results"][second]["point"][metric], "ci95_low": low, "ci95_high": high, "simultaneous_ci_low": None, "simultaneous_ci_high": None, "analysis": "locked_threshold"})
        for iou in (0.5, 0.75):
            for budget in config["froc"]["fp_budgets"]:
                first_row = next(row for row in operating_rows if row["model"]==first and row["iou"]==iou and row["budget"]==budget)
                second_row = next(row for row in operating_rows if row["model"]==second and row["iou"]==iou and row["budget"]==budget)
                for metric in ("recall", "R20", "R40", "R70", "R100"):
                    values = first_row[f"_{metric}_values"] - second_row[f"_{metric}_values"]; low, high = interval(values)
                    pairwise_rows.append({"first": first, "second": second, "metric": metric, "iou": iou, "budget": budget, "point_difference": first_row[metric]-second_row[metric], "ci95_low": low, "ci95_high": high, "simultaneous_ci_low": None, "simultaneous_ci_high": None, "analysis": "froc_fixed_threshold"})
    clean_operating = [{k:v for k,v in row.items() if not k.startswith("_")} for row in operating_rows]
    folder_rows = [{"model": model, "folder": folder, "images": int(images_by[folder_index[folder]]), "ground_truth": int(gt_by[folder_index[folder]]), **metrics} for model in LABELS for folder,metrics in per_folder[model].items()]
    write_csv(args.analysis_dir/"paired_all_metrics.csv", pairwise_rows); write_csv(args.analysis_dir/"froc_curve_data.csv", curve_rows); write_csv(args.analysis_dir/"froc_operating_points_complete.csv", clean_operating); write_csv(args.analysis_dir/"candidate_coverage.csv", coverage_rows); write_csv(args.analysis_dir/"sensitivity_results.csv", sensitivity_rows); write_csv(args.analysis_dir/"folder_metrics_complete.csv", folder_rows)

    # Overall FROC figures.
    for iou in (0.5, 0.75):
        fig, ax = plt.subplots(figsize=(7.2,5.0))
        for model in LABELS:
            rows=[r for r in curve_rows if r["model"]==model and r["iou"]==iou]
            ax.plot([r["fp_per_image"] for r in rows],[r["recall"] for r in rows],marker="o",label=LABELS[model],color=COLORS[model])
        ax.axvline(.425,color="black",ls="--",lw=1,label="0.425 budget"); ax.set(xlabel="False positives per image",ylabel=f"Recall at IoU≥{iou:.2f}",xlim=(0,.44),ylim=(0,1),title=f"ForestPersons holdout1200 FROC — IoU≥{iou:.2f}"); ax.grid(alpha=.25); ax.legend(); save_figure(fig,figures,f"overall_froc_iou{int(iou*100)}")
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True)
    for ax,visibility in zip(axes.ravel(),(20,40,70,100)):
        for model in LABELS:
            rows=[r for r in curve_rows if r["model"]==model and r["iou"]==.5]; ax.plot([r["fp_per_image"] for r in rows],[r["visibility_recall"][str(visibility)] for r in rows],color=COLORS[model],label=LABELS[model])
        ax.axvline(.425,color="black",ls="--",lw=1); ax.set_title(f"Visibility {visibility} (GT={int(visibility_by[visibility].sum())})"); ax.grid(alpha=.25)
    axes[1,0].set_xlabel("FP/image"); axes[1,1].set_xlabel("FP/image"); axes[0,0].set_ylabel("Recall"); axes[1,0].set_ylabel("Recall"); axes[0,0].legend(); save_figure(fig,figures,"visibility_froc_iou50")
    fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(3); width=.34
    for offset,metric in ((-width/2,"AP"),(width/2,"AP75")):
        means=[summary["results"][m]["point"][metric] for m in LABELS]; lows=[summary["results"][m]["bootstrap"][metric]["ci_low"] for m in LABELS]; highs=[summary["results"][m]["bootstrap"][metric]["ci_high"] for m in LABELS]
        ax.bar(x+offset,means,width,label=metric,color=[COLORS[m] for m in LABELS],alpha=.75); ax.errorbar(x+offset,means,yerr=[np.array(means)-lows,np.array(highs)-means],fmt="none",color="black",capsize=3)
    ax.set_xticks(x,[LABELS[m] for m in LABELS]); ax.set(ylabel="COCO metric",ylim=(0,.75),title="Paired folder-bootstrap confidence intervals"); ax.legend(); ax.grid(axis="y",alpha=.25); save_figure(fig,figures,"ap_ap75_confidence_intervals")
    ap75_pairs=[r for r in pairwise_rows if r["metric"]=="AP75" and not r.get("analysis")]
    fig,ax=plt.subplots(figsize=(8,4.5)); y=np.arange(len(ap75_pairs)); values=np.array([r["point_difference"] for r in ap75_pairs]); low=np.array([r["simultaneous_ci_low"] for r in ap75_pairs]); high=np.array([r["simultaneous_ci_high"] for r in ap75_pairs]); ax.errorbar(values,y,xerr=[values-low,high-values],fmt="o",color="#333333",capsize=4); ax.axvline(0,color="black",lw=1); ax.set_yticks(y,[f"{LABELS[r['first']]} − {LABELS[r['second']]}" for r in ap75_pairs]); ax.set(xlabel="AP75 difference (98.33% simultaneous CI)",title="Primary paired comparisons"); ax.grid(axis="x",alpha=.25); save_figure(fig,figures,"pairwise_ap75_forest")
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,iou in zip(axes,(.5,.75)):
        for model in LABELS:
            rows=[r for r in clean_operating if r["model"]==model and r["iou"]==iou]; ax.plot([r["budget"] for r in rows],[r["recall"] for r in rows],marker="o",color=COLORS[model],label=LABELS[model])
        ax.axvline(.425,color="black",ls="--",lw=1); ax.set(xlabel="Target FP/image",title=f"IoU≥{iou:.2f}"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Recall"); axes[0].legend(); save_figure(fig,figures,"matched_fp_budget_recall")
    fig,ax=plt.subplots(figsize=(12,5)); names=folders; diff=[per_folder["yolo11s"][f]["IoU0.75_coverage"]-per_folder["frozen_mvr"][f]["IoU0.75_coverage"] for f in names]; ax.bar(np.arange(len(names)),diff,color=["#008C95" if v>=0 else "#2563EB" for v in diff]); ax.axhline(0,color="black",lw=1); ax.set_xticks(np.arange(len(names)),[n.split("_")[0] for n in names],rotation=90); ax.set(ylabel="YOLO − Frozen IoU75 coverage",xlabel="Released folder ID",title="Folder-level localization difference"); ax.grid(axis="y",alpha=.25); save_figure(fig,figures,"folder_iou75_differences")
    fig,ax=plt.subplots(figsize=(12,5));
    for model in LABELS:
        rows=[r for r in sensitivity_rows if r["analysis"]=="leave_one_folder_out" and r["model"]==model and r["metric"]=="AP75"]; ax.plot(np.arange(len(rows)),[r["estimate"] for r in rows],color=COLORS[model],label=LABELS[model])
    ax.set_xticks(np.arange(len(folders)),[n.split("_")[0] for n in folders],rotation=90); ax.set(ylabel="AP75 after omitting folder",xlabel="Omitted released folder",title="Leave-one-folder-out AP75 sensitivity"); ax.grid(alpha=.25); ax.legend(); save_figure(fig,figures,"leave_one_folder_out_ap75")

    final={"accepted_primary_run":summary["wandb"],"failed_historical_run":{"run_id":"leb2xox2","accepted":False,"reason":"floating-point IoU lookup failure before results"},"pairwise_all_metrics":pairwise_rows,"froc_operating_points":clean_operating,"candidate_coverage":coverage_rows,"partial_froc":[r for r in sensitivity_rows if r["analysis"]=="partial_froc"],"runtime":summary["runtime_seconds"],"limitations":summary["limitations"]}
    (args.analysis_dir/"final_statistics.json").write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")
    tracker=ExperimentTracker.start(replace(wandb_config_from_args(args),run_name="phase16c1_final_aggregate",group="phase16c1_statistical_validation",phase="phase16c1",tags=("phase16c1","aggregate","froc","bootstrap")),config={"phase":"16C.1","source_run":"zrvtirsz","bootstrap_resamples":10000,"saved_predictions_only":True},job_type="reporting")
    try:
        pair_table=tracker.log_table("paired_all_metrics",columns=list(pairwise_rows[0]),rows=[[row.get(k) for k in pairwise_rows[0]] for row in pairwise_rows]); tracker.log_native_bar("paired_differences",pair_table,label="metric",value="point_difference",title="Paired detector differences")
        curve_table=tracker.log_table("froc_curves",columns=["model","iou","budget","fp_per_image","recall"],rows=[[r[k] for k in ["model","iou","budget","fp_per_image","recall"]] for r in curve_rows]); tracker.log_native_line("froc_recall",curve_table,x="fp_per_image",y="recall",title="FROC recall")
        tracker.log_table("candidate_coverage",columns=list(coverage_rows[0]),rows=[[r[k] for k in coverage_rows[0]] for r in coverage_rows]); tracker.update_summary({"bootstrap_resamples":10000,"accepted_source_run":1,"figures":len(list(figures.glob("*.png")))})
    finally:
        final["aggregate_wandb"]={"run_id":tracker.run_id,"url":tracker.run_url}; tracker.finish(); (args.analysis_dir/"final_statistics.json").write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__": main()
