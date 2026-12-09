#!/usr/bin/env python3
"""Run paired folder bootstrap and FROC from canonical saved predictions."""

from __future__ import annotations

import argparse, csv, json, time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons import ForestPersonsDataset
from forestpersons.evaluation import annotations_to_eval_ground_truth, evaluate_coco_style, evaluate_custom_metrics
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.statistical_validation import (froc_operating_point, load_json, match_ranked_outcomes, paired_folder_samples, percentile_interval, resolve_artifact_path, verify_inputs, weighted_ap)
from scripts.consolidate_forestpersons_detector_benchmark import flatten, load_predictions, load_split


def args() -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--config",type=Path,required=True); p.add_argument("--artifact-root",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); add_wandb_arguments(p); return p.parse_args()


def interval(values: np.ndarray, level: float=.95) -> dict[str,float]:
    lo,hi=percentile_interval(values,level); return {"mean":float(values.mean()),"ci_low":lo,"ci_high":hi}


def write_csv(path: Path, rows: list[dict[str,Any]]) -> None:
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main() -> None:
    a=args(); cfg=load_json(a.config)
    if a.wandb_mode != "online": raise RuntimeError("Phase 16C.1 requires online W&B")
    integrity=verify_inputs(a.config,a.artifact_root)
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    tracker=ExperimentTracker.start(replace(wandb_config_from_args(a),run_name="phase16c1_paired_statistics",group="phase16c1_statistical_validation",phase="phase16c1",tags=("phase16c1","bootstrap","froc","saved-predictions")),config={"phase":"16C.1","bootstrap":cfg["bootstrap"],"froc":cfg["froc"],"input_hashes":{"manifest":cfg["manifest_sha256"],**{k:v["prediction_sha256"] for k,v in cfg["models"].items()}}},job_type="analysis")
    started=time.perf_counter()
    try:
        manifest_path=resolve_artifact_path(cfg["manifest"],a.artifact_root)
        image_ids,gt_by_image,samples,manifest=load_split(a.artifact_root/"data",manifest_path)
        all_gt=flatten(gt_by_image,image_ids); folders=sorted({str(r["folder"]) for r in manifest["images"]}); fi={f:i for i,f in enumerate(folders)}; folder_of={int(r["image_id"]):fi[str(r["folder"])] for r in manifest["images"]}
        images_by=np.zeros(len(folders),int); gt_by=np.zeros(len(folders),int); vis_by={v:np.zeros(len(folders),int) for v in (20,40,70,100)}
        for iid in image_ids:
            f=folder_of[iid]; images_by[f]+=1
            for g in gt_by_image[iid]: gt_by[f]+=1; vis_by[int(g.visibility_level)][f]+=1
        samples_matrix=paired_folder_samples(len(folders),cfg["bootstrap"]["resamples"],cfg["bootstrap"]["seed"])
        results={}; boot={}; froc_rows=[]; folder_rows=[]
        for model,spec in cfg["models"].items():
            pred=load_predictions(resolve_artifact_path(spec["predictions"],a.artifact_root),image_ids); flat=flatten(pred,image_ids)
            coco=evaluate_coco_style(all_gt,flat,image_ids); op=evaluate_custom_metrics(gt_by_image,pred,image_ids,float(spec["locked_threshold"]),.5)
            point={"AP":coco["AP"],"AP50":coco["AP50"],"AP75":coco["AP75"],"AR100":coco["AR_by_max_dets"]["100"],"recall":op["overall"]["recall"],"FP_per_image":op["false_positives_per_image"],**{f"R{v}":op["by_visibility"][str(v)]["recall"] for v in (20,40,70,100)}}
            for key,val in spec["historical"].items():
                observed=point[key]; assert abs(observed-float(val))<1e-10,(model,key,observed,val)
            iou_thresholds=tuple(round(float(value),2) for value in np.arange(.5,.951,.05))
            outcomes={iou:match_ranked_outcomes(gt_by_image,pred,image_ids,folder_of,iou) for iou in iou_thresholds}
            arr={k:np.empty(len(samples_matrix)) for k in ("AP","AP50","AP75","AR100")}
            for j,count in enumerate(samples_matrix):
                vals=[weighted_ap(outcomes[iou],count,gt_by) for iou in outcomes]
                arr["AP"][j]=np.mean([x[0] for x in vals]); arr["AP50"][j]=vals[0][0]; arr["AP75"][j]=vals[5][0]; arr["AR100"][j]=np.mean([x[1] for x in vals])
            boot[model]={k:interval(v) for k,v in arr.items()}; boot[model]["_samples"]=arr
            results[model]={"point":point,"bootstrap":{k:v for k,v in boot[model].items() if k!="_samples"}}
            ones=np.ones(len(folders),int)
            for iou in (.5,.75):
                outs=outcomes[iou]
                for budget in cfg["froc"]["fp_budgets"]:
                    p=froc_operating_point(outs,ones,images_by,gt_by,vis_by,budget)
                    threshold=p["threshold"]
                    selected=[x for x in outs if x.score>=threshold]
                    tp=np.zeros(len(folders)); fp=np.zeros(len(folders)); vt={v:np.zeros(len(folders)) for v in vis_by}
                    for x in selected:
                        if x.true_positive: tp[x.folder_index]+=1; vt[int(x.visibility)][x.folder_index]+=1
                        else: fp[x.folder_index]+=1
                    recall=(samples_matrix@tp)/(samples_matrix@gt_by); fpi=(samples_matrix@fp)/(samples_matrix@images_by)
                    row={"model":model,"iou":iou,"budget":budget,"threshold":threshold,"recall":p["recall"],"fp_per_image":p["fp_per_image"],**{f"recall_ci_{k}":v for k,v in zip(("low","high"),percentile_interval(recall))},**{f"R{v}":p["visibility_recall"][str(v)] for v in vis_by}}
                    froc_rows.append(row)
            for folder in folders:
                ids=[iid for iid in image_ids if folder_of[iid]==fi[folder]]; m=evaluate_custom_metrics(gt_by_image,pred,ids,float(spec["locked_threshold"]),.5)
                folder_rows.append({"model":model,"folder":folder,"images":len(ids),"ground_truth":m["overall"]["ground_truth"],"recall":m["overall"]["recall"],"FP_per_image":m["false_positives_per_image"]})
        pairs=[("yolo11s","frozen_mvr"),("yolo11s","lora_mvr"),("lora_mvr","frozen_mvr")]; pair_rows=[]
        for first,second in pairs:
            for metric in ("AP","AP50","AP75","AR100"):
                d=boot[first]["_samples"][metric]-boot[second]["_samples"][metric]; lo,hi=percentile_interval(d,.95); clo,chi=percentile_interval(d,1-0.05/3)
                pair_rows.append({"first":first,"second":second,"metric":metric,"point_difference":results[first]["point"][metric]-results[second]["point"][metric],"ci95_low":lo,"ci95_high":hi,"simultaneous_ci_low":clo,"simultaneous_ci_high":chi})
        summary={"integrity":integrity,"population":{"images":len(image_ids),"ground_truth":len(all_gt),"folders":len(folders)},"results":results,"pairwise":pair_rows,"froc":froc_rows,"runtime_seconds":time.perf_counter()-started,"limitations":cfg["limitations"],"wandb":{"run_id":tracker.run_id,"url":tracker.run_url}}
        (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n"); write_csv(a.output_dir/"pairwise_confidence_intervals.csv",pair_rows); write_csv(a.output_dir/"froc_operating_points.csv",froc_rows); write_csv(a.output_dir/"folder_metrics.csv",folder_rows)
        table=tracker.log_table("primary_pairwise_intervals",columns=list(pair_rows[0]),rows=[[r[k] for k in pair_rows[0]] for r in pair_rows]); tracker.log_native_bar("ap75_differences",table,label="first",value="point_difference",title="Paired metric differences")
        tracker.log_table("froc_operating_points",columns=list(froc_rows[0]),rows=[[r[k] for k in froc_rows[0]] for r in froc_rows]); tracker.update_summary({f"{m}/{k}":v for m,r in results.items() for k,v in r["point"].items()}); tracker.update_summary({"runtime_seconds":summary["runtime_seconds"],"folders":len(folders),"bootstrap_resamples":len(samples_matrix)})
    finally: tracker.finish()


if __name__=="__main__": main()
