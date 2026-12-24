#!/usr/bin/env python3
"""Stage 11.12A: DINOvTree-Assisted RGB-Thermal Geometric Multi-View Fusion.

Isolated publication research extension evaluating whether forest-fine-tuned
``DINOvTree-B Quebec Trees + DinoUNetInspired`` serves as a complementary RGB
detector and false-positive reduction module alongside the frozen thermal winner
``DINOv3 ViT-S/16 Web + DinoUNetInspired (Phase 16C.7, min_area=64)``.

Strictly enforces:
  - Zero protected TEST access (token-boundary guard).
  - Zero retraining & zero large dataset downloads (reuses fixed verified ckpts).
  - Zero automatic promotion (``frozen_winner_changed = False``).
  - Byte-identical preservation of all 10 prior workbooks & 225/237 bibliographies.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import resource
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr07_multimodal_fusion import (
    calibrate_predictions_map,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
    match_cross_modal_detections,
)
from forestpersons.mr27a_aos_dataset_audit import (
    aos_rectified_pinhole_intrinsics,
    warp_rgb_to_thermal_frame,
)
from forestpersons.mr28_multiview_multimodal_fusion import (
    fuse_mv_thermal_with_rgb_branch,
    render_matched_rgb_integral_frame,
    run_canonical_mr25_exact,
    run_pipeline3_joint_mv_mm,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.stage11_12a_dinovtree_fusion import (
    EMPTY_SCENES,
    POS_SCENES,
    assert_stage11_12a_split_allowed,
    compute_stage11_12a_holm_contrasts,
    evaluate_40vp_dual_loso,
    fuse_confidence_refinement_frame,
    infer_rgb_prob_maps_fp32,
    load_stage11_4_rgb_dino_unet,
    prob_maps_to_detections,
    select_dev_fold_fusion_params,
    sha256_file,
)


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                cols.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _preds_to_dicts(preds: Sequence[EvaluationPrediction]) -> list[dict[str, Any]]:
    return [{"box": [float(v) for v in p.box], "confidence": float(p.confidence)} for p in preds]


def _dicts_to_preds(img_id: str, dets: Sequence[Mapping[str, Any]]) -> list[EvaluationPrediction]:
    return [EvaluationPrediction(img_id, [float(v) for v in d["box"]], float(d["confidence"])) for d in dets]


def _count_bib_entries(path: Path) -> int:
    import re
    return len(re.findall(r"^@\w+\{[^,\s]+,", path.read_text(encoding="utf-8"), re.M))


def _verify_preserved_workbooks(art_root: Path, expected_map: Mapping[str, str]) -> dict[str, str]:
    rel_map = {
        "116-sheet": "outputs/final_selection/LogXY_Benchmark_20261213_selection.xlsx",
        "Stage 11.2": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx",
        "Stage 11.3": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx",
        "Stage 11.4": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx",
        "Stage 11.5": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_5.xlsx",
        "Stage 11.6": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_6.xlsx",
        "Stage 11.7": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_7.xlsx",
        "Stage 11.8": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_8.xlsx",
        "Stage 11.9": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_9.xlsx",
        "Stage 11.10": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_10.xlsx",
    }
    fallback_116 = art_root / "outputs/phase16b_selection/LogXY_Benchmark_20261213_selection.xlsx"
    verified: dict[str, str] = {}
    for label, exp in expected_map.items():
        p = art_root / rel_map[label]
        if not p.is_file() and label == "116-sheet":
            # Locate the preserved 116-sheet workbook without hardcoding unexpected paths
            hits = list((art_root / "outputs").rglob("LogXY_Benchmark_20261213_selection.xlsx"))
            if hits:
                p = hits[0]
            elif fallback_116.is_file():
                p = fallback_116
        if not p.is_file():
            raise FileNotFoundError(f"Preserved workbook missing: {label} ({p})")
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"Preserved workbook SHA-256 mismatch for {label}: {got} != {exp}")
        verified[label] = got
    return verified


def _build_mv_preds(
    vp_list: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    src_preds_by_fk: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    conf_floor: float,
    rescue_thr: float | None,
    min_distinct_views: int = 2,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, list[Any]]]:
    out_p: dict[str, list[EvaluationPrediction]] = {}
    out_proj: dict[str, list[Any]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        vids = [int(x) for x in v["view_indices"]]
        per_view = {fi: _dicts_to_preds(f"{sc}:{fi:04d}", src_preds_by_fk.get(f"{sc}:{fi:04d}", [])) for fi in vids}
        fused, proj, _ = run_canonical_mr25_exact(
            per_view,
            view_indices=vids,
            extrinsics_m3x4=v["orig_Ms"],
            ref_index=int(v["ref_idx"]),
            K=K,
            distance_d=float(v["d_opt"]),
            tilt_x_deg=float(v["tx_opt"]),
            tilt_y_deg=float(v["ty_opt"]),
            image_id=str(v["vp_id"]),
            source_conf_floor=conf_floor,
            single_view_rescue_conf=rescue_thr,
            min_distinct_views=min_distinct_views,
        )
        out_p[str(v["vp_id"])] = fused
        out_proj[str(v["vp_id"])] = proj
    return out_p, out_proj


def _build_single_ref_preds(
    vp_list: Sequence[Mapping[str, Any]],
    src_preds_by_fk: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[EvaluationPrediction]]:
    return {
        str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), src_preds_by_fk.get(str(v["ref_fkey"]), []))
        for v in vp_list
    }


def _build_pipeline1_mm_then_mv(
    vp_list: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    th_src: Mapping[str, Sequence[Mapping[str, Any]]],
    rgb_src: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    variant: str,
    th_conf_floor: float = 0.50,
    th_rescue_thr: float = 0.995,
    loc_w_th: float = 0.60,
    rgb_min_conf: float = 0.15,
    rgb_rescue_floor: float = 0.55,
    rgb_rescue_scale: float = 0.70,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
) -> dict[str, list[EvaluationPrediction]]:
    out_preds: dict[str, list[EvaluationPrediction]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        vids = [int(x) for x in v["view_indices"]]
        per_view: dict[int, list[EvaluationPrediction]] = {}
        for fi in vids:
            fk = f"{sc}:{fi:04d}"
            t_d = [dict(d) for d in th_src.get(fk, []) if float(d["confidence"]) >= th_conf_floor]
            r_d = [dict(d) for d in rgb_src.get(fk, []) if float(d["confidence"]) >= rgb_min_conf]
            if variant == "th_conf_unchanged_rgb_loc_refine":
                fused_src = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, "th_conf_unchanged_rgb_loc_refine",
                    loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px,
                )
            elif variant == "F_th_primary_rgb_rescue":
                fused_src = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, "F_th_primary_rgb_rescue",
                    w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px,
                    rgb_rescue_floor=rgb_rescue_floor, rgb_rescue_scale=rgb_rescue_scale,
                )
            elif variant == "E_wbf_align_tol":
                fused_src = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, "E_wbf_align_tol",
                    w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px,
                )
            else:
                raise ValueError(f"Unknown P1 variant: {variant}")
            per_view[fi] = _dicts_to_preds(fk, fused_src)
        fused_mv, _, _ = run_canonical_mr25_exact(
            per_view,
            view_indices=vids,
            extrinsics_m3x4=v["orig_Ms"],
            ref_index=int(v["ref_idx"]),
            K=K,
            distance_d=float(v["d_opt"]),
            tilt_x_deg=float(v["tx_opt"]),
            tilt_y_deg=float(v["ty_opt"]),
            image_id=str(v["vp_id"]),
            source_conf_floor=(th_conf_floor if variant == "th_conf_unchanged_rgb_loc_refine" else 0.05),
            single_view_rescue_conf=th_rescue_thr,
        )
        out_preds[str(v["vp_id"])] = fused_mv
    return out_preds


def _build_pipeline2_mv_then_mm(
    vp_list: Sequence[Mapping[str, Any]],
    th_mv_preds: Mapping[str, Sequence[EvaluationPrediction]],
    rgb_branch_dicts: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    variant: str,
    loc_w_th: float = 0.55,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
    rgb_min_conf: float = 0.25,
    rgb_rescue_floor: float = 0.55,
    use_fold_platt: bool = True,
) -> dict[str, list[EvaluationPrediction]]:
    gt_by_vp = {str(v["vp_id"]): list(v["gts"]) for v in vp_list}
    th_dicts = {str(v["vp_id"]): _preds_to_dicts(th_mv_preds.get(str(v["vp_id"]), [])) for v in vp_list}

    if variant == "th_conf_unchanged_rgb_loc_refine":
        out: dict[str, list[EvaluationPrediction]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            r_clean = [dict(d) for d in rgb_branch_dicts.get(vid, []) if float(d["confidence"]) >= rgb_min_conf]
            fused = fuse_mv_thermal_with_rgb_branch(
                th_dicts[vid], r_clean, variant,
                loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px,
            )
            out[vid] = _dicts_to_preds(vid, fused)
        return out

    if variant == "strict_and_agree":
        out_c: dict[str, list[EvaluationPrediction]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            fused = fuse_mv_thermal_with_rgb_branch(
                th_dicts[vid], [dict(d) for d in rgb_branch_dicts.get(vid, [])],
                "strict_and_agree", iou_match=0.25,
            )
            out_c[vid] = _dicts_to_preds(vid, fused)
        return out_c

    out_preds: dict[str, list[EvaluationPrediction]] = {}
    for held in POS_SCENES:
        cal_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] != held]
        ev_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] == held]
        if use_fold_platt:
            cal_t = fit_modality_score_calibrator(th_dicts, gt_by_vp, cal_ids)
            cal_r = fit_modality_score_calibrator(
                {k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in th_dicts}, gt_by_vp, cal_ids
            )
            t_ev = calibrate_predictions_map({k: th_dicts[k] for k in ev_ids}, cal_t)
            r_ev = calibrate_predictions_map({k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in ev_ids}, cal_r)
        else:
            t_ev = {k: th_dicts[k] for k in ev_ids}
            r_ev = {k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in ev_ids}
        for vid in ev_ids:
            fused = fuse_mv_thermal_with_rgb_branch(
                t_ev[vid], r_ev[vid], variant,
                w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match,
                center_tol_px=center_tol_px, rgb_rescue_floor=rgb_rescue_floor,
            )
            out_preds[vid] = _dicts_to_preds(vid, fused)

    tr_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] != "O6"]
    emp_ids = [str(v["vp_id"]) for v in vp_list if v["is_empty"]]
    if use_fold_platt:
        cal_t = fit_modality_score_calibrator(th_dicts, gt_by_vp, tr_ids)
        cal_r = fit_modality_score_calibrator(
            {k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in th_dicts}, gt_by_vp, tr_ids
        )
        t_em = calibrate_predictions_map({k: th_dicts[k] for k in emp_ids}, cal_t)
        r_em = calibrate_predictions_map({k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in emp_ids}, cal_r)
    else:
        t_em = {k: th_dicts[k] for k in emp_ids}
        r_em = {k: [dict(x) for x in rgb_branch_dicts.get(k, [])] for k in emp_ids}
    for eid in emp_ids:
        fused = fuse_mv_thermal_with_rgb_branch(
            t_em[eid], r_em[eid], variant,
            w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match,
            center_tol_px=center_tol_px, rgb_rescue_floor=rgb_rescue_floor,
        )
        out_preds[eid] = _dicts_to_preds(eid, fused)
    return out_preds


def _build_dev_tuned_conf_refine_loso(
    vp_list: Sequence[Mapping[str, Any]],
    th_mv_preds: Mapping[str, Sequence[EvaluationPrediction]],
    rgb_branch_dicts: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    mode: str,
    param_grid: Sequence[dict[str, Any]],
    fp_budget: float = 0.425,
    rgb_prob_maps: Mapping[str, np.ndarray] | None = None,
    use_rescue: bool = False,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, float], dict[str, dict[str, Any]]]:
    """Run leak-free LOSO with dev-fold-only parameter selection for systems F / I1 / I2 / I3."""

    gt_by_vp = {str(v["vp_id"]): list(v["gts"]) for v in vp_list}
    th_dicts = {str(v["vp_id"]): _preds_to_dicts(th_mv_preds.get(str(v["vp_id"]), [])) for v in vp_list}
    rgb_dicts = {str(v["vp_id"]): [dict(d) for d in rgb_branch_dicts.get(str(v["vp_id"]), [])] for v in vp_list}

    out_preds: dict[str, list[EvaluationPrediction]] = {}
    fold_thrs: dict[str, float] = {}
    fold_params: dict[str, dict[str, Any]] = {}

    for held in POS_SCENES:
        cal_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] != held]
        ev_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] == held]
        bp, bt = select_dev_fold_fusion_params(
            cal_ids, gt_by_vp, th_dicts, rgb_dicts,
            mode=mode, param_grid=param_grid, fp_budget=fp_budget,
            rgb_prob_maps=rgb_prob_maps, source_size=(512, 512),
        )
        fold_params[held] = bp
        fold_thrs[held] = bt
        for vid in ev_ids:
            fused = fuse_confidence_refinement_frame(
                th_dicts[vid], rgb_dicts[vid],
                mode=mode,
                alpha=float(bp.get("alpha", 0.20)),
                beta=float(bp.get("beta", 0.0)),
                protect_thr=float(bp.get("protect_thr", 1.01)),
                loc_w_th=float(bp.get("loc_w_th", 1.0)),
                rgb_rescue_floor=(bp.get("rgb_rescue_floor") if use_rescue else None),
                rgb_rescue_scale=float(bp.get("rgb_rescue_scale", 0.70)),
                rgb_prob_map=(rgb_prob_maps.get(vid) if rgb_prob_maps is not None else None),
                source_size=(512, 512),
                prob_confirm_floor=float(bp.get("prob_confirm_floor", 0.15)),
            )
            out_preds[vid] = _dicts_to_preds(vid, fused)

    # Empty scenes F8/F10 using fold O6 dev parameters (never includes O6)
    bp_e = fold_params["O6"]
    for eid in [str(v["vp_id"]) for v in vp_list if v["is_empty"]]:
        fused = fuse_confidence_refinement_frame(
            th_dicts[eid], rgb_dicts[eid],
            mode=mode,
            alpha=float(bp_e.get("alpha", 0.20)),
            beta=float(bp_e.get("beta", 0.0)),
            protect_thr=float(bp_e.get("protect_thr", 1.01)),
            loc_w_th=float(bp_e.get("loc_w_th", 1.0)),
            rgb_rescue_floor=(bp_e.get("rgb_rescue_floor") if use_rescue else None),
            rgb_rescue_scale=float(bp_e.get("rgb_rescue_scale", 0.70)),
            rgb_prob_map=(rgb_prob_maps.get(eid) if rgb_prob_maps is not None else None),
            source_size=(512, 512),
            prob_confirm_floor=float(bp_e.get("prob_confirm_floor", 0.15)),
        )
        out_preds[eid] = _dicts_to_preds(eid, fused)
    return out_preds, fold_thrs, fold_params


def _eval_slice_a_6fold_loso(
    img_ids: Sequence[str],
    meta_by_id: Mapping[str, Mapping[str, Any]],
    gts_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    preds_by_id: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    """6-fold scene-disjoint LOSO on Zenodo 6382373 Slice A (432 paired integral images)."""

    gt_list = [g for iid in img_ids for g in gts_by_id[iid]]
    pred_lists = {iid: list(preds_by_id.get(iid, [])) for iid in img_ids}
    empty_ids = [iid for iid in img_ids if meta_by_id[iid]["is_empty"]]

    tot_tp25 = tot_fp25 = tot_gt = 0
    fold_r25, fold_fp25, fold_emp, thrs = [], [], [], []
    for held in POS_SCENES:
        cal_ids = [iid for iid in img_ids if meta_by_id[iid]["scene"] != held]
        ev_ids = [iid for iid in img_ids if meta_by_id[iid]["scene"] == held]
        if not ev_ids:
            continue
        # Simple atomic cal threshold
        scored = []
        c_gt = 0
        for iid in cal_ids:
            c_gt += len(gts_by_id[iid])
            for pr, mgt, _ in _match_predictions_at_iou(list(gts_by_id[iid]), pred_lists[iid], 0.25):
                scored.append((float(pr.confidence), 1 if mgt is not None else 0, 0 if mgt is not None else 1))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = (0.0, 0.0, 1.01)
        tp = fp = i = 0
        while i < len(scored):
            cs = scored[i][0]
            while i < len(scored) and scored[i][0] >= cs - 1e-12:
                tp += scored[i][1]
                fp += scored[i][2]
                i += 1
            fpi = fp / max(len(cal_ids), 1)
            if fpi <= fp_budget + 1e-12:
                cand = (tp / max(c_gt, 1), -fpi, cs)
                if cand > best:
                    best = cand
        thr = float(best[2])
        thrs.append(thr)
        ev_gt = [g for iid in ev_ids for g in gts_by_id[iid]]
        ev_pr = [p for iid in ev_ids for p in pred_lists[iid]]
        sar_ev = evaluate_sar_detection_suite(ev_gt, ev_pr, ev_ids, confidence_threshold=thr, fp_budgets=(0.425,))
        op = sar_ev["operating_by_iou"]["iou25"]
        tot_tp25 += int(op["tp"])
        tot_fp25 += int(op["fp"])
        tot_gt += len(ev_gt)
        fold_r25.append(float(op["recall"]))
        fold_fp25.append(float(op["fp_per_image"]))
        efp = sum(1 for eid in empty_ids for p in pred_lists[eid] if p.confidence >= thr) / max(len(empty_ids), 1)
        fold_emp.append(efp)

    med_thr = float(np.median(thrs)) if thrs else 1.01
    sar_pool = evaluate_sar_detection_suite(
        gt_list, [p for iid in img_ids for p in pred_lists[iid]], list(img_ids),
        confidence_threshold=med_thr, fp_budgets=(0.425,),
    )
    return {
        "n_images": len(img_ids),
        "LOSO_R25_micro": round(tot_tp25 / max(tot_gt, 1), 5),
        "LOSO_R25_macro": round(float(np.mean(fold_r25)) if fold_r25 else 0.0, 5),
        "LOSO_FP25": round(float(np.mean(fold_fp25)) if fold_fp25 else 0.0, 5),
        "empty_FP": round(float(np.mean(fold_emp)) if fold_emp else 0.0, 5),
        "AP": round(float(sar_pool["coco_standard"]["AP"]), 5),
        "AP25": round(float(sar_pool["ap_by_iou"]["AP25"]), 5),
        "AP50": round(float(sar_pool["ap_by_iou"]["AP50"]), 5),
        "AP75": round(float(sar_pool["ap_by_iou"]["AP75"]), 5),
        "FROC25_0425": round(float(sar_pool["froc_by_iou"]["iou25"]["recall_at_fp_budgets"].get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(sar_pool["froc_by_iou"]["iou50"]["recall_at_fp_budgets"].get("0.425", 0.0)), 5),
    }


def _compute_rgb_eval200_aux_breakdown(
    art_root: Path,
    cfg: Mapping[str, Any],
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Record Stage 11.4 verified RGB eval200 metrics + GT visibility/size annotation stats."""

    s114_rgb = _read_csv(repo_root / "docs/publication/stage_11_4/rgb_4arm_results.csv")
    manifest = json.loads((art_root / cfg["datasets"]["rgb_eval_manifest_rel"]).read_text(encoding="utf-8"))
    eval_ids = {int(r["image_id"]) for r in manifest["images"]}
    ann_raw = json.loads((art_root / cfg["datasets"]["rgb_annotations_rel"]).read_text(encoding="utf-8"))
    vis_counts: dict[str, int] = defaultdict(int)
    areas: list[float] = []
    for a in ann_raw["annotations"]:
        if int(a["image_id"]) not in eval_ids:
            continue
        vis = a.get("attributes", {}).get("visibility_level")
        vis_counts[f"vis_{vis}" if vis is not None else "vis_unknown"] += 1
        bx, by, bw, bh = [float(v) for v in a["bbox"]]
        areas.append(bw * bh)
    vis_str = ";".join(f"{k}={v}" for k, v in sorted(vis_counts.items()))
    med_area = round(float(np.median(areas)), 1) if areas else 0.0
    out: list[dict[str, Any]] = []
    for r in s114_rgb:
        sel_rule = f"m={r['mask_thr']},a={r['min_area']},{r['score_agg']},t={r['score_thr']}"
        out.append({
            "dataset": "ForestPersons_RGB_eval200_unpaired",
            "arm_id": r["arm_id"],
            "display": r["display"],
            "selected_rule": sel_rule,
            "AP": r.get("AP", ""),
            "AP25": r.get("AP25", ""),
            "AP50": r.get("AP50", ""),
            "AP75": r.get("AP75", ""),
            "R25": r.get("R25", ""),
            "R50": r.get("R50", ""),
            "P50": r.get("P50", ""),
            "F1_50": r.get("F1_50", ""),
            "FP50_img": r.get("FP50_img", ""),
            "FROC25_0425": r.get("FROC25_0425", ""),
            "R20_vis": r.get("R20", ""),
            "R40_vis": r.get("R40", ""),
            "R70_vis": r.get("R70", ""),
            "R100_vis": r.get("R100", ""),
            "n_gt_eval200": len(areas),
            "median_gt_area_px2": med_area,
            "gt_visibility_counts": vis_str,
            "multimodal_pairing": "UNPAIRED_AUXILIARY_ONLY",
        })
    return out


# ---------------------------------------------------------------------------
# Visualization Suite (8 Publication-Quality Local PNGs)
# ---------------------------------------------------------------------------


def _draw_boxes(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.6, ls: str = "-") -> None:
    import matplotlib.patches as patches
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))


def _generate_8_figures(
    fig_dir: Path,
    *,
    main_rows: list[dict[str, Any]],
    unimodal_rows: list[dict[str, Any]],
    slice_a_rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    fp_supp_rows: list[dict[str, Any]],
    vp_list: list[Mapping[str, Any]],
    th_frame_u8: Mapping[str, np.ndarray],
    rgb_int_u8: Mapping[str, np.ndarray],
    rgb_warped_map: Mapping[str, np.ndarray],
    op_A: Mapping[str, Sequence[dict[str, Any]]],
    op_dt_rgb: Mapping[str, Sequence[dict[str, Any]]],
    op_E_rescue: Mapping[str, Sequence[dict[str, Any]]],
    op_I2: Mapping[str, Sequence[dict[str, Any]]],
    dt_int_probs: Mapping[str, np.ndarray],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: Architecture Diagram (Both Fusion Orders + Thermal Protection)
    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=160)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.8, color="#334155")

    def _arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color=color))

    ax.text(7.0, 5.62, "Stage 11.12A — DINOvTree-Assisted RGB–Thermal Geometric Multi-View Fusion", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(7.0, 5.28, "Order 2 (MV→MM, Primary Candidate) vs Order 1 (MM→MV, Pre-Consensus) · Unmatched Thermal Detections Always Protected", ha="center", va="center", fontsize=8.2, color="#475569")

    # Thermal branch (top)
    _box(0.3, 3.6, 2.3, 1.0, "Thermal Input (N=16)", "512×512 rectified LWIR\nZenodo 4024677", "#FEF3C7", "#D97706")
    _box(3.1, 3.6, 2.6, 1.0, "ViT-S/16 Web + Dino U-Net", "FROZEN Winner (16C.7, a64)\nckpt 2fede9b9... · FP32", "#FEE2E2", "#DC2626")
    _box(6.2, 3.6, 2.5, 1.0, "Canonical MR-25", "Center-scale SFP + Rescue\nFROC25=0.9948 · 0 Empty FP", "#FECACA", "#B91C1C")
    _arrow(2.68, 4.1, 3.02, 4.1, "#B45309")
    _arrow(5.78, 4.1, 6.12, 4.1, "#DC2626")

    # RGB branch (middle)
    _box(0.3, 1.85, 2.3, 1.0, "Calibrated RGB (H-Warp)", "H = K·R_rgb·R_thᵀ·K⁻¹\n564 views + 40 integrals", "#DBEAFE", "#2563EB")
    _box(3.1, 1.85, 2.6, 1.0, "DINOvTree-B QT + U-Net", "Quebec Trees ViT-B (211/211)\n3ca1cae2... · Dec c06871c7...", "#E0E7FF", "#4F46E5")
    _box(6.2, 1.85, 2.5, 1.0, "RGB Branch (P2b / P2a)", "Matched Integral (N=16) or\nMV Geom RGB (matched rule)", "#C7D2FE", "#4338CA")
    _arrow(2.68, 2.35, 3.02, 2.35, "#2563EB")
    _arrow(5.78, 2.35, 6.12, 2.35, "#4F46E5")

    # Fusion module (right)
    _box(9.25, 2.35, 2.3, 1.75, "Cross-Modal Fusion\n(Systems E–I)", "F: Th-Primary Rescue\nG: Align-Tol WBF\nH: Loc Refine (pre/post)\nI1–I3: Conf / ProbMap", "#DCFCE7", "#16A34A")
    _box(12.0, 2.55, 1.75, 1.35, "6-Fold LOSO\nEvaluation", "Micro a64 & Macro ref\nFP ≤ 0.425 budget\nHolm–Bonferroni", "#F1F5F9", "#334155")
    _arrow(8.78, 4.05, 9.18, 3.55, "#B91C1C")
    _arrow(8.78, 2.38, 9.18, 2.95, "#4338CA")
    _arrow(11.63, 3.22, 11.92, 3.22, "#15803D")

    # Order 1 note bar (bottom)
    _box(0.3, 0.4, 8.4, 0.95, "Order 1 (MM → MV, Pre-Consensus Control): Systems H_pre_mv, F_pre_mv, G_pre_mv", "Per-view H-warped RGB–Thermal fusion (loc_w_th=0.60, thermal conf unchanged for H) → Canonical MR-25 geometric consensus", "#F8FAFC", "#64748B")
    _box(9.25, 0.4, 4.5, 0.95, "Separate Diagnostic Control", "CTRL_strict_and_agree (IoU≥0.25)\nExposes occluded-target loss (NOT primary)", "#FEF2F2", "#EF4444")
    # Route Order-1 connector cleanly above the Diagnostic Control box (no box crossing)
    ax.plot([8.78, 8.98, 8.98, 12.88, 12.88], [0.88, 0.88, 1.56, 1.56, 2.40], lw=1.6, color="#64748B")
    ax.annotate("", xy=(12.88, 2.48), xytext=(12.88, 2.30), arrowprops=dict(arrowstyle="->", lw=1.6, color="#64748B"))

    fig.tight_layout()
    fn = "01_architecture_diagram_stage11_12a.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(fn)

    # Fig 02: Core System Comparison (A–I + Control) — R25_micro, R25_macro, AP50, FP25
    core_ids = [
        "A_thermal_only_mr25",
        "B_lora_fcos_p2b_rescue",
        "C_frozen_fcos_p2b_rescue",
        "D_vitb_web_p2b_rescue_matched",
        "E_dinovtree_p2b_rescue_matched",
        "F_dinovtree_p2b_rescue_devtuned",
        "G_dinovtree_p2b_wbf_matched",
        "H_dinovtree_pre_mv_loc_refine",
        "H_rev_dinovtree_p2b_loc_refine",
        "I1_dinovtree_pos_confirm_p2b",
        "I2_dinovtree_cond_suppress_p2b",
        "I3_dinovtree_probmap_p2b",
        "CTRL_strict_and_agree_dinovtree",
    ]
    by_id = {r["system_id"]: r for r in main_rows}
    sel = [by_id[k] for k in core_ids if k in by_id]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=150, sharey=True)
    y = np.arange(len(sel))
    axes[0].barh(y - 0.26, [r["LOSO_R25_micro"] for r in sel], height=0.25, color="#1D4ED8", label="LOSO R25 micro (a64=0.9844)")
    axes[0].barh(y, [r["LOSO_R25_macro"] for r in sel], height=0.25, color="#60A5FA", label="LOSO R25 macro (ref=0.9750)")
    axes[0].barh(y + 0.26, [r["AP50"] for r in sel], height=0.25, color="#16A34A", label="Strict AP50")
    axes[0].axvline(0.9844, color="#1E3A8A", ls="--", lw=1.0, alpha=0.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r["short_label"] for r in sel], fontsize=8.0)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.07)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Recall25 (Micro & Macro) and Strict AP50", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True)

    axes[1].barh(y - 0.17, [r["LOSO_FP25"] for r in sel], height=0.32, color="#EA580C", label="LOSO FP25/img (pos30)")
    axes[1].barh(y + 0.17, [r["empty_FP"] for r in sel], height=0.32, color="#DC2626", label="Empty-Forest FP/img (F8/F10)")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP/img budget")
    axes[1].set_xlabel("False Positives per Image")
    axes[1].set_title("Operating-Point FP/image vs 0.425 Budget", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True)
    fig.suptitle("Stage 11.12A — Systems A–I vs Frozen Thermal Winner (Zenodo 4024677, 6-Fold LOSO)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "02_systems_A_to_I_recall_ap50_and_fp.png"
    fig.savefig(fig_dir / fn, dpi=150)
    plt.close(fig)
    saved.append(fn)

    # Fig 03: D vs E Forest Pretraining Isolation & Fusion Order (Order 1 vs Order 2 vs P3)
    cmp_ids = [
        "A_thermal_only_mr25",
        "D_vitb_web_p2b_rescue_matched",
        "E_dinovtree_p2b_rescue_matched",
        "D_vitb_web_p2b_wbf_matched",
        "G_dinovtree_p2b_wbf_matched",
        "D_vitb_web_pre_mv_loc_refine",
        "H_dinovtree_pre_mv_loc_refine",
        "D_vitb_web_p2a_rescue_matched",
        "F_dinovtree_p2a_rescue_matched",
        "D_vitb_web_p3_joint",
        "E_dinovtree_p3_joint",
    ]
    csel = [by_id[k] for k in cmp_ids if k in by_id]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=150, sharey=True)
    yc = np.arange(len(csel))
    axes[0].barh(yc - 0.18, [r["FROC25_0425"] for r in csel], height=0.34, color="#2563EB", label="FROC25@0.425")
    axes[0].barh(yc + 0.18, [r["LOSO_R25_micro"] for r in csel], height=0.34, color="#0284C7", label="LOSO R25 micro")
    axes[0].set_yticks(yc)
    axes[0].set_yticklabels([r["short_label"] for r in csel], fontsize=8.0)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.07)
    axes[0].set_title("Detection Recall Across Orders (P2b / P2a / P1 / P3)", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)

    axes[1].barh(yc - 0.18, [r["AP50"] for r in csel], height=0.34, color="#16A34A", label="Strict AP50")
    axes[1].barh(yc + 0.18, [r["LOSO_FP25"] for r in csel], height=0.34, color="#EA580C", label="LOSO FP25/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.1, label="0.425 FP budget")
    axes[1].set_title("Strict AP50 vs FP25 (Matched RGB 0.60/64/mean)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)
    fig.suptitle("Stage 11.12A — ViT-B Web (D) vs DINOvTree-B QT (E) & Fusion Order Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "03_dinovtree_vs_vitb_and_fusion_orders.png"
    fig.savefig(fig_dir / fn, dpi=150)
    plt.close(fig)
    saved.append(fn)

    # Fig 04: False-Positive Suppression, TP Rescue & Thermal Preservation Trade-Off
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=150)
    fp_sel = [r for r in fp_supp_rows if r["system_id"] in core_ids and r["system_id"] != "A_thermal_only_mr25"]
    yf = np.arange(len(fp_sel))
    axes[0].barh(yf - 0.2, [r["fp_net_delta"] for r in fp_sel], height=0.36, color="#DC2626", alpha=0.85, label="Net FP Δ vs A (neg = fewer FPs)")
    axes[0].barh(yf + 0.2, [r["tp_rescued_vs_A"] - r["th_lost_vs_A"] for r in fp_sel], height=0.36, color="#16A34A", alpha=0.85, label="Net TP Δ vs A (pos = more TPs)")
    axes[0].axvline(0, color="#0F172A", lw=1.0)
    axes[0].set_yticks(yf)
    axes[0].set_yticklabels([r["short_label"] for r in fp_sel], fontsize=7.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Count Delta (over 30 positive viewpoints, 192 GT)")
    axes[0].set_title("Net FP Suppression vs Net TP Change vs Baseline A", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=7.3)

    axes[1].barh(yf - 0.2, [r["loc_improved_gt_0p02"] for r in fp_sel], height=0.36, color="#2563EB", label="Boxes IoU improved > +0.02")
    axes[1].barh(yf + 0.2, [-r["loc_degraded_gt_0p02"] for r in fp_sel], height=0.36, color="#F97316", label="Boxes IoU degraded < −0.02 (neg)")
    axes[1].axvline(0, color="#0F172A", lw=1.0)
    axes[1].set_yticks(yf)
    axes[1].set_yticklabels([r["short_label"] for r in fp_sel], fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Matched GT Count")
    axes[1].set_title("Localization Changes on Preserved Thermal TPs", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.3)
    fig.suptitle("Stage 11.12A — False-Positive Suppression, TP Rescue & Localization Decomposition", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fn = "04_fp_suppression_tp_rescue_and_loc_deltas.png"
    fig.savefig(fig_dir / fn, dpi=150)
    plt.close(fig)
    saved.append(fn)

    # Fig 05: Per-Scene LOSO R25 Heatmap (O1..O6) & Dataset A (Zenodo 6382373 Slice A)
    hm_ids = [
        "A_thermal_only_mr25",
        "B_lora_fcos_p2b_rescue",
        "D_vitb_web_p2b_rescue_matched",
        "E_dinovtree_p2b_rescue_matched",
        "G_dinovtree_p2b_wbf_matched",
        "H_dinovtree_pre_mv_loc_refine",
        "I2_dinovtree_cond_suppress_p2b",
        "I3_dinovtree_probmap_p2b",
        "CTRL_strict_and_agree_dinovtree",
    ]
    mat = np.zeros((len(hm_ids), len(POS_SCENES)), dtype=np.float64)
    for ri, sid in enumerate(hm_ids):
        for ci, sc in enumerate(POS_SCENES):
            m_row = next((r for r in scene_rows if r["system_id"] == sid and r["scene"] == sc), None)
            mat[ri, ci] = float(m_row["R25"]) if m_row else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=150, gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(np.arange(len(POS_SCENES)))
    axes[0].set_xticklabels(POS_SCENES, fontsize=9)
    axes[0].set_yticks(np.arange(len(hm_ids)))
    axes[0].set_yticklabels([by_id[k]["short_label"] for k in hm_ids], fontsize=7.8)
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = mat[ri, ci]
            axes[0].text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color="white" if v > 0.68 else "#0F172A")
    axes[0].set_title("AOS Raw 40-vp LOSO R25 by Scene (O1–O6)", fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.02)

    ya = np.arange(len(slice_a_rows))
    axes[1].barh(ya - 0.18, [r["FROC25_0425"] for r in slice_a_rows], height=0.34, color="#1D4ED8", label="FROC25@0.425")
    axes[1].barh(ya + 0.18, [r["AP50"] for r in slice_a_rows], height=0.34, color="#16A34A", label="AP50")
    axes[1].set_yticks(ya)
    axes[1].set_yticklabels([r["short_label"] for r in slice_a_rows], fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.06)
    axes[1].set_title("Dataset A: Zenodo 6382373 Slice A (432 Pairs)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Stage 11.12A — Per-Scene Raw AOS Transfer & Separate Integral-Image Benchmark", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fn = "05_per_scene_heatmap_and_dataset_a_integrals.png"
    fig.savefig(fig_dir / fn, dpi=150)
    plt.close(fig)
    saved.append(fn)

    # Fig 06: Unimodal Baselines (Thermal vs 4 RGB Detectors Across Single / MV-Geom / Integral)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=150, sharey=True)
    yu = np.arange(len(unimodal_rows))
    axes[0].barh(yu - 0.18, [r["FROC25_0425"] for r in unimodal_rows], height=0.34, color="#0EA5E9", label="FROC25@0.425")
    axes[0].barh(yu + 0.18, [r["AP50"] for r in unimodal_rows], height=0.34, color="#10B981", label="AP50")
    axes[0].set_yticks(yu)
    axes[0].set_yticklabels([r["short_label"] for r in unimodal_rows], fontsize=7.6)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.06)
    axes[0].set_title("Unimodal Recall (FROC25) & Strict AP50", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].barh(yu, [r["LOSO_FP25"] for r in unimodal_rows], height=0.52, color="#F59E0B", label="LOSO FP25/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.1, label="0.425 FP budget")
    axes[1].set_title("Unimodal LOSO FP25/image", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Stage 11.12A — Separate Unimodal Baselines (Thermal vs 4 RGB Branches)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fn = "06_unimodal_rgb_and_thermal_baselines.png"
    fig.savefig(fig_dir / fn, dpi=150)
    plt.close(fig)
    saved.append(fn)

    # Fig 07: RGB / Thermal / Fused Prediction Gallery (O1, O3, O6, F8)
    vp_pick = [next(v for v in vp_list if v["scene"] == sc) for sc in ("O1", "O3", "O6", "F8")]
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 15.2), dpi=130)
    for ri, v in enumerate(vp_pick):
        sc = str(v["scene"])
        vid = str(v["vp_id"])
        gt_b = [g.box for g in v["gts"]]
        dt_b = [d["box"] for d in op_dt_rgb.get(vid, [])]
        a_b = [d["box"] for d in op_A.get(vid, [])]
        e_b = [d["box"] for d in op_E_rescue.get(vid, [])]

        axes[ri, 0].imshow(rgb_int_u8[vid])
        _draw_boxes(axes[ri, 0], gt_b, "#22C55E", lw=1.5)
        _draw_boxes(axes[ri, 0], dt_b, "#38BDF8", lw=1.6)
        axes[ri, 0].set_title(f"{sc}: Matched RGB Int + DINOvTree ({len(dt_b)})", fontsize=8.5, fontweight="bold")

        axes[ri, 1].imshow(th_frame_u8[str(v["ref_fkey"])], cmap="gray")
        _draw_boxes(axes[ri, 1], gt_b, "#22C55E", lw=1.5)
        _draw_boxes(axes[ri, 1], a_b, "#EF4444", lw=1.6)
        axes[ri, 1].set_title(f"{sc}: Frozen Thermal MR-25 A ({len(a_b)})", fontsize=8.5, fontweight="bold")

        axes[ri, 2].imshow(th_frame_u8[str(v["ref_fkey"])], cmap="gray")
        _draw_boxes(axes[ri, 2], gt_b, "#22C55E", lw=1.5)
        _draw_boxes(axes[ri, 2], e_b, "#FACC15", lw=1.8)
        axes[ri, 2].set_title(f"{sc}: DINOvTree Fused E/Rescue ({len(e_b)})", fontsize=8.5, fontweight="bold")

        pm = dt_int_probs[vid]
        axes[ri, 3].imshow(pm, cmap="magma", vmin=0.0, vmax=1.0)
        axes[ri, 3].set_title(f"{sc}: DINOvTree RGB ProbMap (max={pm.max():.2f})", fontsize=8.5, fontweight="bold")
        for c in range(4):
            axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12A Gallery — Green=GT · Cyan=DINOvTree RGB · Red=Frozen MR-25 (A) · Gold=Fused (E)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "07_rgb_thermal_fused_prediction_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130)
    plt.close(fig)
    saved.append(fn)

    # Fig 08: False-Positive Suppression Visual Cases (I2 / A vs Ground Truth on F8, F10, and Positive Scene with A-FP)
    fp_vps = [v for v in vp_list if not v["is_empty"]]
    fp_vps_sorted = sorted(
        fp_vps,
        key=lambda v: len(op_A.get(str(v["vp_id"]), [])) - len(v["gts"]),
        reverse=True,
    )
    gal_fp = fp_vps_sorted[:2] + [next(v for v in vp_list if v["scene"] == "F8"), next(v for v in vp_list if v["scene"] == "F10")]
    fig, axes = plt.subplots(4, 3, figsize=(12.6, 15.0), dpi=130)
    for ri, v in enumerate(gal_fp):
        sc = str(v["scene"])
        vid = str(v["vp_id"])
        gt_b = [g.box for g in v["gts"]]
        a_b = [d["box"] for d in op_A.get(vid, [])]
        i2_b = [d["box"] for d in op_I2.get(vid, [])]
        axes[ri, 0].imshow(rgb_warped_map[str(v["ref_fkey"])])
        _draw_boxes(axes[ri, 0], gt_b, "#22C55E", lw=1.5)
        axes[ri, 0].set_title(f"{sc} ({vid[:12]}): H-Warped RGB + GT", fontsize=8.4, fontweight="bold")
        axes[ri, 1].imshow(th_frame_u8[str(v["ref_fkey"])], cmap="gray")
        _draw_boxes(axes[ri, 1], gt_b, "#22C55E", lw=1.5)
        _draw_boxes(axes[ri, 1], a_b, "#EF4444", lw=1.7)
        axes[ri, 1].set_title(f"{sc}: Baseline A (dets={len(a_b)}, GT={len(gt_b)})", fontsize=8.4, fontweight="bold")
        axes[ri, 2].imshow(th_frame_u8[str(v["ref_fkey"])], cmap="gray")
        _draw_boxes(axes[ri, 2], gt_b, "#22C55E", lw=1.5)
        _draw_boxes(axes[ri, 2], i2_b, "#A855F7", lw=1.8)
        axes[ri, 2].set_title(f"{sc}: System I2 Cond Suppress (dets={len(i2_b)})", fontsize=8.4, fontweight="bold")
        for c in range(3):
            axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12A — FP Suppression Case Inspection (Green=GT · Red=Baseline A · Purple=System I2)", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_fp_suppression_visual_cases.png"
    fig.savefig(fig_dir / fn, dpi=130)
    plt.close(fig)
    saved.append(fn)
    return saved


def _append_sheet(wb: Any, name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    from openpyxl.styles import Font, PatternFill
    safe = name[:31]
    ws = wb.create_sheet(title=safe)
    if not rows:
        ws.append(["(empty)"])
        return
    cols = list(rows[0].keys())
    ws.append(cols)
    hdr_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    for ci in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=ci)
        cell.fill = hdr_fill
        cell.font = hdr_font
    for r in rows:
        ws.append([r.get(c, "") for c in cols])


def _build_cumulative_workbook(
    wb_in: Path,
    wb_out: Path,
    sheets: list[tuple[str, Sequence[Mapping[str, Any]]]],
) -> tuple[int, str]:
    from openpyxl import load_workbook
    wb_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wb_in, wb_out)
    wb = load_workbook(wb_out)
    for sname, srows in sheets:
        _append_sheet(wb, sname, srows)
    wb.save(wb_out)
    n_sheets = len(wb.sheetnames)
    wb.close()
    return n_sheets, sha256_file(wb_out)


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12a_dinovtree_multiview_fusion.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-cached", action="store_true", default=True)
    p.add_argument("--local-files-only", action="store_true", default=True)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    art_root = Path(args.artifact_root)
    device = select_device(args.device)

    out_dir = art_root / "outputs/stage11_12a_dinovtree_multiview_fusion"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12a"
    for d in (out_dir, cache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 0. Guardrails: verify preserved workbooks & bibliography counts
    print("[0/9] Verifying preserved 10 workbooks, bibliographies, and checkpoint SHA-256s...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib count mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    th_win_ckpt = art_root / ck["thermal_winner_rel"]
    th_win_sha = sha256_file(th_win_ckpt)
    assert th_win_sha.startswith(ck["thermal_winner_sha256_prefix"]), th_win_sha
    dt_qt_ckpt = art_root / ck["dinovtree_qt_rel"]
    vitb_dec_ckpt = art_root / ck["rgb_vitb_web_decoder_rel"]
    dt_dec_ckpt = art_root / ck["rgb_dinovtree_qt_decoder_rel"]

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12a_dinovtree_multiview_fusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12a",
            tags=("publication", "stage-11-12a", "dinovtree", "rgb-thermal", "mr25", "fusion", "loso"),
        ),
        config={
            "stage": "11.12A",
            "device": str(device),
            "fp_budget": cfg["fusion_grids"]["fp_budget"],
            "bootstrap_resamples": cfg["statistics"]["bootstrap_resamples"],
            "seed": cfg["statistics"]["seed"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
        },
        job_type="eval_fusion",
    )

    try:
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
        # 1. Load 40-vp AOS raw context & verify exact canonical MR-25 thermal baseline
        print("[1/9] Loading AOS Zenodo 4024677 (40 non-TEST vps) & verifying exact MR-25 baseline...", flush=True)
        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12a_split_allowed(str(v["split"]), str(v["scene"]))
        raw_root = art_root / cfg["datasets"]["aos_raw_rel"]
        K_rect = aos_rectified_pinhole_intrinsics(512, 512, f_factor=0.95)

        poses_by_sc: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        unique_fkeys: list[tuple[str, int, str]] = []
        seen_fk: set[str] = set()
        for v in vp_list:
            sc = str(v["scene"])
            if sc not in poses_by_sc:
                sc_dir = raw_root / sc
                rp = json.loads((sc_dir / "poses/RGB_poses.json").read_text(encoding="utf-8"))["images"]
                tp = json.loads((sc_dir / "poses/thermal_poses.json").read_text(encoding="utf-8"))["images"]
                poses_by_sc[sc] = (rp, tp)
            for fi in v["view_indices"]:
                fk = f"{sc}:{int(fi):04d}"
                if fk not in seen_fk:
                    seen_fk.add(fk)
                    unique_fkeys.append((sc, int(fi), fk))

        mr25_dir = art_root / "outputs/mr25_geometric_multiview_detection/pred_cache"
        d25_th = json.loads((mr25_dir / "dino_unet_pseudo_16c7.json").read_text(encoding="utf-8"))
        th_src_preds: dict[str, list[dict[str, Any]]] = {
            fk: sorted(
                [{"box": [float(x[0]), float(x[1]), float(x[2]), float(x[3])], "confidence": float(x[4])}
                 for x in d25_th["src"].get(fk, [])],
                key=lambda d: d["confidence"], reverse=True,
            )
            for _, _, fk in unique_fkeys
        }
        th_ref_preds_map: dict[str, list[dict[str, Any]]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            ref_fk = str(v["ref_fkey"])
            th_ref_preds_map[vid] = th_src_preds.get(ref_fk, [])

        preds_A, proj_A = _build_mv_preds(vp_list, K, th_src_preds, conf_floor=0.50, rescue_thr=0.995)
        eval_A = evaluate_40vp_dual_loso(vp_list, preds_A, fp_budget=0.425)
        print(
            f"  [VERIFIED A] FROC25={eval_A['FROC25_0425']:.5f} | LOSO_R25_micro(a64)={eval_A['LOSO_R25_micro']:.5f} "
            f"| LOSO_R25_macro(ref)={eval_A['LOSO_R25_macro']:.5f} | FP25={eval_A['LOSO_FP25']:.5f} | empty_FP={eval_A['empty_FP']:.5f}",
            flush=True,
        )
        assert abs(eval_A["FROC25_0425"] - 0.99479) < 1e-4, eval_A["FROC25_0425"]
        assert abs(eval_A["LOSO_R25_micro"] - 0.98438) < 1e-4, eval_A["LOSO_R25_micro"]
        assert abs(eval_A["LOSO_R25_macro"] - 0.97500) < 1e-4, eval_A["LOSO_R25_macro"]
        assert abs(eval_A["LOSO_FP25"] - 0.33333) < 1e-4, eval_A["LOSO_FP25"]
        assert abs(eval_A["empty_FP"] - 0.0) < 1e-5, eval_A["empty_FP"]
        eval_A = evaluate_40vp_dual_loso(vp_list, preds_A, baseline_op_preds=eval_A["op_preds"], fp_budget=0.425)

        # Build H-warped 564 RGB frames & load 40 matched RGB integrals
        print(f"[2/9] Preparing {len(unique_fkeys)} H-warped RGB views & 40 matched RGB integrals...", flush=True)
        rgb_warped_map: dict[str, np.ndarray] = {}
        for sc, fi, fk in unique_fkeys:
            rp, tp = poses_by_sc[sc]
            im_r = np.asarray(Image.open(raw_root / sc / "RGB_rect" / rp[fi]["imagefile"]).convert("RGB"), dtype=np.uint8)
            mr = np.asarray(rp[fi]["M3x4"], dtype=np.float64)
            mt = np.asarray(tp[fi]["M3x4"], dtype=np.float64)
            w_f, _, _, _ = warp_rgb_to_thermal_frame(im_r.astype(np.float32) / 255.0, mr, mt, K_rect)
            rgb_warped_map[fk] = np.clip(np.round(w_f * 255.0), 0, 255).astype(np.uint8)

        mr28_cache = art_root / "outputs/mr28_multiview_multimodal/cache"
        int_dir = mr28_cache / "matched_rgb_integrals_40vp"
        rgb_int_u8: dict[str, np.ndarray] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            sc = str(v["scene"])
            png_p = int_dir / f"{vid}.png"
            if png_p.is_file():
                rgb_int_u8[vid] = np.asarray(Image.open(png_p).convert("RGB"), dtype=np.uint8)
            else:
                ref_local = list(v["view_indices"]).index(int(v["ref_idx"]))
                frames = [rgb_warped_map[f"{sc}:{int(fi):04d}"] for fi in v["view_indices"]]
                rgb_int_u8[vid] = render_matched_rgb_integral_frame(
                    frames, v["orig_Ms"][list(v["view_indices"])], ref_local, K,
                    distance_d=float(v["d_opt"]), tilt_x_deg=float(v["tx_opt"]), tilt_y_deg=float(v["ty_opt"]), device=device,
                )

        # Load Dataset A (Zenodo 6382373 Slice A, 432 paired integral images)
        ii_root = art_root / cfg["datasets"]["aos_integral_rel"]
        m18_dir = art_root / "outputs/mr18a_aos_image_formation_sensitivity"
        mrows = [r for r in _read_csv(m18_dir / "manifest.csv") if r.get("in_slice_a") in ("True", "true", "1")]
        da_ids: list[str] = []
        da_meta: dict[str, dict[str, Any]] = {}
        da_gts: dict[str, list[EvaluationGroundTruth]] = {}
        da_rgb_items: list[tuple[str, np.ndarray]] = []
        for r in mrows:
            sp, sc, fn, iid = str(r["split"]), str(r["scene"]), str(r["filename"]), str(r["image_id"])
            assert_stage11_12a_split_allowed(sp, sc)
            rp = ii_root / "SARAOS" / "AOS" / sp / sc / fn
            tp = ii_root / "SARAOS_thermal" / "AOS" / sp / sc / fn
            r_lbl = rp.with_suffix(".txt").read_text(encoding="utf-8").strip()
            t_lbl = tp.with_suffix(".txt").read_text(encoding="utf-8").strip()
            if r_lbl != t_lbl:
                raise RuntimeError(f"Dataset A label mismatch on {iid}")
            gts: list[EvaluationGroundTruth] = []
            for gi, ln in enumerate(t_lbl.splitlines(), start=1):
                ps = ln.strip().split()
                if len(ps) >= 5:
                    cx, cy, bw, bh = map(float, ps[1:5])
                    gts.append(EvaluationGroundTruth(iid, gi, [
                        max(0.0, (cx - 0.5 * bw) * 512.0), max(0.0, (cy - 0.5 * bh) * 512.0),
                        min(512.0, (cx + 0.5 * bw) * 512.0), min(512.0, (cy + 0.5 * bh) * 512.0),
                    ]))
            da_ids.append(iid)
            da_meta[iid] = {"split": sp, "scene": sc, "is_empty": sc in EMPTY_SCENES}
            da_gts[iid] = gts
            da_rgb_items.append((iid, np.asarray(Image.open(rp).convert("RGB"), dtype=np.uint8)))
        print(f"  Loaded {len(da_ids)} verified Dataset A (6382373 Slice A) RGB-thermal pairs.", flush=True)

        # 3. Infer & cache FP32 probability maps for ViT-B Web and DINOvTree-B QT
        print("[3/9] Running/loading FP32 RGB inference for ViT-B Web & DINOvTree-B QT on M4 MPS...", flush=True)
        src_items = [(fk, rgb_warped_map[fk]) for _, _, fk in unique_fkeys]
        int_items = [(str(v["vp_id"]), rgb_int_u8[str(v["vp_id"])]) for v in vp_list]

        prov_rows: list[dict[str, Any]] = [
            {
                "component": "thermal_winner_vits16_pseudo_16c7",
                "checkpoint_rel": ck["thermal_winner_rel"],
                "sha256": th_win_sha,
                "role": "frozen_thermal_baseline",
                "ms_per_img_aos564": float(d25_th["runtime"]["ms_per_image"]),
            }
        ]
        rgb_prob_src: dict[str, dict[str, np.ndarray]] = {}
        rgb_prob_int: dict[str, dict[str, np.ndarray]] = {}
        rgb_prob_da: dict[str, dict[str, np.ndarray]] = {}
        rgb_ms_map: dict[str, float] = {}

        for variant, dec_ckpt, dec_pref in [
            ("vitb_web", vitb_dec_ckpt, ck["rgb_vitb_web_decoder_sha256_prefix"]),
            ("dinovtree_qt", dt_dec_ckpt, ck["rgb_dinovtree_qt_decoder_sha256_prefix"]),
        ]:
            model, prov = load_stage11_4_rgb_dino_unet(
                variant,
                decoder_ckpt_path=dec_ckpt,
                expected_decoder_sha256_prefix=dec_pref,
                dinovtree_ckpt_path=(dt_qt_ckpt if variant == "dinovtree_qt" else None),
                expected_dinovtree_sha256=ck["dinovtree_qt_sha256"],
                device=device,
                local_files_only=args.local_files_only,
            )
            p_src, ms_src = infer_rgb_prob_maps_fp32(
                model, src_items, device=device, cache_npz_path=cache_dir / f"{variant}_aos564_probs.npz", batch_size=8
            )
            p_int, ms_int = infer_rgb_prob_maps_fp32(
                model, int_items, device=device, cache_npz_path=cache_dir / f"{variant}_aos_int40_probs.npz", batch_size=8
            )
            p_da, ms_da = infer_rgb_prob_maps_fp32(
                model, da_rgb_items, device=device, cache_npz_path=cache_dir / f"{variant}_dsA432_probs.npz", batch_size=8
            )
            rgb_prob_src[variant] = p_src
            rgb_prob_int[variant] = p_int
            rgb_prob_da[variant] = p_da
            rgb_ms_map[variant] = ms_src
            prov_rows.append({
                "component": f"rgb_{variant}_dinounet",
                "checkpoint_rel": (ck["rgb_vitb_web_decoder_rel"] if variant == "vitb_web" else ck["rgb_dinovtree_qt_decoder_rel"]),
                "sha256": prov["decoder_ckpt_sha256"],
                "backbone_sha256": prov.get("dinovtree_ckpt_sha256") or "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",
                "role": "rgb_control_D" if variant == "vitb_web" else "rgb_candidate_E_to_I",
                "trainable_params": prov["trainable_params"],
                "mapped_tensors": prov.get("mapped_tensor_count", ""),
                "ms_per_img_aos564": round(ms_src, 2),
                "ms_per_img_int40": round(ms_int, 2),
                "ms_per_img_dsA432": round(ms_da, 2),
            })
            print(f"  [{variant}] aos564={ms_src:.1f} ms/img | int40={ms_int:.1f} | dsA432={ms_da:.1f}", flush=True)
            del model
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

        # Load existing MR-28 RGB FCOS caches (564 views + 40 matched integrals)
        rgb_src_fcos: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_int_fcos: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for mid in ("rgb_lora_full_mvr", "rgb_frozen_full_mvr"):
            ds = json.loads((mr28_cache / f"rgb_564_{mid}.json").read_text(encoding="utf-8"))
            di = json.loads((mr28_cache / f"rgb_int40_{mid}.json").read_text(encoding="utf-8"))
            pm_s = ds["predictions"] if "predictions" in ds else ds
            pm_i = di["predictions"] if "predictions" in di else di
            rgb_src_fcos[mid] = {fk: sorted(pm_s.get(fk, []), key=lambda d: float(d["confidence"]), reverse=True) for _, _, fk in unique_fkeys}
            rgb_int_fcos[mid] = {str(v["vp_id"]): sorted(pm_i.get(str(v["vp_id"]), []), key=lambda d: float(d["confidence"]), reverse=True) for v in vp_list}

        # Extract RGB Dino U-Net detections under matched canonical rule (0.60/64/mean), native S11.4, and low-thr (0.30/64/mean)
        rules = cfg["rgb_postproc_rules"]
        r_m = rules["matched_canonical"]
        r_l = rules["low_thr_sensitivity"]
        rgb_src_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_int_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_src_nat: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_int_nat: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_int_low: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_da_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for variant in ("vitb_web", "dinovtree_qt"):
            rgb_src_m[variant] = prob_maps_to_detections(rgb_prob_src[variant], mask_threshold=r_m["mask_threshold"], min_area=r_m["min_area"], score_agg=r_m["score_agg"])
            rgb_int_m[variant] = prob_maps_to_detections(rgb_prob_int[variant], mask_threshold=r_m["mask_threshold"], min_area=r_m["min_area"], score_agg=r_m["score_agg"])
            rn = rules["vitb_web_native_s11_4"] if variant == "vitb_web" else rules["dinovtree_qt_native_s11_4"]
            rgb_src_nat[variant] = prob_maps_to_detections(rgb_prob_src[variant], mask_threshold=rn["mask_threshold"], min_area=rn["min_area"], score_agg=rn["score_agg"])
            rgb_int_nat[variant] = prob_maps_to_detections(rgb_prob_int[variant], mask_threshold=rn["mask_threshold"], min_area=rn["min_area"], score_agg=rn["score_agg"])
            rgb_int_low[variant] = prob_maps_to_detections(rgb_prob_int[variant], mask_threshold=r_l["mask_threshold"], min_area=r_l["min_area"], score_agg=r_l["score_agg"])
            rgb_da_m[variant] = prob_maps_to_detections(rgb_prob_da[variant], mask_threshold=r_m["mask_threshold"], min_area=r_m["min_area"], score_agg=r_m["score_agg"])

        # 4. Evaluate Unimodal Baselines (separate table)
        print("[4/9] Evaluating unimodal thermal and RGB baselines...", flush=True)
        unimodal_rows: list[dict[str, Any]] = []
        rgb_mv_preds_m: dict[str, dict[str, list[EvaluationPrediction]]] = {}
        rgb_mv_proj_m: dict[str, dict[str, list[Any]]] = {}
        rgb_mv_dicts_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_eval_op_for_decomp: dict[str, dict[str, list[dict[str, Any]]]] = {}

        def _record_uni(uid: str, lbl: str, mod: str, rep: str, ev: dict[str, Any]) -> None:
            unimodal_rows.append({
                "baseline_id": uid, "short_label": lbl, "modality": mod, "representation": rep,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "LOSO_R50": ev["LOSO_R50"], "LOSO_P25_micro": ev["LOSO_P25_micro"],
                "LOSO_F1_25": ev["LOSO_F1_25"], "LOSO_FP25": ev["LOSO_FP25"],
                "empty_FP": ev["empty_FP"], "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "infeasible_folds": ev["infeasible_folds"],
            })

        ev_th_single = evaluate_40vp_dual_loso(vp_list, _build_single_ref_preds(vp_list, th_src_preds))
        _record_uni("U_th_single", "Th: Single-View ViT-S 16C.7", "Thermal", "single_ref", ev_th_single)
        _record_uni("A_thermal_only_mr25", "Th: MR-25 ViT-S 16C.7 (A)", "Thermal", "mv_consensus_N16", eval_A)

        for rkey, rlbl, src_d, int_d, cfloor, rthr in [
            ("rgb_lora_full_mvr", "RGB: LoRA Full-MVR FCOS", rgb_src_fcos["rgb_lora_full_mvr"], rgb_int_fcos["rgb_lora_full_mvr"], 0.12, 0.70),
            ("rgb_frozen_full_mvr", "RGB: Frozen Full-MVR FCOS", rgb_src_fcos["rgb_frozen_full_mvr"], rgb_int_fcos["rgb_frozen_full_mvr"], 0.12, 0.70),
            ("vitb_web", "RGB: ViT-B Web + U-Net (0.60)", rgb_src_m["vitb_web"], rgb_int_m["vitb_web"], 0.30, 0.90),
            ("dinovtree_qt", "RGB: DINOvTree-B QT + U-Net (0.60)", rgb_src_m["dinovtree_qt"], rgb_int_m["dinovtree_qt"], 0.30, 0.90),
        ]:
            ev_s = evaluate_40vp_dual_loso(vp_list, _build_single_ref_preds(vp_list, src_d))
            _record_uni(f"U_{rkey}_single", f"{rlbl} [1-view]", "RGB", "single_ref", ev_s)
            mv_p, mv_proj = _build_mv_preds(vp_list, K, src_d, conf_floor=cfloor, rescue_thr=rthr)
            rgb_mv_preds_m[rkey] = mv_p
            rgb_mv_proj_m[rkey] = mv_proj
            rgb_mv_dicts_m[rkey] = {k: _preds_to_dicts(v) for k, v in mv_p.items()}
            ev_mv = evaluate_40vp_dual_loso(vp_list, mv_p)
            _record_uni(f"U_{rkey}_mv_geom", f"{rlbl} [MV-16]", "RGB", "mv_geom_N16", ev_mv)
            ev_i = evaluate_40vp_dual_loso(vp_list, {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), int_d[str(v["vp_id"])]) for v in vp_list})
            _record_uni(f"U_{rkey}_int40", f"{rlbl} [Int-16]", "RGB", "matched_integral_N16", ev_i)
            rgb_eval_op_for_decomp[rkey] = ev_i["op_preds"]

        # 5. Evaluate Controlled Multi-View + Multi-Modal Systems (A–I + Both Orders + Controls)
        print("[5/9] Evaluating controlled Systems A–I, both fusion orders, and strict-AND control...", flush=True)
        eval_by_id: dict[str, dict[str, Any]] = {"A_thermal_only_mr25": eval_A}
        main_rows: list[dict[str, Any]] = []
        fp_supp_rows: list[dict[str, Any]] = []
        scene_rows: list[dict[str, Any]] = []
        dev_param_log: dict[str, Any] = {}

        def _register_sys(
            sid: str,
            short_label: str,
            group: str,
            order: str,
            rgb_branch: str,
            preds_map: Mapping[str, Sequence[EvaluationPrediction]],
            *,
            rgb_key_for_decomp: str | None = None,
            preselected_thrs: Mapping[str, float] | None = None,
        ) -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(
                vp_list,
                preds_map,
                baseline_op_preds=eval_A["op_preds"],
                rgb_op_preds=(rgb_eval_op_for_decomp.get(rgb_key_for_decomp) if rgb_key_for_decomp else None),
                fp_budget=0.425,
                preselected_thresholds=preselected_thrs,
            )
            eval_by_id[sid] = ev
            dc = ev["decomp"]
            main_rows.append({
                "system_id": sid, "short_label": short_label, "system_group": group,
                "fusion_order": order, "rgb_branch": rgb_branch,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "delta_R25_micro_vs_A": round(ev["LOSO_R25_micro"] - eval_A["LOSO_R25_micro"], 5),
                "delta_R25_macro_vs_A": round(ev["LOSO_R25_macro"] - eval_A["LOSO_R25_macro"], 5),
                "LOSO_R50": ev["LOSO_R50"], "LOSO_R75": ev["LOSO_R75"],
                "LOSO_P25_micro": ev["LOSO_P25_micro"], "LOSO_F1_25": ev["LOSO_F1_25"],
                "LOSO_FP25": ev["LOSO_FP25"], "LOSO_FP50": ev["LOSO_FP50"],
                "fp_budget_ok": ev["fp_budget_ok"], "empty_FP": ev["empty_FP"],
                "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"],
                "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"], "FROC75_0425": ev["FROC75_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "mean_matched_iou25": ev["mean_matched_iou25"], "ctr_err_px": ev["ctr_err_px"],
                "size_R25_small": ev["size_R25_small"], "size_R25_medium": ev["size_R25_medium"], "size_R25_large": ev["size_R25_large"],
                "infeasible_folds": ev["infeasible_folds"],
            })
            fp_supp_rows.append({"system_id": sid, "short_label": short_label, "system_group": group, **dc})
            for sc in POS_SCENES:
                ps = ev["per_scene"][sc]
                scene_rows.append({"system_id": sid, "short_label": short_label, "scene": sc, **ps})
            return ev

        # A: Frozen thermal baseline
        _register_sys("A_thermal_only_mr25", "A: Thermal ViT-S MR-25 (Frozen)", "A_baseline", "thermal_only", "none", preds_A)

        # B: Existing RGB LoRA Full-MVR FCOS
        _register_sys("B_lora_fcos_p2b_rescue", "B: LoRA FCOS + Th [P2b Rescue]", "B_fcos_lora", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_fcos["rgb_lora_full_mvr"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="rgb_lora_full_mvr")
        _register_sys("B_lora_fcos_p2b_wbf", "B: LoRA FCOS + Th [P2b WBF]", "B_fcos_lora", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_fcos["rgb_lora_full_mvr"], variant="E_wbf_align_tol"), rgb_key_for_decomp="rgb_lora_full_mvr")
        _register_sys("B_lora_fcos_pre_mv_loc", "B: LoRA FCOS + Th [P1 Pre-MV Loc]", "B_fcos_lora", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_fcos["rgb_lora_full_mvr"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.60), rgb_key_for_decomp="rgb_lora_full_mvr")

        # C: Existing RGB Frozen Full-MVR FCOS
        _register_sys("C_frozen_fcos_p2b_rescue", "C: Frozen FCOS + Th [P2b Rescue]", "C_fcos_frozen", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_fcos["rgb_frozen_full_mvr"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="rgb_frozen_full_mvr")
        _register_sys("C_frozen_fcos_pre_mv_loc", "C: Frozen FCOS + Th [P1 Pre-MV Loc]", "C_fcos_frozen", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_fcos["rgb_frozen_full_mvr"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.60), rgb_key_for_decomp="rgb_frozen_full_mvr")

        # D: Matched RGB ViT-B Web + Dino U-Net (0.60/64/mean primary + native 0.70/64/p90 sensitivity)
        _register_sys("D_vitb_web_p2b_rescue_matched", "D: ViT-B Web [P2b Rescue, 0.60]", "D_vitb_web", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["vitb_web"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="vitb_web")
        _register_sys("D_vitb_web_p2b_rescue_native", "D: ViT-B Web [P2b Rescue, nat0.70]", "D_vitb_web_native", "MV->MM_P2b", "rgb_int40_nat",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_nat["vitb_web"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="vitb_web")
        _register_sys("D_vitb_web_p2b_wbf_matched", "D: ViT-B Web [P2b WBF, 0.60]", "D_vitb_web", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["vitb_web"], variant="E_wbf_align_tol"), rgb_key_for_decomp="vitb_web")
        _register_sys("D_vitb_web_p2b_loc_refine", "D: ViT-B Web [P2b Loc-Ref, 0.60]", "D_vitb_web", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["vitb_web"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55), rgb_key_for_decomp="vitb_web")
        _register_sys("D_vitb_web_p2a_rescue_matched", "D: ViT-B Web [P2a MV-RGB Rescue]", "D_vitb_web", "MV->MM_P2a", "mv_geom",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_mv_dicts_m["vitb_web"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="vitb_web")
        _register_sys("D_vitb_web_pre_mv_loc_refine", "D: ViT-B Web [P1 Pre-MV Loc]", "D_vitb_web", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_m["vitb_web"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.60), rgb_key_for_decomp="vitb_web")
        p3_web = {
            str(v["vp_id"]): run_pipeline3_joint_mv_mm(
                proj_A[str(v["vp_id"])], rgb_mv_proj_m["vitb_web"][str(v["vp_id"])],
                view_indices=[int(x) for x in v["view_indices"]], extrinsics_m3x4=v["orig_Ms"],
                ref_index=int(v["ref_idx"]), image_id=str(v["vp_id"]),
            ) for v in vp_list
        }
        _register_sys("D_vitb_web_p3_joint", "D: ViT-B Web [P3 Joint MV+MM]", "D_vitb_web", "Joint_P3", "raw564", p3_web, rgb_key_for_decomp="vitb_web")

        # E: DINOvTree-B QT + Dino U-Net (matched 0.60/64/mean + low-thr 0.30/64/mean sensitivity + P3 joint)
        ev_E_rescue = _register_sys(
            "E_dinovtree_p2b_rescue_matched", "E: DINOvTree [P2b Rescue, 0.60]", "E_dinovtree", "MV->MM_P2b", "rgb_int40",
            _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["dinovtree_qt"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="dinovtree_qt",
        )
        _register_sys(
            "E_dinovtree_p2b_rescue_low030", "E: DINOvTree [P2b Rescue, 0.30]", "E_dinovtree_sens", "MV->MM_P2b", "rgb_int40_030",
            _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_low["dinovtree_qt"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="dinovtree_qt",
        )
        p3_dt = {
            str(v["vp_id"]): run_pipeline3_joint_mv_mm(
                proj_A[str(v["vp_id"])], rgb_mv_proj_m["dinovtree_qt"][str(v["vp_id"])],
                view_indices=[int(x) for x in v["view_indices"]], extrinsics_m3x4=v["orig_Ms"],
                ref_index=int(v["ref_idx"]), image_id=str(v["vp_id"]),
            ) for v in vp_list
        }
        _register_sys("E_dinovtree_p3_joint", "E: DINOvTree [P3 Joint MV+MM]", "E_dinovtree", "Joint_P3", "raw564", p3_dt, rgb_key_for_decomp="dinovtree_qt")

        # F: DINOvTree-assisted thermal-primary RGB rescue (dev-fold tuned + P2a + P1 pre-MV)
        p_F_dev, t_F_dev, fp_F_dev = _build_dev_tuned_conf_refine_loso(
            vp_list, preds_A, rgb_int_m["dinovtree_qt"],
            mode="I1_pos_confirm_boost", param_grid=cfg["fusion_grids"]["rescue_grid"], use_rescue=True,
        )
        dev_param_log["F_dinovtree_p2b_rescue_devtuned"] = fp_F_dev
        _register_sys("F_dinovtree_p2b_rescue_devtuned", "F: DINOvTree [P2b Rescue, dev]", "F_rescue", "MV->MM_P2b", "rgb_int40",
                      p_F_dev, rgb_key_for_decomp="dinovtree_qt", preselected_thrs=t_F_dev)
        _register_sys("F_dinovtree_p2a_rescue_matched", "F: DINOvTree [P2a MV-RGB Rescue]", "F_rescue", "MV->MM_P2a", "mv_geom",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_mv_dicts_m["dinovtree_qt"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="dinovtree_qt")
        _register_sys("F_dinovtree_p1_pre_mv_rescue", "F: DINOvTree [P1 Pre-MV Rescue]", "F_rescue", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_m["dinovtree_qt"], variant="F_th_primary_rgb_rescue"), rgb_key_for_decomp="dinovtree_qt")

        # G: DINOvTree-assisted alignment-tolerant WBF (P2b, P2a, P1)
        _register_sys("G_dinovtree_p2b_wbf_matched", "G: DINOvTree [P2b WBF, 0.60]", "G_wbf", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["dinovtree_qt"], variant="E_wbf_align_tol"), rgb_key_for_decomp="dinovtree_qt")
        _register_sys("G_dinovtree_p2a_wbf_matched", "G: DINOvTree [P2a MV-RGB WBF]", "G_wbf", "MV->MM_P2a", "mv_geom",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_mv_dicts_m["dinovtree_qt"], variant="E_wbf_align_tol"), rgb_key_for_decomp="dinovtree_qt")
        _register_sys("G_dinovtree_p1_pre_mv_wbf", "G: DINOvTree [P1 Pre-MV WBF]", "G_wbf", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_m["dinovtree_qt"], variant="E_wbf_align_tol"), rgb_key_for_decomp="dinovtree_qt")

        # H: DINOvTree-assisted RGB localization refinement (Order 1 pre-MV + Order 2 reverse post-MV)
        _register_sys("H_dinovtree_pre_mv_loc_refine", "H: DINOvTree [P1 Pre-MV Loc]", "H_loc_refine", "MM->MV_P1", "raw564",
                      _build_pipeline1_mm_then_mv(vp_list, K, th_src_preds, rgb_src_m["dinovtree_qt"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.60), rgb_key_for_decomp="dinovtree_qt")
        _register_sys("H_rev_dinovtree_p2b_loc_refine", "H-rev: DINOvTree [P2b Post-MV Loc]", "H_loc_refine", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["dinovtree_qt"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55), rgb_key_for_decomp="dinovtree_qt")
        _register_sys("H_rev_dinovtree_p2a_loc_refine", "H-rev: DINOvTree [P2a Post-MV Loc]", "H_loc_refine", "MV->MM_P2a", "mv_geom",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_mv_dicts_m["dinovtree_qt"], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55), rgb_key_for_decomp="dinovtree_qt")

        # I: DINOvTree-assisted confidence refinement & conditional clutter suppression (dev-fold tuned inside LOSO)
        fg = cfg["fusion_grids"]
        p_I1, t_I1, fp_I1 = _build_dev_tuned_conf_refine_loso(
            vp_list, preds_A, rgb_int_m["dinovtree_qt"], mode="I1_pos_confirm_boost", param_grid=fg["i1_confirm_grid"]
        )
        dev_param_log["I1_dinovtree_pos_confirm_p2b"] = fp_I1
        _register_sys("I1_dinovtree_pos_confirm_p2b", "I1: DINOvTree Pos-Confirm [dev]", "I_fp_suppress", "MV->MM_P2b", "rgb_int40",
                      p_I1, rgb_key_for_decomp="dinovtree_qt", preselected_thrs=t_I1)

        p_I2, t_I2, fp_I2 = _build_dev_tuned_conf_refine_loso(
            vp_list, preds_A, rgb_int_m["dinovtree_qt"], mode="I2_cond_clutter_suppress", param_grid=fg["i2_cond_suppress_grid"]
        )
        dev_param_log["I2_dinovtree_cond_suppress_p2b"] = fp_I2
        ev_I2 = _register_sys("I2_dinovtree_cond_suppress_p2b", "I2: DINOvTree Cond-Suppress [dev]", "I_fp_suppress", "MV->MM_P2b", "rgb_int40",
                              p_I2, rgb_key_for_decomp="dinovtree_qt", preselected_thrs=t_I2)

        p_I3, t_I3, fp_I3 = _build_dev_tuned_conf_refine_loso(
            vp_list, preds_A, rgb_int_m["dinovtree_qt"], mode="I3_rgb_probmap_clutter_aware",
            param_grid=fg["i3_probmap_grid"], rgb_prob_maps=rgb_prob_int["dinovtree_qt"],
        )
        dev_param_log["I3_dinovtree_probmap_p2b"] = fp_I3
        _register_sys("I3_dinovtree_probmap_p2b", "I3: DINOvTree ProbMap-Aware [dev]", "I_fp_suppress", "MV->MM_P2b", "rgb_int40_prob",
                      p_I3, rgb_key_for_decomp="dinovtree_qt", preselected_thrs=t_I3)

        # Explicitly separated strict-AND diagnostic control
        _register_sys("CTRL_strict_and_agree_dinovtree", "CTRL: Strict AND Agree (IoU≥0.25)", "CTRL_diagnostic", "MV->MM_P2b", "rgb_int40",
                      _build_pipeline2_mv_then_mm(vp_list, preds_A, rgb_int_m["dinovtree_qt"], variant="strict_and_agree"), rgb_key_for_decomp="dinovtree_qt")

        # 6. Separate Dataset A Benchmark (Zenodo 6382373 Slice A — 432 paired integral images)
        print("[6/9] Running separate Dataset A (Zenodo 6382373 Slice A, 432 pairs) experiment...", flush=True)
        da_th_raw = json.loads((m18_dir / "predictions/dino_unet_pseudo_mask_p16c7_predictions.json").read_text(encoding="utf-8"))
        da_set = set(da_ids)
        da_th: dict[str, list[dict[str, Any]]] = {k: [] for k in da_ids}
        for r in da_th_raw:
            iid = str(r["image_id"])
            if iid in da_set:
                x, y, w, h = [float(v) for v in r["bbox"]]
                da_th[iid].append({"box": [x, y, x + w, y + h], "confidence": float(r["score"])})
        for k in da_th:
            da_th[k].sort(key=lambda d: d["confidence"], reverse=True)

        mr07_cache = art_root / "outputs/mr07_multimodal_fusion/cache"
        da_lora = json.loads((mr07_cache / "dsA_rgb_lora_full_mvr.json").read_text(encoding="utf-8"))
        da_lora_p = da_lora["predictions"] if "predictions" in da_lora else da_lora
        da_frz = json.loads((mr07_cache / "dsA_rgb_frozen_full_mvr.json").read_text(encoding="utf-8"))
        da_frz_p = da_frz["predictions"] if "predictions" in da_frz else da_frz

        slice_a_rows: list[dict[str, Any]] = []
        for aid, lbl, r_map, fmode in [
            ("dsA_A_thermal_only", "A: Thermal ViT-S 16C.7", None, "thermal_only"),
            ("dsA_U_dinovtree_rgb_only", "RGB Only: DINOvTree-B QT", rgb_da_m["dinovtree_qt"], "rgb_only"),
            ("dsA_U_vitb_web_rgb_only", "RGB Only: ViT-B Web", rgb_da_m["vitb_web"], "rgb_only"),
            ("dsA_B_lora_fcos_rescue", "B: LoRA FCOS [F_rescue]", da_lora_p, "F_th_primary_rgb_rescue"),
            ("dsA_C_frozen_fcos_rescue", "C: Frozen FCOS [F_rescue]", da_frz_p, "F_th_primary_rgb_rescue"),
            ("dsA_D_vitb_web_rescue", "D: ViT-B Web [F_rescue]", rgb_da_m["vitb_web"], "F_th_primary_rgb_rescue"),
            ("dsA_E_dinovtree_rescue", "E: DINOvTree [F_rescue]", rgb_da_m["dinovtree_qt"], "F_th_primary_rgb_rescue"),
            ("dsA_G_dinovtree_wbf", "G: DINOvTree [E_wbf]", rgb_da_m["dinovtree_qt"], "E_wbf_align_tol"),
            ("dsA_I1_dinovtree_confirm", "I1: DINOvTree [Pos-Confirm]", rgb_da_m["dinovtree_qt"], "I1_pos_confirm_boost"),
            ("dsA_I2_dinovtree_suppress", "I2: DINOvTree [Cond-Suppress]", rgb_da_m["dinovtree_qt"], "I2_cond_clutter_suppress"),
            ("dsA_CTRL_strict_and", "CTRL: Strict AND (IoU≥0.25)", rgb_da_m["dinovtree_qt"], "C_agree_iou_strict"),
        ]:
            pm: dict[str, list[EvaluationPrediction]] = {}
            for iid in da_ids:
                if fmode == "thermal_only":
                    fused = da_th[iid]
                elif fmode == "rgb_only":
                    fused = list(r_map.get(iid, []))
                elif fmode in ("I1_pos_confirm_boost", "I2_cond_clutter_suppress"):
                    fused = fuse_confidence_refinement_frame(
                        da_th[iid], list(r_map.get(iid, [])), mode=fmode,
                        alpha=0.20, beta=(0.10 if fmode == "I2_cond_clutter_suppress" else 0.0), protect_thr=0.985,
                    )
                else:
                    fused = fuse_multimodal_frame(
                        da_th[iid], list(r_map.get(iid, [])), fmode,
                        w_th=0.80, iou_match=0.15, center_tol_px=18.0, rgb_rescue_floor=0.55,
                    )
                pm[iid] = _dicts_to_preds(iid, fused)
            ev_da = _eval_slice_a_6fold_loso(da_ids, da_meta, da_gts, pm, fp_budget=0.425)
            slice_a_rows.append({"system_id": aid, "short_label": lbl, "mode": fmode, **ev_da})

        # 7. Statistical Validation (B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni)
        print("[7/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        contrasts = [
            ("vs_A", "E_dinovtree_p2b_rescue - A_thermal", "E_dinovtree_p2b_rescue_matched", "A_thermal_only_mr25"),
            ("vs_A", "F_dinovtree_p2b_devtuned - A_thermal", "F_dinovtree_p2b_rescue_devtuned", "A_thermal_only_mr25"),
            ("vs_A", "G_dinovtree_p2b_wbf - A_thermal", "G_dinovtree_p2b_wbf_matched", "A_thermal_only_mr25"),
            ("vs_A", "H_dinovtree_pre_mv_loc - A_thermal", "H_dinovtree_pre_mv_loc_refine", "A_thermal_only_mr25"),
            ("vs_A", "I2_dinovtree_cond_suppress - A_thermal", "I2_dinovtree_cond_suppress_p2b", "A_thermal_only_mr25"),
            ("vs_A", "I3_dinovtree_probmap - A_thermal", "I3_dinovtree_probmap_p2b", "A_thermal_only_mr25"),
            ("vs_A", "CTRL_strict_and - A_thermal", "CTRL_strict_and_agree_dinovtree", "A_thermal_only_mr25"),
            ("D_vs_E", "E_dinovtree - D_vitb_web [P2b Rescue]", "E_dinovtree_p2b_rescue_matched", "D_vitb_web_p2b_rescue_matched"),
            ("D_vs_E", "G_dinovtree - D_vitb_web [P2b WBF]", "G_dinovtree_p2b_wbf_matched", "D_vitb_web_p2b_wbf_matched"),
            ("D_vs_E", "H_dinovtree - D_vitb_web [P1 Pre-MV]", "H_dinovtree_pre_mv_loc_refine", "D_vitb_web_pre_mv_loc_refine"),
            ("vs_FCOS", "E_dinovtree - B_lora_fcos [P2b Rescue]", "E_dinovtree_p2b_rescue_matched", "B_lora_fcos_p2b_rescue"),
            ("vs_FCOS", "G_dinovtree - B_lora_fcos [P2b WBF]", "G_dinovtree_p2b_wbf_matched", "B_lora_fcos_p2b_wbf"),
            ("order", "H_pre_mv - H_rev_p2b [Loc-Ref Order]", "H_dinovtree_pre_mv_loc_refine", "H_rev_dinovtree_p2b_loc_refine"),
            ("order", "F_p1_pre_mv - E_p2b [Rescue Order]", "F_dinovtree_p1_pre_mv_rescue", "E_dinovtree_p2b_rescue_matched"),
        ]
        stat_rows = compute_stage11_12a_holm_contrasts(
            eval_by_id,
            contrasts,
            n_resamples=int(cfg["statistics"]["bootstrap_resamples"]),
            seed=int(cfg["statistics"]["seed"]),
        )

        # Auxiliary ForestPersons RGB eval200 (UNPAIRED) & ForestPersonsIR val600 preservation
        aux_rgb_rows = _compute_rgb_eval200_aux_breakdown(art_root, cfg, _REPO_ROOT)
        s1110_mat = {r["model_id"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_10/final_benchmark_matrix.csv")}
        ir_pres_rows = [
            {
                "model_id": mid,
                "ir_val600_R50": s1110_mat[mid]["ir_R50"],
                "ir_val600_FP50": s1110_mat[mid]["ir_FP50"],
                "ir_val600_F1_50": s1110_mat[mid]["ir_F1_50"],
                "ir_val600_AP50": s1110_mat[mid]["ir_AP50"],
                "ir_val600_AP75": s1110_mat[mid]["ir_AP75"],
                "status": "PRESERVED_UNMODIFIED",
            }
            for mid in ("vits16_pseudo_16c7", "vitl16_sat_11_2", "dinovtree_qt_11_4", "vitb16_web_11_4")
        ]

        # 8. Export CSVs, 8 Figures, 94-Sheet Cumulative Workbook & JSON Summary
        print("[8/9] Exporting 10 CSVs, 8 PNG figures, and 94-sheet cumulative workbook...", flush=True)
        _write_csv(doc_dir / "main_systems_A_to_I.csv", main_rows)
        _write_csv(doc_dir / "unimodal_baselines.csv", unimodal_rows)
        _write_csv(doc_dir / "dataset_a_integral_results.csv", slice_a_rows)
        _write_csv(doc_dir / "scene_level_results.csv", scene_rows)
        _write_csv(doc_dir / "fp_suppression_decomposition.csv", fp_supp_rows)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", stat_rows)
        _write_csv(doc_dir / "rgb_eval200_aux_diagnostics.csv", aux_rgb_rows)
        _write_csv(doc_dir / "ir_val600_preservation.csv", ir_pres_rows)
        _write_csv(doc_dir / "checkpoint_provenance.csv", prov_rows)
        dev_rows = [
            {"system_id": sid, "fold_scene": sc, **params}
            for sid, fdict in dev_param_log.items()
            for sc, params in fdict.items()
        ]
        _write_csv(doc_dir / "dev_fold_selected_params.csv", dev_rows)

        fig_names = _generate_8_figures(
            fig_dir,
            main_rows=main_rows,
            unimodal_rows=unimodal_rows,
            slice_a_rows=slice_a_rows,
            scene_rows=scene_rows,
            fp_supp_rows=fp_supp_rows,
            vp_list=vp_list,
            th_frame_u8=th_frame_u8,
            rgb_int_u8=rgb_int_u8,
            rgb_warped_map=rgb_warped_map,
            op_A=eval_A["op_preds"],
            op_dt_rgb=rgb_eval_op_for_decomp["dinovtree_qt"],
            op_E_rescue=ev_E_rescue["op_preds"],
            op_I2=ev_I2["op_preds"],
            dt_int_probs=rgb_prob_int["dinovtree_qt"],
        )

        wb_in = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_10.xlsx"
        wb_out = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12A.xlsx"
        n_sheets, wb_out_sha = _build_cumulative_workbook(
            wb_in, wb_out,
            [
                ("S11_12A_Systems_A_I", main_rows),
                ("S11_12A_Unimodal", unimodal_rows),
                ("S11_12A_DatasetA_Int", slice_a_rows),
                ("S11_12A_PerScene", scene_rows),
                ("S11_12A_FP_Decomp", fp_supp_rows),
                ("S11_12A_Bootstrap_Holm", stat_rows),
                ("S11_12A_Prov_Aux", prov_rows + ir_pres_rows),
            ],
        )
        # Re-verify all 10 prior workbooks untouched
        wb_shas_after = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
        assert wb_shas_after == wb_shas

        # Print key headline table
        print("\n=== STAGE 11.12A HEADLINE RESULTS (AOS Zenodo 4024677, 40 non-TEST vps) ===", flush=True)
        for r in main_rows:
            print(
                f"  {r['short_label']:34s} | R25m={r['LOSO_R25_micro']:.4f} R25M={r['LOSO_R25_macro']:.4f} "
                f"AP50={r['AP50']:.4f} FROC25={r['FROC25_0425']:.4f} FP25={r['LOSO_FP25']:.4f} emp={r['empty_FP']:.4f}",
                flush=True,
            )

        # 9. Log online W&B (aggregate metrics, tables & native charts only) & write summary JSON
        print("[9/9] Logging online W&B aggregate metrics, tables, charts, and summary JSON...", flush=True)
        wb_run_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_run_id is not None:
            agg_metrics = {
                "stage11_12a/baseline_A_FROC25": eval_A["FROC25_0425"],
                "stage11_12a/baseline_A_LOSO_R25_micro": eval_A["LOSO_R25_micro"],
                "stage11_12a/baseline_A_LOSO_R25_macro": eval_A["LOSO_R25_macro"],
                "stage11_12a/baseline_A_FP25": eval_A["LOSO_FP25"],
                "stage11_12a/baseline_A_empty_FP": eval_A["empty_FP"],
                "stage11_12a/E_dinovtree_rescue_R25_micro": ev_E_rescue["LOSO_R25_micro"],
                "stage11_12a/E_dinovtree_rescue_AP50": ev_E_rescue["AP50"],
                "stage11_12a/E_dinovtree_rescue_FP25": ev_E_rescue["LOSO_FP25"],
                "stage11_12a/I2_cond_suppress_R25_micro": ev_I2["LOSO_R25_micro"],
                "stage11_12a/I2_cond_suppress_FP25": ev_I2["LOSO_FP25"],
                "stage11_12a/n_stat_tests": len(stat_rows),
                "stage11_12a/n_holm_sig_05": sum(1 for r in stat_rows if r.get("sig_holm_05")),
                "stage11_12a/workbook_sheets": n_sheets,
                "stage11_12a/elapsed_seconds": round(time.perf_counter() - t_start, 2),
                "stage11_12a/rss_mib": _rss_mib(),
            }
            tracker.log(agg_metrics)
            tracker.update_summary(agg_metrics)
            tracker.log_table(
                "stage11_12a_main_systems_A_to_I",
                columns=list(main_rows[0].keys()),
                rows=[[r[k] for k in main_rows[0].keys()] for r in main_rows],
            )
            tracker.log_table(
                "stage11_12a_unimodal_baselines",
                columns=list(unimodal_rows[0].keys()),
                rows=[[r[k] for k in unimodal_rows[0].keys()] for r in unimodal_rows],
            )
            tracker.log_table(
                "stage11_12a_dataset_a_integral",
                columns=list(slice_a_rows[0].keys()),
                rows=[[r[k] for k in slice_a_rows[0].keys()] for r in slice_a_rows],
            )
            tracker.log_table(
                "stage11_12a_paired_bootstrap_holm",
                columns=list(stat_rows[0].keys()),
                rows=[[None if r[k] == "" else r[k] for k in stat_rows[0].keys()] for r in stat_rows],
            )
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    tbl_bar = tracker._wandb.Table(
                        columns=["System", "R25_micro", "AP50", "FP25"],
                        data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"], r["LOSO_FP25"]] for r in main_rows[:14]],
                    )
                    tracker._run.log({
                        "stage11_12a/bar_R25_micro": tracker._wandb.plot.bar(tbl_bar, "System", "R25_micro", title="Stage 11.12A: LOSO R25 (micro a64)"),
                        "stage11_12a/bar_AP50": tracker._wandb.plot.bar(tbl_bar, "System", "AP50", title="Stage 11.12A: Strict AP50"),
                    })
            except Exception as exc:
                print(f"  [warn] Optional W&B native chart skipped: {exc}", flush=True)

        elapsed = round(time.perf_counter() - t_start, 2)
        summary = {
            "stage": "11.12A",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "device": str(device),
            "elapsed_seconds": elapsed,
            "rss_mib": _rss_mib(),
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "airesq_zip_reopened": False,
            "canonical_mr25_verified": {
                "FROC25_0425": eval_A["FROC25_0425"],
                "LOSO_R25_micro_a64": eval_A["LOSO_R25_micro"],
                "LOSO_R25_macro_ref": eval_A["LOSO_R25_macro"],
                "LOSO_FP25": eval_A["LOSO_FP25"],
                "empty_FP": eval_A["empty_FP"],
                "AP50": eval_A["AP50"],
            },
            "workbook_out_name": wb_out.name,
            "workbook_out_sheets": n_sheets,
            "workbook_out_sha256": wb_out_sha,
            "preserved_workbooks_sha256": wb_shas_after,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "figures": fig_names,
            "wandb": {"run_id": wb_run_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"]},
            "n_systems_evaluated": len(main_rows),
            "n_unimodal_baselines": len(unimodal_rows),
            "n_dataset_a_systems": len(slice_a_rows),
            "n_stat_tests": len(stat_rows),
            "n_holm_sig_05": sum(1 for r in stat_rows if r.get("sig_holm_05")),
            "stage_11_13_started": False,
        }
        (doc_dir / "stage_11_12a_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12A complete in {elapsed:.1f}s | workbook={wb_out.name} ({n_sheets} sheets) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
