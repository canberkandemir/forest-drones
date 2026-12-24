#!/usr/bin/env python3
"""Stage 11.12G: SAT-Distilled Thermal and RGB LoRA FCOS Geometric Multi-View Fusion.

Controlled ZERO-retraining multimodal study comparing:
  - Model A: Original thermal ViT-S/16 Web + Dino U-Net (16C.7, min_area=64) [FROZEN WINNER]
  - Model B: SAT-distilled thermal ViT-S/16 + Dino U-Net (11.12D Arm 3, strict OOF O1-O6)
  - Model C: RGB DINOv3 ViT-S/16 + LoRA Full-MVR FCOS
  - Model D: RGB DINOv3 ViT-S/16 + Frozen Full-MVR FCOS (matched secondary control)

Experiments E1-E11 across two strictly separated, non-TEST paired benchmarks:
  - Zenodo 4024677 (40 non-TEST vps, 564 H-warped RGB views + 40 matched integrals, 6-fold OOF LOSO)
  - Zenodo 6382373 Slice A (432 paired integral images, 6-fold OOF LOSO)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import resource
import shutil
import sys
import time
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
)
from forestpersons.mr28_multiview_multimodal_fusion import (
    fuse_mv_thermal_with_rgb_branch,
    run_canonical_mr25_exact,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.stage11_12a_dinovtree_fusion import (
    EMPTY_SCENES,
    POS_SCENES,
    compute_stage11_12a_holm_contrasts,
    evaluate_40vp_dual_loso,
)
from forestpersons.stage11_12f_vits_sat_distill_fusion import (
    POSITIVE_AOS_SCENES,
    extract_dets_from_prob_dict,
    fuse_recall_preserving_loc_refine,
    verify_pair_alignment_record,
)
from forestpersons.stage11_12g_sat_rgb_lora_fusion import (
    assert_stage11_12g_split_allowed,
    build_multimodal_compute_summary,
    compute_matched_distillation_deltas,
    sha256_file,
    verify_multimodal_registration_audit,
    verify_oof_fold_assignment,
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


def _dicts_to_preds(img_id: str, dets: Sequence[Mapping[str, Any]]) -> list[EvaluationPrediction]:
    return [EvaluationPrediction(img_id, [float(v) for v in d["box"]], float(d["confidence"])) for d in dets]


def _preds_to_dicts(preds: Sequence[EvaluationPrediction]) -> list[dict[str, Any]]:
    return [{"box": [float(v) for v in p.box], "confidence": float(p.confidence)} for p in preds]


def _count_bib_entries(path: Path) -> int:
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
        "Stage 11.12A": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12A.xlsx",
        "Stage 11.12B": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12B.xlsx",
        "Stage 11.12C": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12C.xlsx",
        "Stage 11.12D": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12D.xlsx",
        "Stage 11.12E": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12E.xlsx",
        "Stage 11.12F": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12F.xlsx",
    }
    out: dict[str, str] = {}
    for label, exp in expected_map.items():
        p = art_root / rel_map[label]
        if not p.is_file():
            raise FileNotFoundError(f"Preserved workbook missing: {label} ({p})")
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"Preserved workbook SHA-256 mismatch for {label}: {got} != {exp}")
        out[label] = got
    return out


def _build_mv_preds(
    vp_list: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    src_dets_by_fk: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    conf_floor: float,
    rescue_thr: float | None,
) -> dict[str, list[EvaluationPrediction]]:
    out: dict[str, list[EvaluationPrediction]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        vids = [int(x) for x in v["view_indices"]]
        per_view = {fi: _dicts_to_preds(f"{sc}:{fi:04d}", src_dets_by_fk.get(f"{sc}:{fi:04d}", [])) for fi in vids}
        fused, _, _ = run_canonical_mr25_exact(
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
        )
        out[str(v["vp_id"])] = fused
    return out


def _build_pipeline1_mm_then_mv(
    vp_list: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    th_src: Mapping[str, Sequence[Mapping[str, Any]]],
    rgb_src: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    variant: str,
    fp: Mapping[str, Any],
) -> dict[str, list[EvaluationPrediction]]:
    th_cf = float(fp["th_conf_floor"])
    th_rt = float(fp["th_rescue_thr"])
    r_mc = float(fp["rgb_min_conf_pre_mv"])
    loc_w = float(fp["loc_w_th_pre_mv"])
    iou_m = float(fp["iou_match"])
    ctol = float(fp["center_tol_px"])
    out: dict[str, list[EvaluationPrediction]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        vids = [int(x) for x in v["view_indices"]]
        per_view: dict[int, list[EvaluationPrediction]] = {}
        for fi in vids:
            fk = f"{sc}:{fi:04d}"
            t_d = [dict(d) for d in th_src.get(fk, []) if float(d["confidence"]) >= th_cf]
            r_d = [dict(d) for d in rgb_src.get(fk, []) if float(d["confidence"]) >= r_mc]
            if variant == "th_conf_unchanged_rgb_loc_refine":
                fused_s = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, variant, loc_w_th=loc_w, iou_match=iou_m, center_tol_px=ctol,
                )
            elif variant == "F_th_primary_rgb_rescue":
                fused_s = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, variant, w_th=float(fp["w_th"]), loc_w_th=loc_w,
                    iou_match=iou_m, center_tol_px=ctol,
                    rgb_rescue_floor=float(fp["rgb_rescue_floor"]), rgb_rescue_scale=float(fp["rgb_rescue_scale"]),
                )
            elif variant == "E_wbf_align_tol":
                fused_s = fuse_mv_thermal_with_rgb_branch(
                    t_d, r_d, variant, w_th=float(fp["w_th"]), loc_w_th=loc_w,
                    iou_match=iou_m, center_tol_px=ctol,
                )
            else:
                raise ValueError(f"Unknown P1 variant: {variant}")
            per_view[fi] = _dicts_to_preds(fk, fused_s)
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
            source_conf_floor=(th_cf if variant == "th_conf_unchanged_rgb_loc_refine" else 0.05),
            single_view_rescue_conf=th_rt,
        )
        out[str(v["vp_id"])] = fused_mv
    return out


def _build_pipeline2_mv_then_mm(
    vp_list: Sequence[Mapping[str, Any]],
    th_mv_preds: Mapping[str, Sequence[EvaluationPrediction]],
    rgb_branch_dicts: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    variant: str,
    fp: Mapping[str, Any],
    use_fold_platt: bool = True,
) -> dict[str, list[EvaluationPrediction]]:
    gt_by_vp = {str(v["vp_id"]): list(v["gts"]) for v in vp_list}
    th_dicts = {str(v["vp_id"]): _preds_to_dicts(th_mv_preds.get(str(v["vp_id"]), [])) for v in vp_list}
    loc_w = float(fp["loc_w_th_post_mv"])
    iou_m = float(fp["iou_match"])
    ctol = float(fp["center_tol_px"])

    if variant == "th_conf_unchanged_rgb_loc_refine":
        out: dict[str, list[EvaluationPrediction]] = {}
        r_mc = float(fp["rgb_min_conf"])
        for v in vp_list:
            vid = str(v["vp_id"])
            r_clean = [dict(d) for d in rgb_branch_dicts.get(vid, []) if float(d["confidence"]) >= r_mc]
            out[vid] = _dicts_to_preds(vid, fuse_mv_thermal_with_rgb_branch(
                th_dicts[vid], r_clean, variant, loc_w_th=loc_w, iou_match=iou_m, center_tol_px=ctol,
            ))
        return out

    if variant == "strict_and_agree":
        out_c: dict[str, list[EvaluationPrediction]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            out_c[vid] = _dicts_to_preds(vid, fuse_mv_thermal_with_rgb_branch(
                th_dicts[vid], [dict(d) for d in rgb_branch_dicts.get(vid, [])], "strict_and_agree", iou_match=0.25,
            ))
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
            out_preds[vid] = _dicts_to_preds(vid, fuse_mv_thermal_with_rgb_branch(
                t_ev[vid], r_ev[vid], variant, w_th=float(fp["w_th"]), loc_w_th=loc_w,
                iou_match=iou_m, center_tol_px=ctol, rgb_rescue_floor=float(fp["rgb_rescue_floor"]),
            ))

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
        out_preds[eid] = _dicts_to_preds(eid, fuse_mv_thermal_with_rgb_branch(
            t_em[eid], r_em[eid], variant, w_th=float(fp["w_th"]), loc_w_th=loc_w,
            iou_match=iou_m, center_tol_px=ctol, rgb_rescue_floor=float(fp["rgb_rescue_floor"]),
        ))
    return out_preds


def _eval_slice_a_6fold_loso(
    img_ids: Sequence[str],
    meta_by_id: Mapping[str, Mapping[str, Any]],
    gts_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    preds_by_id: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    gt_list = [g for iid in img_ids for g in gts_by_id[iid]]
    pred_lists = {iid: list(preds_by_id.get(iid, [])) for iid in img_ids}
    empty_ids = [iid for iid in img_ids if meta_by_id[iid]["is_empty"]]

    tot_tp25 = tot_fp25 = tot_gt = 0
    tot_tp50 = 0
    fold_r25, fold_fp25, fold_emp, thrs = [], [], [], []
    for held in POS_SCENES:
        cal_ids = [iid for iid in img_ids if meta_by_id[iid]["scene"] != held]
        ev_ids = [iid for iid in img_ids if meta_by_id[iid]["scene"] == held]
        if not ev_ids:
            continue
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
        sar_ev = evaluate_sar_detection_suite(ev_gt, ev_pr, ev_ids, confidence_threshold=thr, fp_budgets=(fp_budget,))
        op = sar_ev["operating_by_iou"]["iou25"]
        tot_tp25 += int(op["tp"])
        tot_tp50 += int(sar_ev["operating_by_iou"]["iou50"]["tp"])
        tot_fp25 += int(op["fp"])
        tot_gt += len(ev_gt)
        fold_r25.append(float(op["recall"]))
        fold_fp25.append(float(op["fp_per_image"]))
        efp = sum(1 for eid in empty_ids for p in pred_lists[eid] if p.confidence >= thr) / max(len(empty_ids), 1)
        fold_emp.append(efp)

    med_thr = float(np.median(thrs)) if thrs else 1.01
    sar_pool = evaluate_sar_detection_suite(
        gt_list, [p for iid in img_ids for p in pred_lists[iid]], list(img_ids),
        confidence_threshold=med_thr, fp_budgets=(fp_budget,),
    )
    return {
        "n_images": len(img_ids),
        "LOSO_R25_micro": round(tot_tp25 / max(tot_gt, 1), 5),
        "LOSO_R25_macro": round(float(np.mean(fold_r25)) if fold_r25 else 0.0, 5),
        "LOSO_R50": round(tot_tp50 / max(tot_gt, 1), 5),
        "LOSO_FP25": round(float(np.mean(fold_fp25)) if fold_fp25 else 0.0, 5),
        "empty_FP": round(float(np.mean(fold_emp)) if fold_emp else 0.0, 5),
        "AP": round(float(sar_pool["coco_standard"]["AP"]), 5),
        "AP25": round(float(sar_pool["ap_by_iou"]["AP25"]), 5),
        "AP50": round(float(sar_pool["ap_by_iou"]["AP50"]), 5),
        "AP75": round(float(sar_pool["ap_by_iou"]["AP75"]), 5),
        "FROC25_0425": round(float(sar_pool["froc_by_iou"]["iou25"]["recall_at_fp_budgets"].get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(sar_pool["froc_by_iou"]["iou50"]["recall_at_fp_budgets"].get("0.425", 0.0)), 5),
    }


def _generate_8_figures(
    fig_dir: Path,
    *,
    main_rows: Sequence[Mapping[str, Any]],
    iso_rows: Sequence[Mapping[str, Any]],
    slice_a_rows: Sequence[Mapping[str, Any]],
    scene_rows: Sequence[Mapping[str, Any]],
    compute_rows: Sequence[Mapping[str, Any]],
    gal_items: Sequence[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    def _dbox(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.5, ls: str = "-") -> None:
        for b in boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw, linestyle=ls))

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: Architecture Diagram
    fig, ax = plt.subplots(figsize=(14.4, 5.8), dpi=160)
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.8); ax.axis("off")
    def _bx(x: float, y: float, w: float, h: float, t: str, s: str, fc: str, ec: str) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", fc=fc, ec=ec, lw=1.9))
        ax.text(x + w / 2, y + h * 0.65, t, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, s, ha="center", va="center", fontsize=7.1, color="#334155")
    def _arr(x1: float, y1: float, x2: float, y2: float, c: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.7, color=c))
    _bx(0.3, 3.65, 2.75, 1.25, "Model A: Orig Thermal", "ViT-S/16 Web + Dino U-Net\n16C.7, a64 · 2fede9b9...", "#FEE2E2", "#DC2626")
    _bx(0.3, 2.15, 2.75, 1.25, "Model B: SAT-Distilled", "Arm 3 (Strict OOF O1–O6)\nAP50=0.611 · R25m=0.938", "#DBEAFE", "#2563EB")
    _bx(0.3, 0.65, 2.75, 1.25, "Model C / D: RGB FCOS", "LoRA r4 (67cca34f...) [C]\nFrozen Ctrl (6843d1d5...) [D]", "#FEF3C7", "#D97706")
    _bx(3.6, 2.95, 3.05, 1.75, "E11 Tri-Branch (11.12F+G)", "E12a Recall-Pres Thermal\n(R25m=0.9844, AP50=0.5773)\n+ RGB LoRA Rescue / WBF", "#D1FAE5", "#059669")
    _bx(3.6, 0.85, 3.05, 1.75, "Matched Isolation (E3–E10)", "Identical Fusion Rules:\nOrig vs Distilled (P2b / P2a / P1)\nRescue · WBF · LocRef · CTRL", "#E0E7FF", "#4F46E5")
    _bx(7.25, 1.85, 3.05, 2.15, "Registration & Geometry", "Zenodo 4024677 (564 H-warped\nRGB + 40 matched integrals)\nZenodo 6382373 Slice A\n(432 integral pairs, separate)", "#F8FAFC", "#475569")
    _bx(10.85, 1.85, 3.25, 2.15, "Evaluation & Holm Tests", "6-Fold OOF LOSO (FP ≤ 0.425)\nExact Sign-Flip + B=5,000 Boot\n147-Sheet Workbook + W&B\nFrozen Winner Unchanged", "#F1F5F9", "#334155")
    _arr(3.10, 4.20, 3.55, 4.00, "#DC2626"); _arr(3.10, 2.75, 3.55, 3.60, "#2563EB")
    _arr(3.10, 1.30, 3.55, 3.20, "#D97706"); _arr(3.10, 2.75, 3.55, 1.95, "#2563EB")
    _arr(3.10, 1.25, 3.55, 1.50, "#D97706"); _arr(3.10, 4.10, 3.55, 2.30, "#DC2626")
    _arr(6.70, 3.65, 7.20, 3.15, "#059669"); _arr(6.70, 1.85, 7.20, 2.65, "#4F46E5")
    _arr(10.35, 2.92, 10.80, 2.92, "#334155")
    ax.text(7.2, 5.40, "Stage 11.12G — SAT-Distilled Thermal & RGB LoRA FCOS Geometric Multi-View Fusion", ha="center", fontsize=12.4, fontweight="bold", color="#0F172A")
    ax.text(7.2, 5.08, "Zero Retraining · Strict OOF Arm 3 Checkpoints on Both Datasets · Exact Verified Registration & Pairing", ha="center", fontsize=8.4, color="#475569")
    fn = "01_architecture_diagram_stage11_12g.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: AOS Multimodal Pareto Frontier
    fig, ax = plt.subplots(figsize=(11.2, 7.0), dpi=150)
    cmap_g = {
        "E1_E2_thermal": ("#DC2626", "s", 110, "E1/E2: Thermal Only"),
        "E3_E4_MR28": ("#0F172A", "P", 130, "E3/E4: MR-28 Orig+LoRA"),
        "E5_E7_dist_lora": ("#2563EB", "D", 95, "E5–E7: Arm 3+LoRA"),
        "E8_dist_frozen": ("#0EA5E9", "^", 85, "E8: Arm 3+Frozen Ctrl"),
        "E9_order1": ("#7C3AED", "v", 80, "E9: Order 1 (Fuse→MV)"),
        "E10_order2_p2a": ("#EA580C", "o", 80, "E10: Order 2 (P2a MV-RGB)"),
        "E11_tri_branch": ("#059669", "*", 230, "E11: E12a + RGB"),
        "CTRL": ("#64748B", "X", 100, "CTRL: Strict AND"),
    }
    seen_l = set()
    for r in main_rows:
        if r["system_id"] in ("CTRL_strict_and_arm3_lora", "E9b_p1_arm3_lora_wbf"):
            continue
        g = r["system_group"]
        col, mk, sz, lg = cmap_g.get(g, ("#334155", "o", 70, g))
        lbl = lg if lg not in seen_l else None
        seen_l.add(lg)
        fc = col if r["fp_budget_ok"] else "none"
        ax.scatter(r["LOSO_R25_micro"], r["AP50"], s=sz, marker=mk, facecolors=fc, edgecolors=col, linewidths=1.6, label=lbl, zorder=4)
    # Reference Stage 11.12F E12a
    ax.scatter([0.9844], [0.5773], s=140, marker="h", color="#10B981", edgecolors="#064E3B", linewidths=1.4, label="Ref: 11.12F E12a (Th-only)", zorder=5)
    by_id = {r["system_id"]: r for r in main_rows}
    for sid, ox, oy, txt in [
        ("E1_orig_vits", -96, 6, "E1 Orig Th"),
        ("E2_arm3_oof", -92, -6, "E2 Arm 3 Th"),
        ("E3_orig_lora_rescue", -118, -28, "E3 MR-28 Rescue"),
        ("E4_orig_lora_wbf", -118, 6, "E4 MR-28 WBF ★"),
        ("E5_arm3_lora_rescue", -122, -2, "E5 Arm3+LoRA R"),
        ("E6_arm3_lora_wbf", -128, -26, "E6 Arm3+LoRA WBF"),
        ("E9a_p1_arm3_lora_rescue", -132, 2, "E9a P1 Arm3+LoRA ★"),
        ("E7ref_orig_lora_pre_mv_loc", -142, -4, "E7ref P1a Ceiling (FP=.467)"),
        ("E11a_e12a_lora_rescue", -122, 20, "E11a E12a+LoRA R ★"),
        ("E11b_e12a_lora_wbf", -126, -34, "E11b E12a+LoRA WBF"),
    ]:
        if sid in by_id:
            r = by_id[sid]
            ax.annotate(f"{txt}\n({r['LOSO_R25_micro']:.3f}, {r['AP50']:.3f})", (r["LOSO_R25_micro"], r["AP50"]),
                        xytext=(ox, oy), textcoords="offset points", fontsize=6.9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.93),
                        arrowprops=dict(arrowstyle="-", lw=0.8, color="#64748B"))
    ax.text(0.913, 0.315, "Off-scale collapsed systems:\n• E9b P1 WBF: (0.188, 0.695), FP=0.600\n• CTRL Strict AND: (0.130, 0.118), FP=0.600",
            fontsize=7.2, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5", alpha=0.95))
    ax.set_xlim(0.910, 0.996)
    ax.set_xlabel("AOS 40-vp LOSO Recall@IoU25 (micro, a64)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("AOS 40-vp Strict AP50", fontsize=10.5, fontweight="bold")
    ax.set_title("Stage 11.12G — AOS Multimodal Recall–Localization Pareto (Filled = FP25 ≤ 0.425)", fontsize=11.6, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fn = "02_aos_40vp_multimodal_pareto_frontier.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: AOS E1-E11 Bar Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(main_rows))
    axes[0].barh(y - 0.25, [r["LOSO_R25_micro"] for r in main_rows], 0.24, label="R25 micro", color="#1D4ED8")
    axes[0].barh(y, [r["LOSO_R50"] for r in main_rows], 0.24, label="R50", color="#0EA5E9")
    axes[0].barh(y + 0.25, [r["AP50"] for r in main_rows], 0.24, label="AP50", color="#059669")
    axes[0].axvline(0.9896, color="#0F172A", ls=":", lw=1.2)
    axes[0].set_yticks(y); axes[0].set_yticklabels([r["short_label"] for r in main_rows], fontsize=7.5); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("AOS 40-vp: R25m, R50 & AP50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=8.0)
    axes[1].barh(y - 0.16, [r["LOSO_FP25"] for r in main_rows], 0.30, label="LOSO FP25/img", color="#EA580C")
    axes[1].barh(y + 0.16, [r["empty_FP"] for r in main_rows], 0.30, label="Empty-Forest FP", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.5, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("AOS 40-vp: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=7.9)
    fig.suptitle("Stage 11.12G — Real AOS Zenodo 4024677 E1–E11 (Strict OOF 6-Fold LOSO)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fn = "03_aos_40vp_e1_to_e11_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: Matched Distillation Isolation Deltas
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), sharey=True)
    yi = np.arange(len(iso_rows))
    axes[0].barh(yi - 0.18, [r["delta_R25_micro"] for r in iso_rows], 0.34, color="#2563EB", label="Δ R25 micro")
    axes[0].barh(yi + 0.18, [r["delta_R50"] for r in iso_rows], 0.34, color="#0EA5E9", label="Δ R50")
    axes[0].axvline(0, color="#0F172A", lw=1.0)
    axes[0].set_yticks(yi); axes[0].set_yticklabels([f"{r['fusion_rule']}\n({r['candidate_id']}−{r['reference_id']})" for r in iso_rows], fontsize=7.3); axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("Paired Δ Recall (Candidate − Reference)", fontweight="bold")
    axes[0].legend(fontsize=8.0)
    axes[1].barh(yi - 0.18, [r["delta_AP50"] for r in iso_rows], 0.34, color="#059669", label="Δ AP50")
    axes[1].barh(yi + 0.18, [r["delta_FP25"] for r in iso_rows], 0.34, color="#EA580C", label="Δ FP25/img")
    axes[1].axvline(0, color="#0F172A", lw=1.0)
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Paired Δ AP50 & Δ FP25/image", fontweight="bold")
    axes[1].legend(fontsize=8.0)
    fig.suptitle("Stage 11.12G — Isolating SAT Distillation & RGB LoRA Under Identical Fusion Rules", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "04_distillation_and_lora_isolation.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: Order 1 vs Order 2 & TP/FP Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))
    ord_ids = ["E3_orig_lora_rescue", "E5_arm3_lora_rescue", "E9c_p1_orig_lora_rescue", "E9a_p1_arm3_lora_rescue", "E10c_p2a_orig_lora_rescue", "E10a_p2a_arm3_lora_rescue", "E11a_e12a_lora_rescue"]
    ord_sub = [by_id[i] for i in ord_ids if i in by_id]
    xo = np.arange(len(ord_sub))
    axes[0].bar(xo - 0.25, [r["LOSO_R25_micro"] for r in ord_sub], 0.24, color="#1D4ED8", label="R25m")
    axes[0].bar(xo, [r["AP50"] for r in ord_sub], 0.24, color="#059669", label="AP50")
    axes[0].bar(xo + 0.25, [r["LOSO_FP25"] for r in ord_sub], 0.24, color="#EA580C", label="FP25")
    axes[0].axhline(0.425, color="#0F172A", ls="--", lw=1.2)
    axes[0].set_xticks(xo); axes[0].set_xticklabels([r["short_label"] for r in ord_sub], rotation=24, ha="right", fontsize=7.3)
    axes[0].set_ylim(0, 1.08); axes[0].grid(axis="y", alpha=0.3); axes[0].set_title("Fusion Order Comparison (P2b vs P1 vs P2a vs E11a)", fontweight="bold")
    axes[0].legend(fontsize=7.8)

    dsub = [r for r in main_rows if r["system_id"] != "E1_orig_vits" and r["system_id"] != "CTRL_strict_and_arm3_lora"]
    yd = np.arange(len(dsub))
    axes[1].barh(yd - 0.18, [r["tp25_gained_vs_E1"] - r["tp25_lost_vs_E1"] for r in dsub], 0.34, color="#059669", label="Net TP25 Δ vs E1")
    axes[1].barh(yd + 0.18, [r["fp_net_delta_vs_E1"] for r in dsub], 0.34, color="#DC2626", label="Net FP25 Δ vs E1")
    axes[1].axvline(0, color="#0F172A", lw=1.0)
    axes[1].set_yticks(yd); axes[1].set_yticklabels([r["short_label"] for r in dsub], fontsize=6.9); axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Net TP25 & FP25 Count Delta vs E1 Orig", fontweight="bold")
    axes[1].legend(fontsize=7.8)
    fig.suptitle("Stage 11.12G — Fusion Order Impact & TP/FP Decomposition vs Frozen E1", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "05_order1_vs_order2_and_tp_fp_decomp.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: Separate Dataset A (Zenodo 6382373 Slice A, 432 integral pairs)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    ya = np.arange(len(slice_a_rows))
    axes[0].barh(ya - 0.25, [r["LOSO_R25_micro"] for r in slice_a_rows], 0.24, label="R25 micro", color="#1D4ED8")
    axes[0].barh(ya, [r["LOSO_R50"] for r in slice_a_rows], 0.24, label="R50", color="#0EA5E9")
    axes[0].barh(ya + 0.25, [r["AP50"] for r in slice_a_rows], 0.24, label="AP50", color="#059669")
    axes[0].set_yticks(ya); axes[0].set_yticklabels([r["short_label"] for r in slice_a_rows], fontsize=8.0); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("Slice A (432 Pairs): R25m, R50 & AP50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.0)
    axes[1].barh(ya - 0.16, [r["LOSO_FP25"] for r in slice_a_rows], 0.30, label="LOSO FP25/img", color="#EA580C")
    axes[1].barh(ya + 0.16, [r["empty_FP"] for r in slice_a_rows], 0.30, label="Empty-Forest FP", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.4, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Slice A: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.9)
    fig.suptitle("Stage 11.12G — Separate Dataset A: Zenodo 6382373 Integral Pairs (Strict OOF 6-Fold LOSO)", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fn = "06_dataset_a_6382373_integral_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 07: Scene Heatmap & Honest Compute Overhead
    hm_ids = ["E1_orig_vits", "E2_arm3_oof", "E3_orig_lora_rescue", "E4_orig_lora_wbf", "E5_arm3_lora_rescue", "E6_arm3_lora_wbf", "E7b_arm3_lora_pre_mv_loc", "E11a_e12a_lora_rescue", "E11b_e12a_lora_wbf"]
    hm_ids = [i for i in hm_ids if i in by_id]
    m_ap = np.zeros((len(hm_ids), len(POS_SCENES)))
    for ri, sid in enumerate(hm_ids):
        for ci, sc in enumerate(POS_SCENES):
            sr = next((x for x in scene_rows if x["system_id"] == sid and x["scene"] == sc), None)
            m_ap[ri, ci] = float(sr["AP50"]) if sr else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.2, 1.0]})
    im = axes[0].imshow(m_ap, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(np.arange(6)); axes[0].set_xticklabels(POS_SCENES)
    axes[0].set_yticks(np.arange(len(hm_ids))); axes[0].set_yticklabels([by_id[s]["short_label"] for s in hm_ids], fontsize=7.6)
    for ri in range(m_ap.shape[0]):
        for ci in range(6):
            v = m_ap[ri, ci]; axes[0].text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=7.1, color="white" if v > 0.55 else "#0F172A")
    axes[0].set_title("AOS 40-vp Strict AP50 by Scene (O1–O6)", fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.02)

    yc = np.arange(len(compute_rows))
    axes[1].barh(yc, [r["per_view_ms_mps"] for r in compute_rows], color="#059669", height=0.56)
    for i, r in enumerate(compute_rows):
        axes[1].text(r["per_view_ms_mps"] + 0.8, i, f"{r['per_view_ms_mps']:.1f} ms (+{r['overhead_vs_E1_pct']:.0f}%)", va="center", fontsize=7.3)
    axes[1].set_yticks(yc); axes[1].set_yticklabels([r["pipeline_profile"].split(":")[0] for r in compute_rows], fontsize=7.8); axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(r["per_view_ms_mps"] for r in compute_rows) * 1.38)
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Honest Per-View Compute Cost (M4 MPS FP32)", fontweight="bold")
    fig.suptitle("Stage 11.12G — Per-Scene Localization Heatmap & Multimodal Compute Overhead", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "07_aos_40vp_scene_heatmap_and_compute.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 08: Qualitative Multimodal Gallery (O1, O5, O6, F8)
    fig, axes = plt.subplots(len(gal_items), 4, figsize=(14.8, 3.6 * len(gal_items)))
    for ri, it in enumerate(gal_items):
        axes[ri, 0].imshow(it["rgb"]); axes[ri, 0].set_title(f"{it['scene']}: Matched RGB Integral", fontsize=8.4, fontweight="bold")
        axes[ri, 1].imshow(it["po"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("Orig ViT-S Th Prob", fontsize=8.4, fontweight="bold")
        axes[ri, 2].imshow(it["pd"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("Arm 3 OOF Th Prob", fontsize=8.4, fontweight="bold")
        axes[ri, 3].imshow(it["img"], cmap="gray")
        _dbox(axes[ri, 3], it["gt"], "#22C55E", 1.8)
        _dbox(axes[ri, 3], it["b_e3"], "#EF4444", 1.2, "--")
        _dbox(axes[ri, 3], it["b_e11a"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT R--=E3({len(it['b_e3'])}) Y=E11a({len(it['b_e11a'])})", fontsize=8.3, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12G — AOS Multimodal Gallery (GT vs E3 MR-28 vs E11a E12a+LoRA)", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_aos_multimodal_prediction_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)
    return saved


def _build_cumulative_workbook(wb_in: Path, wb_out: Path, sheets: list[tuple[str, Sequence[Mapping[str, Any]]]]) -> tuple[int, str]:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    wb_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wb_in, wb_out)
    wb = load_workbook(wb_out)
    hdr_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    for name, rows in sheets:
        ws = wb.create_sheet(title=name[:31])
        if not rows:
            ws.append(["(empty)"])
            continue
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    cols.append(k)
                    seen.add(k)
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            ws.cell(row=1, column=ci).fill = hdr_fill
            ws.cell(row=1, column=ci).font = hdr_font
        for r in rows:
            ws.append([r.get(c, "") for c in cols])
    wb.save(wb_out)
    n = len(wb.sheetnames)
    wb.close()
    return n, sha256_file(wb_out)


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12g_sat_rgb_lora_fusion.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--local-files-only", action="store_true", default=True)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    art_root = Path(args.artifact_root)
    device = select_device(args.device)

    out_dir = art_root / "outputs/stage11_12g_sat_rgb_lora_fusion"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12g"
    for d in (out_dir, cache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/8] Verifying 16 preserved workbooks, bibs (225/237), 9 fixed checkpoints & strict OOF mapping...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    oof_assign = {s: s for s in POSITIVE_AOS_SCENES}
    verify_oof_fold_assignment(oof_assign)
    orig_sha = sha256_file(art_root / ck["vits16_orig_ckpt_rel"])
    lora_sha = sha256_file(art_root / ck["rgb_lora_full_mvr_rel"])
    frz_sha = sha256_file(art_root / ck["rgb_frozen_full_mvr_rel"])
    assert orig_sha == ck["vits16_orig_ckpt_sha256"]
    assert lora_sha == ck["rgb_lora_full_mvr_sha256"]
    assert frz_sha == ck["rgb_frozen_full_mvr_sha256"]
    arm3_shas: dict[str, str] = {}
    for sc in POSITIVE_AOS_SCENES:
        g = sha256_file(art_root / ck["arm3_oof_ckpts_rel"][sc])
        assert g == ck["arm3_oof_ckpts_sha256"][sc]
        arm3_shas[sc] = g

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12g_sat_rgb_lora_fusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12g",
            tags=("publication", "stage-11-12g", "arm3", "rgb-lora-fcos", "multimodal", "loso"),
        ),
        config={
            "stage": "11.12G", "device": str(device), "retraining_executed": False,
            "frozen_winner_changed": False, "protected_test_accessed": False,
            "oof_assignment_verified": True, "fp_budget": cfg["fusion_params"]["fp_budget"],
        },
        job_type="multimodal_fusion_eval",
    )

    try:
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context

        fp = cfg["fusion_params"]
        fp_b = float(fp["fp_budget"])
        ca = cfg["caches"]

        print("[1/8] Loading AOS 40-vp thermal FP32 caches & MR-28 RGB LoRA/Frozen FCOS predictions...", flush=True)
        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12g_split_allowed(str(v["split"]), str(v["scene"]))
        src_keys = sorted(th_frame_u8.keys())

        with np.load(art_root / ca["vits_aos_rel"], allow_pickle=False) as z:
            o_keys = [str(k) for k in z["keys"].tolist()]
            o_probs = z["probs"].astype(np.float32)
        o_map = {k[len("src::"):]: o_probs[i] for i, k in enumerate(o_keys) if k.startswith("src::")}
        p_orig_aos = np.stack([o_map[k] for k in src_keys], axis=0).astype(np.float32)

        with np.load(art_root / ca["arm3_aos_oof_rel"], allow_pickle=False) as z:
            d_keys = [str(k) for k in z["keys"].tolist()]
            p_arm3_aos = z["probs"].astype(np.float32)
        assert d_keys == src_keys, "Arm 3 AOS OOF cache key mismatch!"

        th_align = verify_pair_alignment_record("Orig_vs_Arm3OOF", "AOS_1594_src", p_orig_aos, src_keys, p_arm3_aos, src_keys)

        mr28_cache = art_root / ca["mr28_cache_dir_rel"]
        rgb_src_fcos: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_int_fcos: dict[str, dict[str, list[dict[str, Any]]]] = {}
        rgb_ms_info: dict[str, float] = {}
        unique_rgb_fks = sorted({f"{v['scene']}:{int(fi):04d}" for v in vp_list for fi in v["view_indices"]})
        for mid in ("rgb_lora_full_mvr", "rgb_frozen_full_mvr"):
            ds = json.loads((mr28_cache / f"rgb_564_{mid}.json").read_text(encoding="utf-8"))
            di = json.loads((mr28_cache / f"rgb_int40_{mid}.json").read_text(encoding="utf-8"))
            rgb_ms_info[mid] = float(ds.get("runtime", {}).get("ms_per_image", ds.get("ms_per_image", 35.0)))
            pm_s = ds["predictions"] if "predictions" in ds else ds
            pm_i = di["predictions"] if "predictions" in di else di
            rgb_src_fcos[mid] = {fk: sorted(pm_s.get(fk, []), key=lambda d: float(d["confidence"]), reverse=True) for fk in unique_rgb_fks}
            rgb_int_fcos[mid] = {str(v["vp_id"]): sorted(pm_i.get(str(v["vp_id"]), []), key=lambda d: float(d["confidence"]), reverse=True) for v in vp_list}

        # Load Slice A (Zenodo 6382373, 432 paired integral images)
        ii_root = art_root / cfg["datasets"]["aos_integral_rel"]
        m18_dir = art_root / ca["mr18a_dir_rel"]
        mrows = [r for r in _read_csv(m18_dir / "manifest.csv") if r.get("in_slice_a") in ("True", "true", "1")]
        da_ids: list[str] = []
        da_meta: dict[str, dict[str, Any]] = {}
        da_gts: dict[str, list[EvaluationGroundTruth]] = {}
        da_th_imgs: list[np.ndarray] = []
        da_parity = 0
        for r in mrows:
            sp, sc, fn, iid = str(r["split"]), str(r["scene"]), str(r["filename"]), str(r["image_id"])
            assert_stage11_12g_split_allowed(sp, sc)
            rp = ii_root / "SARAOS" / "AOS" / sp / sc / fn
            tp = ii_root / "SARAOS_thermal" / "AOS" / sp / sc / fn
            rl = rp.with_suffix(".txt").read_text(encoding="utf-8").strip()
            tl = tp.with_suffix(".txt").read_text(encoding="utf-8").strip()
            if rl == tl:
                da_parity += 1
            gts: list[EvaluationGroundTruth] = []
            for gi, ln in enumerate(tl.splitlines(), start=1):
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
            with Image.open(tp) as im:
                g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            da_th_imgs.append(np.stack([g, g, g], axis=0))
        da_th_arr = np.stack(da_th_imgs, axis=0)

        print("[2/8] Auditing RGB-thermal registration, pairing & running strict-OOF Arm 3 on Slice A...", flush=True)
        reg_rows = verify_multimodal_registration_audit(
            vp_list=vp_list, rgb_src_keys=unique_rgb_fks, th_src_keys=src_keys,
            rgb_int_keys=list(rgb_int_fcos["rgb_lora_full_mvr"].keys()),
            slice_a_ids=da_ids, slice_a_label_parity_count=da_parity, thermal_align_record=th_align,
        )

        # Infer/cache strict-OOF Arm 3 on Zenodo 6382373 Slice A (432 thermal integrals)
        da_arm3_cache = cache_dir / "arm3_dsA432_oof_fp32.npz"
        if da_arm3_cache.is_file():
            with np.load(da_arm3_cache, allow_pickle=False) as z:
                assert [str(k) for k in z["keys"].tolist()] == da_ids
                p_arm3_da = z["probs"].astype(np.float32)
        else:
            from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec
            model_d, _ = build_dino_unet_from_spec("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
            model_d.to(device).eval()
            p_arm3_da = np.empty((len(da_ids), 256, 320), dtype=np.float32)
            rep_f = str(ck["representative_empty_fold"])
            # Extract shared ViT-S semantic grids once, then decode with strict fold_s!
            grids_da = np.empty((len(da_ids), 4, 384, 16, 20), dtype=np.float32)
            with torch.inference_mode():
                for i0 in range(0, len(da_ids), 16):
                    xb = torch.from_numpy(da_th_arr[i0 : i0 + 16]).to(device=device, dtype=torch.float32)
                    gs = model_d.extract_semantic_grids(xb)
                    for li, g_t in enumerate(gs):
                        grids_da[i0 : i0 + len(xb), li] = g_t.cpu().numpy().astype(np.float32)
            for sc in POSITIVE_AOS_SCENES + ("F8", "F10"):
                use_f = oof_assign[sc] if sc in oof_assign else rep_f
                pl = torch.load(art_root / ck["arm3_oof_ckpts_rel"][use_f], map_location="cpu", weights_only=False)
                model_d.load_trainable_state_dict(pl["trainable_state"] if "trainable_state" in pl else pl)
                idxs = [i for i, iid in enumerate(da_ids) if da_meta[iid]["scene"] == sc]
                if not idxs:
                    continue
                with torch.inference_mode():
                    for i0 in range(0, len(idxs), 16):
                        sub_i = idxs[i0 : i0 + 16]
                        xb = torch.from_numpy(da_th_arr[sub_i]).to(device=device, dtype=torch.float32)
                        gb = torch.from_numpy(grids_da[sub_i]).to(device=device, dtype=torch.float32)
                        lg = model_d.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
                        ps = torch.sigmoid(lg)[:, 0].cpu().numpy().astype(np.float32)
                        for k_l, g_i in enumerate(sub_i):
                            p_arm3_da[g_i] = ps[k_l]
            np.savez_compressed(da_arm3_cache, keys=np.array(da_ids), probs=p_arm3_da)
            del model_d
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

        # [3/8] Run E1-E11 on Zenodo 4024677 (40 non-TEST vps, strict OOF LOSO)
        print("[3/8] Running E1-E11 & matched controls on Zenodo 4024677 (40 non-TEST vps)...", flush=True)
        aos_sz = {k: (512, 512) for k in src_keys}
        src_po_d = {k: p_orig_aos[i] for i, k in enumerate(src_keys)}
        src_pd_d = {k: p_arm3_aos[i] for i, k in enumerate(src_keys)}
        th_orig_src = extract_dets_from_prob_dict(src_po_d, aos_sz, mask_threshold=float(fp["th_mask_thr"]), min_area=int(fp["th_min_area"]), score_agg=str(fp["th_score_agg"]))
        th_arm3_src = extract_dets_from_prob_dict(src_pd_d, aos_sz, mask_threshold=float(fp["th_mask_thr"]), min_area=int(fp["th_min_area"]), score_agg=str(fp["th_score_agg"]))

        mv_orig = _build_mv_preds(vp_list, K, th_orig_src, conf_floor=float(fp["th_conf_floor"]), rescue_thr=float(fp["th_rescue_thr"]))
        mv_arm3 = _build_mv_preds(vp_list, K, th_arm3_src, conf_floor=float(fp["th_conf_floor"]), rescue_thr=float(fp["th_rescue_thr"]))
        mv_lora = _build_mv_preds(vp_list, K, rgb_src_fcos["rgb_lora_full_mvr"], conf_floor=float(fp["rgb_conf_floor"]), rescue_thr=float(fp["rgb_rescue_thr"]))
        mv_frz = _build_mv_preds(vp_list, K, rgb_src_fcos["rgb_frozen_full_mvr"], conf_floor=float(fp["rgb_conf_floor"]), rescue_thr=float(fp["rgb_rescue_thr"]))
        mv_lora_d = {k: _preds_to_dicts(v) for k, v in mv_lora.items()}
        mv_frz_d = {k: _preds_to_dicts(v) for k, v in mv_frz.items()}

        # Stage 11.12F E12a thermal pair (Orig candidates + Arm 3 refined boxes)
        mv_orig_d = {k: _preds_to_dicts(v) for k, v in mv_orig.items()}
        mv_arm3_d = {k: _preds_to_dicts(v) for k, v in mv_arm3.items()}
        mv_e12a: dict[str, list[EvaluationPrediction]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            dd, _ = fuse_recall_preserving_loc_refine(
                mv_orig_d[vid], mv_arm3_d[vid],
                w_orig=float(fp["e11_e12a_w_orig"]), iou_match=float(fp["e11_e12a_iou_match"]),
                center_tol_px=float(fp["center_tol_px"]), min_dist_conf=float(fp["e11_e12a_min_dist_conf"]),
                min_area_ratio=float(fp["e11_e12a_area_ratio_bounds"][0]), max_area_ratio=float(fp["e11_e12a_area_ratio_bounds"][1]),
                max_shift_frac=float(fp["e11_e12a_max_shift_frac"]), img_size_wh=(512, 512),
            )
            mv_e12a[vid] = _dicts_to_preds(vid, dd)

        # Unimodal baselines table
        uni_rows: list[dict[str, Any]] = []
        for uid, lbl, mod, pm in [
            ("U_th_orig_mv", "Th: Orig ViT-S 16C.7 [MV-16]", "Thermal", mv_orig),
            ("U_th_arm3_mv", "Th: SAT-Dist Arm 3 OOF [MV-16]", "Thermal", mv_arm3),
            ("U_th_e12a_mv", "Th: 11.12F E12a Dual [MV-16]", "Thermal", mv_e12a),
            ("U_rgb_lora_mv", "RGB: LoRA FCOS [MV-16]", "RGB", mv_lora),
            ("U_rgb_lora_int40", "RGB: LoRA FCOS [Int-16]", "RGB", {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), rgb_int_fcos["rgb_lora_full_mvr"][str(v["vp_id"])]) for v in vp_list}),
            ("U_rgb_frz_mv", "RGB: Frozen FCOS [MV-16]", "RGB", mv_frz),
            ("U_rgb_frz_int40", "RGB: Frozen FCOS [Int-16]", "RGB", {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), rgb_int_fcos["rgb_frozen_full_mvr"][str(v["vp_id"])]) for v in vp_list}),
        ]:
            evu = evaluate_40vp_dual_loso(vp_list, pm, fp_budget=fp_b)
            uni_rows.append({"baseline_id": uid, "short_label": lbl, "modality": mod, "LOSO_R25_micro": evu["LOSO_R25_micro"], "LOSO_R25_macro": evu["LOSO_R25_macro"], "LOSO_R50": evu["LOSO_R50"], "LOSO_FP25": evu["LOSO_FP25"], "empty_FP": evu["empty_FP"], "FROC25_0425": evu["FROC25_0425"], "AP50": evu["AP50"]})

        # Verify E1 baseline first
        ev_E1 = evaluate_40vp_dual_loso(vp_list, mv_orig, fp_budget=fp_b)
        ev_E1 = evaluate_40vp_dual_loso(vp_list, mv_orig, baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)
        assert abs(ev_E1["LOSO_R25_micro"] - 0.9844) < 0.002 and abs(ev_E1["AP50"] - 0.3143) < 0.003

        rgb_lora_int = rgb_int_fcos["rgb_lora_full_mvr"]
        rgb_frz_int = rgb_int_fcos["rgb_frozen_full_mvr"]
        rgb_lora_src = rgb_src_fcos["rgb_lora_full_mvr"]
        rgb_frz_src = rgb_src_fcos["rgb_frozen_full_mvr"]
        ev_rgb_op = evaluate_40vp_dual_loso(vp_list, {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), rgb_lora_int[str(v["vp_id"])]) for v in vp_list}, fp_budget=fp_b)["op_preds"]

        main_rows: list[dict[str, Any]] = []
        eval_by_id: dict[str, dict[str, Any]] = {}
        decomp_rows: list[dict[str, Any]] = []
        scene_rows: list[dict[str, Any]] = []

        def _reg(sid: str, lbl: str, grp: str, order: str, pm: Mapping[str, Sequence[EvaluationPrediction]]) -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(vp_list, pm, baseline_op_preds=ev_E1["op_preds"], rgb_op_preds=ev_rgb_op, fp_budget=fp_b)
            eval_by_id[sid] = ev
            all_vps_s = [str(v["vp_id"]) for v in vp_list]
            flat_gt = [g for v in vp_list for g in v["gts"]]
            su = evaluate_sar_detection_suite(flat_gt, [p for vid in all_vps_s for p in pm.get(vid, [])], all_vps_s, confidence_threshold=0.99, fp_budgets=(fp_b,))
            main_rows.append({
                "system_id": sid, "short_label": lbl, "system_group": grp, "fusion_order": order,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "LOSO_R50": ev["LOSO_R50"], "LOSO_R75": round(float(su["operating_by_iou"]["iou75"]["recall"]), 4),
                "LOSO_P25_micro": ev["LOSO_P25_micro"], "LOSO_F1_25": ev["LOSO_F1_25"],
                "LOSO_FP25": ev["LOSO_FP25"], "fp_budget_ok": ev["fp_budget_ok"],
                "empty_FP": ev["empty_FP"], "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"],
                "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "mean_matched_iou25": ev["mean_matched_iou25"], "ctr_err_px": ev["ctr_err_px"],
                "tp25_gained_vs_E1": ev["decomp"]["tp_rescued_vs_A"],
                "tp25_lost_vs_E1": ev["decomp"]["th_lost_vs_A"],
                "fp_net_delta_vs_E1": ev["decomp"]["fp_net_delta"],
            })
            decomp_rows.append({"system_id": sid, "short_label": lbl, **ev["decomp"]})
            for sc in POS_SCENES:
                scene_rows.append({"system_id": sid, "short_label": lbl, "scene": sc, **ev["per_scene"][sc]})
            return ev

        # E1 & E2: Thermal-only baselines
        _reg("E1_orig_vits", "E1: Orig ViT-S MR-25", "E1_E2_thermal", "thermal_only", mv_orig)
        _reg("E2_arm3_oof", "E2: Arm 3 OOF MR-25", "E1_E2_thermal", "thermal_only", mv_arm3)

        # E3 & E4: Existing MR-28 references (Orig + RGB LoRA)
        ev_E3 = _reg("E3_orig_lora_rescue", "E3: Orig+LoRA [P2b Rescue]", "E3_E4_MR28", "MV->MM_P2b",
                     _build_pipeline2_mv_then_mm(vp_list, mv_orig, rgb_lora_int, variant="F_th_primary_rgb_rescue", fp=fp))
        ev_E4 = _reg("E4_orig_lora_wbf", "E4: Orig+LoRA [P2b WBF]", "E3_E4_MR28", "MV->MM_P2b",
                     _build_pipeline2_mv_then_mm(vp_list, mv_orig, rgb_lora_int, variant="E_wbf_align_tol", fp=fp))
        assert abs(ev_E3["LOSO_R25_micro"] - 0.9896) < 0.003 and abs(ev_E3["AP50"] - 0.5558) < 0.005, ev_E3
        assert abs(ev_E4["LOSO_R25_micro"] - 0.9896) < 0.003 and abs(ev_E4["AP50"] - 0.5847) < 0.005, ev_E4
        print(f"  [VERIFIED E1-E4] E3 R25m={ev_E3['LOSO_R25_micro']:.4f}/AP50={ev_E3['AP50']:.4f}/FP={ev_E3['LOSO_FP25']:.4f} | E4 AP50={ev_E4['AP50']:.4f}/FP={ev_E4['LOSO_FP25']:.4f}", flush=True)

        # E5 & E6: Distilled Arm 3 + RGB LoRA (identical rules to E3/E4)
        _reg("E5_arm3_lora_rescue", "E5: Arm3+LoRA [P2b Rescue]", "E5_E7_dist_lora", "MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_lora_int, variant="F_th_primary_rgb_rescue", fp=fp))
        _reg("E6_arm3_lora_wbf", "E6: Arm3+LoRA [P2b WBF]", "E5_E7_dist_lora", "MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_lora_int, variant="E_wbf_align_tol", fp=fp))

        # E7: Distilled + RGB localization refinement (post-MV P2b & pre-MV P1) + Orig pre-MV ref
        _reg("E7a_arm3_lora_postmv_loc", "E7a: Arm3+LoRA [P2b LocRef]", "E5_E7_dist_lora", "MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_lora_int, variant="th_conf_unchanged_rgb_loc_refine", fp=fp))
        _reg("E7b_arm3_lora_pre_mv_loc", "E7b: Arm3+LoRA [P1 Pre-MV Loc]", "E5_E7_dist_lora", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_arm3_src, rgb_lora_src, variant="th_conf_unchanged_rgb_loc_refine", fp=fp))
        _reg("E7ref_orig_lora_pre_mv_loc", "E7ref: Orig+LoRA [P1 Pre-MV]", "E3_E4_MR28", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_orig_src, rgb_lora_src, variant="th_conf_unchanged_rgb_loc_refine", fp=fp))

        # E8: Distilled + RGB Frozen FCOS (matched secondary control)
        _reg("E8a_arm3_frozen_rescue", "E8a: Arm3+Frozen [P2b Rescue]", "E8_dist_frozen", "MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_frz_int, variant="F_th_primary_rgb_rescue", fp=fp))
        _reg("E8b_arm3_frozen_wbf", "E8b: Arm3+Frozen [P2b WBF]", "E8_dist_frozen", "MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_frz_int, variant="E_wbf_align_tol", fp=fp))
        _reg("E8c_arm3_frozen_pre_mv_loc", "E8c: Arm3+Frozen [P1 LocRef]", "E8_dist_frozen", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_arm3_src, rgb_frz_src, variant="th_conf_unchanged_rgb_loc_refine", fp=fp))

        # E9: Order 1 Per-view multimodal fusion -> geometric consensus
        _reg("E9a_p1_arm3_lora_rescue", "E9a [P1 F→MV]: Arm3+LoRA R", "E9_order1", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_arm3_src, rgb_lora_src, variant="F_th_primary_rgb_rescue", fp=fp))
        _reg("E9b_p1_arm3_lora_wbf", "E9b [P1 F→MV]: Arm3+LoRA WBF", "E9_order1", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_arm3_src, rgb_lora_src, variant="E_wbf_align_tol", fp=fp))
        _reg("E9c_p1_orig_lora_rescue", "E9c [P1 F→MV]: Orig+LoRA R", "E9_order1", "MM->MV_P1",
             _build_pipeline1_mm_then_mv(vp_list, K, th_orig_src, rgb_lora_src, variant="F_th_primary_rgb_rescue", fp=fp))

        # E10: Order 2 Independent geometric consensus -> multimodal fusion (P2a MV-RGB)
        _reg("E10a_p2a_arm3_lora_rescue", "E10a [P2a MV→F]: Arm3+LoRA R", "E10_order2_p2a", "MV->MM_P2a",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, mv_lora_d, variant="F_th_primary_rgb_rescue", fp=fp))
        _reg("E10b_p2a_arm3_lora_wbf", "E10b [P2a MV→F]: Arm3+LoRA WBF", "E10_order2_p2a", "MV->MM_P2a",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, mv_lora_d, variant="E_wbf_align_tol", fp=fp))
        _reg("E10c_p2a_orig_lora_rescue", "E10c [P2a MV→F]: Orig+LoRA R", "E10_order2_p2a", "MV->MM_P2a",
             _build_pipeline2_mv_then_mm(vp_list, mv_orig, mv_lora_d, variant="F_th_primary_rgb_rescue", fp=fp))

        # E11: Stage 11.12F E12a (Orig recall-preserving + Arm 3 locref) + RGB!
        _reg("E11a_e12a_lora_rescue", "E11a: E12a+LoRA [P2b Rescue]", "E11_tri_branch", "Tri_MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_e12a, rgb_lora_int, variant="F_th_primary_rgb_rescue", fp=fp))
        _reg("E11b_e12a_lora_wbf", "E11b: E12a+LoRA [P2b WBF]", "E11_tri_branch", "Tri_MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_e12a, rgb_lora_int, variant="E_wbf_align_tol", fp=fp))
        _reg("E11c_e12a_lora_locref", "E11c: E12a+LoRA [P2b LocRef]", "E11_tri_branch", "Tri_MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_e12a, rgb_lora_int, variant="th_conf_unchanged_rgb_loc_refine", fp=fp))
        _reg("E11d_e12a_frozen_rescue", "E11d: E12a+Frozen [P2b R]", "E11_tri_branch", "Tri_MV->MM_P2b",
             _build_pipeline2_mv_then_mm(vp_list, mv_e12a, rgb_frz_int, variant="F_th_primary_rgb_rescue", fp=fp))

        # Diagnostic strict-AND control only
        _reg("CTRL_strict_and_arm3_lora", "CTRL: Strict AND (Arm3∧LoRA)", "CTRL", "CTRL_only",
             _build_pipeline2_mv_then_mm(vp_list, mv_arm3, rgb_lora_int, variant="strict_and_agree", fp=fp))

        # Matched Distillation Isolation Table
        iso_rows = compute_matched_distillation_deltas(eval_by_id, [
            ("Distill_vs_Orig", "Thermal only (MR-25)", "E2_arm3_oof", "E1_orig_vits"),
            ("Distill_vs_Orig", "P2b RGB LoRA Rescue", "E5_arm3_lora_rescue", "E3_orig_lora_rescue"),
            ("Distill_vs_Orig", "P2b RGB LoRA WBF", "E6_arm3_lora_wbf", "E4_orig_lora_wbf"),
            ("Distill_vs_Orig", "P1 Pre-MV LoRA LocRef", "E7b_arm3_lora_pre_mv_loc", "E7ref_orig_lora_pre_mv_loc"),
            ("Distill_vs_Orig", "P1 Pre-MV LoRA Rescue", "E9a_p1_arm3_lora_rescue", "E9c_p1_orig_lora_rescue"),
            ("Distill_vs_Orig", "P2a MV-RGB LoRA Rescue", "E10a_p2a_arm3_lora_rescue", "E10c_p2a_orig_lora_rescue"),
            ("E11_vs_MR28", "E11a E12a+LoRA vs E3", "E11a_e12a_lora_rescue", "E3_orig_lora_rescue"),
            ("E11_vs_Arm3", "E11a E12a+LoRA vs E5", "E11a_e12a_lora_rescue", "E5_arm3_lora_rescue"),
            ("LoRA_vs_Frozen", "Arm3+LoRA vs Frozen (R)", "E5_arm3_lora_rescue", "E8a_arm3_frozen_rescue"),
            ("LoRA_vs_Frozen", "Arm3+LoRA vs Frozen (WBF)", "E6_arm3_lora_wbf", "E8b_arm3_frozen_wbf"),
            ("LoRA_vs_Frozen", "E12a+LoRA vs Frozen (R)", "E11a_e12a_lora_rescue", "E11d_e12a_frozen_rescue"),
        ])

        # [4/8] Separate Dataset A (Zenodo 6382373 Slice A — 432 paired integral images)
        print("[4/8] Running separate Dataset A (Zenodo 6382373 Slice A, 432 pairs) evaluation...", flush=True)
        da_th_raw = json.loads((m18_dir / "predictions/dino_unet_pseudo_mask_p16c7_predictions.json").read_text(encoding="utf-8"))
        da_set = set(da_ids)
        da_orig_d: dict[str, list[dict[str, Any]]] = {k: [] for k in da_ids}
        for r in da_th_raw:
            iid = str(r["image_id"])
            if iid in da_set:
                x, y, w, h = [float(v) for v in r["bbox"]]
                da_orig_d[iid].append({"box": [x, y, x + w, y + h], "confidence": float(r["score"])})
        for k in da_orig_d:
            da_orig_d[k].sort(key=lambda d: d["confidence"], reverse=True)

        da_arm3_d = extract_dets_from_prob_dict(
            {da_ids[i]: p_arm3_da[i] for i in range(len(da_ids))}, {k: (512, 512) for k in da_ids},
            mask_threshold=float(fp["th_mask_thr"]), min_area=int(fp["th_min_area"]), score_agg=str(fp["th_score_agg"]),
        )
        mr07_cache = art_root / ca["mr07_cache_dir_rel"]
        da_lora_r = json.loads((mr07_cache / "dsA_rgb_lora_full_mvr.json").read_text(encoding="utf-8"))
        da_lora_p = da_lora_r["predictions"] if "predictions" in da_lora_r else da_lora_r
        da_frz_r = json.loads((mr07_cache / "dsA_rgb_frozen_full_mvr.json").read_text(encoding="utf-8"))
        da_frz_p = da_frz_r["predictions"] if "predictions" in da_frz_r else da_frz_r

        da_e12a_d: dict[str, list[dict[str, Any]]] = {}
        for iid in da_ids:
            da_e12a_d[iid], _ = fuse_recall_preserving_loc_refine(
                da_orig_d[iid], da_arm3_d[iid],
                w_orig=0.0, iou_match=0.25, center_tol_px=18.0, min_dist_conf=0.50, img_size_wh=(512, 512),
            )

        slice_a_rows: list[dict[str, Any]] = []
        for aid, lbl, t_map, r_map, fmode in [
            ("dsA_E1_orig", "E1: Orig Th 16C.7", da_orig_d, None, "thermal_only"),
            ("dsA_E2_arm3", "E2: Arm 3 OOF Th", da_arm3_d, None, "thermal_only"),
            ("dsA_E12a_dual", "E12a: Orig+Arm3 Rec-Pres", da_e12a_d, None, "thermal_only"),
            ("dsA_E3_orig_lora_r", "E3: Orig+LoRA [Rescue]", da_orig_d, da_lora_p, "F_th_primary_rgb_rescue"),
            ("dsA_E4_orig_lora_w", "E4: Orig+LoRA [WBF]", da_orig_d, da_lora_p, "E_wbf_align_tol"),
            ("dsA_E5_arm3_lora_r", "E5: Arm3+LoRA [Rescue]", da_arm3_d, da_lora_p, "F_th_primary_rgb_rescue"),
            ("dsA_E6_arm3_lora_w", "E6: Arm3+LoRA [WBF]", da_arm3_d, da_lora_p, "E_wbf_align_tol"),
            ("dsA_E8_arm3_frz_r", "E8: Arm3+Frozen [Rescue]", da_arm3_d, da_frz_p, "F_th_primary_rgb_rescue"),
            ("dsA_E11a_e12a_lora_r", "E11a: E12a+LoRA [Rescue]", da_e12a_d, da_lora_p, "F_th_primary_rgb_rescue"),
            ("dsA_E11b_e12a_lora_w", "E11b: E12a+LoRA [WBF]", da_e12a_d, da_lora_p, "E_wbf_align_tol"),
            ("dsA_CTRL_strict_and", "CTRL: Strict AND (Arm3∧LoRA)", da_arm3_d, da_lora_p, "C_agree_iou_strict"),
        ]:
            pm: dict[str, list[EvaluationPrediction]] = {}
            for iid in da_ids:
                if fmode == "thermal_only":
                    fused = t_map[iid]
                else:
                    fused = fuse_multimodal_frame(
                        t_map[iid], list(r_map.get(iid, [])), fmode,
                        w_th=float(fp["w_th"]), iou_match=float(fp["iou_match"]),
                        center_tol_px=float(fp["center_tol_px"]), rgb_rescue_floor=float(fp["rgb_rescue_floor"]),
                    )
                pm[iid] = _dicts_to_preds(iid, fused)
            slice_a_rows.append({"system_id": aid, "short_label": lbl, "mode": fmode, **_eval_slice_a_6fold_loso(da_ids, da_meta, da_gts, pm, fp_budget=fp_b)})

        # [5/8] Statistical Validation (B=5,000 bootstrap + exact sign-flip + Holm-Bonferroni)
        print("[5/8] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        stat_rows = compute_stage11_12a_holm_contrasts(
            eval_by_id,
            [
                ("vs_E1", "E2 Arm3 - E1", "E2_arm3_oof", "E1_orig_vits"),
                ("vs_E1", "E3 MR28 Rescue - E1", "E3_orig_lora_rescue", "E1_orig_vits"),
                ("vs_E1", "E5 Arm3+LoRA R - E1", "E5_arm3_lora_rescue", "E1_orig_vits"),
                ("vs_E1", "E6 Arm3+LoRA WBF - E1", "E6_arm3_lora_wbf", "E1_orig_vits"),
                ("vs_E1", "E11a E12a+LoRA R - E1", "E11a_e12a_lora_rescue", "E1_orig_vits"),
                ("vs_E1", "E11b E12a+LoRA WBF - E1", "E11b_e12a_lora_wbf", "E1_orig_vits"),
                ("vs_E2", "E5 Arm3+LoRA R - E2", "E5_arm3_lora_rescue", "E2_arm3_oof"),
                ("vs_E2", "E6 Arm3+LoRA WBF - E2", "E6_arm3_lora_wbf", "E2_arm3_oof"),
                ("vs_E2", "E11a E12a+LoRA R - E2", "E11a_e12a_lora_rescue", "E2_arm3_oof"),
                ("vs_E3_MR28", "E5 Arm3+LoRA R - E3 MR28", "E5_arm3_lora_rescue", "E3_orig_lora_rescue"),
                ("vs_E3_MR28", "E6 Arm3+LoRA WBF - E4 MR28", "E6_arm3_lora_wbf", "E4_orig_lora_wbf"),
                ("vs_E3_MR28", "E11a E12a+LoRA R - E3 MR28", "E11a_e12a_lora_rescue", "E3_orig_lora_rescue"),
                ("vs_E3_MR28", "E11b E12a+LoRA WBF - E4 MR28", "E11b_e12a_lora_wbf", "E4_orig_lora_wbf"),
                ("distill_matched", "E7b Arm3 Pre-MV - E7ref Orig", "E7b_arm3_lora_pre_mv_loc", "E7ref_orig_lora_pre_mv_loc"),
                ("distill_matched", "E9a P1 Arm3 - E9c P1 Orig", "E9a_p1_arm3_lora_rescue", "E9c_p1_orig_lora_rescue"),
                ("distill_matched", "E10a P2a Arm3 - E10c P2a Orig", "E10a_p2a_arm3_lora_rescue", "E10c_p2a_orig_lora_rescue"),
                ("lora_vs_frozen", "E5 LoRA - E8a Frozen (R)", "E5_arm3_lora_rescue", "E8a_arm3_frozen_rescue"),
                ("lora_vs_frozen", "E11a LoRA - E11d Frozen (R)", "E11a_e12a_lora_rescue", "E11d_e12a_frozen_rescue"),
                ("vs_E1", "CTRL Strict AND - E1", "CTRL_strict_and_arm3_lora", "E1_orig_vits"),
            ],
            n_resamples=int(cfg["statistics"]["bootstrap_resamples"]),
            seed=int(cfg["statistics"]["seed"]),
        )
        for sr in stat_rows:
            sr["evidence_note"] = "exploratory_repeated_dev_split"

        cm = cfg["compute_ref_ms"]
        compute_rows = build_multimodal_compute_summary(
            single_th_ms=float(cm["single_th_ms"]),
            shared_dual_th_ms=float(cm["shared_dual_th_ms"]),
            indep_dual_th_ms=float(cm["indep_dual_th_ms"]),
            rgb_lora_ms=float(rgb_ms_info["rgb_lora_full_mvr"]),
            rgb_frozen_ms=float(rgb_ms_info["rgb_frozen_full_mvr"]),
        )

        # Pareto flags on AOS within budget
        for r in main_rows:
            if not r["fp_budget_ok"]:
                r["pareto_R25_vs_AP50"] = False
            else:
                r["pareto_R25_vs_AP50"] = not any(
                    o["fp_budget_ok"] and o["system_id"] != r["system_id"]
                    and o["LOSO_R25_micro"] >= r["LOSO_R25_micro"] and o["AP50"] >= r["AP50"]
                    and (o["LOSO_R25_micro"] > r["LOSO_R25_micro"] or o["AP50"] > r["AP50"])
                    for o in main_rows
                )

        # [6/8] Export 9 CSVs + 8 PNG figures
        print("[6/8] Exporting 9 structured CSVs & generating 8 PNG figures...", flush=True)
        _write_csv(doc_dir / "aos_40vp_experiments_e1_to_e11.csv", main_rows)
        _write_csv(doc_dir / "aos_40vp_unimodal_baselines.csv", uni_rows)
        _write_csv(doc_dir / "aos_40vp_scene_level_results.csv", scene_rows)
        _write_csv(doc_dir / "aos_40vp_tp_fp_loc_decomposition.csv", decomp_rows)
        _write_csv(doc_dir / "matched_distillation_isolation.csv", iso_rows)
        _write_csv(doc_dir / "dataset_a_6382373_slice_a_results.csv", slice_a_rows)
        _write_csv(doc_dir / "registration_and_checkpoint_audit.csv", reg_rows)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", stat_rows)
        _write_csv(doc_dir / "compute_overhead_and_pareto.csv", compute_rows)

        int_dir = mr28_cache / "matched_rgb_integrals_40vp"
        gal_items: list[dict[str, Any]] = []
        for sc in ("O1", "O5", "O6", "F8"):
            v = next(x for x in vp_list if x["scene"] == sc)
            fk = str(v["ref_fkey"])
            vid = str(v["vp_id"])
            rgb_im = np.asarray(Image.open(int_dir / f"{vid}.png").convert("RGB"), dtype=np.uint8)
            gal_items.append({
                "scene": sc, "rgb": rgb_im, "img": np.asarray(th_frame_u8[fk], dtype=np.float32) / 255.0,
                "po": src_po_d[fk], "pd": src_pd_d[fk], "gt": [g.box for g in v["gts"]],
                "b_e3": [d["box"] for d in eval_by_id["E3_orig_lora_rescue"]["op_preds"].get(vid, [])],
                "b_e11a": [d["box"] for d in eval_by_id["E11a_e12a_lora_rescue"]["op_preds"].get(vid, [])],
            })
        figs = _generate_8_figures(
            fig_dir, main_rows=main_rows, iso_rows=iso_rows, slice_a_rows=slice_a_rows,
            scene_rows=scene_rows, compute_rows=compute_rows, gal_items=gal_items,
        )

        # [7/8] Build 147-sheet cumulative workbook
        print("[7/8] Building 147-sheet cumulative workbook...", flush=True)
        wb_out = art_root / cfg["workbook_out_rel"]
        n_sheets, wb_sha = _build_cumulative_workbook(
            art_root / cfg["workbook_in_rel"], wb_out,
            [
                ("S11_12G_AOS_E1_E11", main_rows),
                ("S11_12G_Unimodal", uni_rows),
                ("S11_12G_Distill_Iso", iso_rows),
                ("S11_12G_AOS_Scenes", scene_rows),
                ("S11_12G_TP_FP_Decomp", decomp_rows),
                ("S11_12G_DatasetA_432", slice_a_rows),
                ("S11_12G_Reg_Audit", reg_rows),
                ("S11_12G_Bootstrap_Holm", stat_rows),
                ("S11_12G_Compute_Cost", compute_rows),
            ],
        )

        # [8/8] W&B Logging + Summary JSON
        print("[8/8] Logging aggregate metrics, tables & native charts to live online W&B...", flush=True)
        wb_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_id is not None:
            agg = {
                "aos/E1_R25m": eval_by_id["E1_orig_vits"]["LOSO_R25_micro"], "aos/E1_AP50": eval_by_id["E1_orig_vits"]["AP50"],
                "aos/E2_R25m": eval_by_id["E2_arm3_oof"]["LOSO_R25_micro"], "aos/E2_AP50": eval_by_id["E2_arm3_oof"]["AP50"],
                "aos/E3_MR28_R25m": eval_by_id["E3_orig_lora_rescue"]["LOSO_R25_micro"], "aos/E3_MR28_AP50": eval_by_id["E3_orig_lora_rescue"]["AP50"],
                "aos/E5_Arm3LoRA_R25m": eval_by_id["E5_arm3_lora_rescue"]["LOSO_R25_micro"], "aos/E5_Arm3LoRA_AP50": eval_by_id["E5_arm3_lora_rescue"]["AP50"],
                "aos/E6_Arm3LoRA_WBF_AP50": eval_by_id["E6_arm3_lora_wbf"]["AP50"],
                "aos/E11a_R25m": eval_by_id["E11a_e12a_lora_rescue"]["LOSO_R25_micro"], "aos/E11a_AP50": eval_by_id["E11a_e12a_lora_rescue"]["AP50"],
                "aos/E11a_FP25": eval_by_id["E11a_e12a_lora_rescue"]["LOSO_FP25"],
                "aos/E11b_R25m": eval_by_id["E11b_e12a_lora_wbf"]["LOSO_R25_micro"], "aos/E11b_AP50": eval_by_id["E11b_e12a_lora_wbf"]["AP50"],
                "meta/rss_mib": _rss_mib(), "meta/workbook_sheets": n_sheets,
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            for tname, trows in (
                ("stage11_12g_aos_e1_to_e11", main_rows),
                ("stage11_12g_distill_iso", iso_rows),
                ("stage11_12g_dataset_a_432", slice_a_rows),
                ("stage11_12g_bootstrap_holm", stat_rows),
            ):
                cols_t = list(trows[0].keys())
                tracker.log_table(tname, columns=cols_t, rows=[[None if r.get(k, "") == "" else r.get(k) for k in cols_t] for r in trows])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    tb = tracker._wandb.Table(columns=["System", "R25_micro", "AP50"], data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"]] for r in main_rows])
                    tracker._run.log({"stage11_12g/bar_AOS_AP50": tracker._wandb.plot.bar(tb, "System", "AP50", title="Stage 11.12G: AOS 40-vp Strict AP50 (E1-E11)")})
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12G",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "elapsed_seconds": elapsed,
            "retraining_executed": False,
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "oof_assignment_verified": True,
            "oof_assignment": oof_assign,
            "checkpoints_sha256": {"vits16_orig_16c7": orig_sha, "rgb_lora_full_mvr": lora_sha, "rgb_frozen_full_mvr": frz_sha, "arm3_oof": arm3_shas},
            "workbook_out_name": wb_out.name,
            "workbook_out_sheets": n_sheets,
            "workbook_out_sha256": wb_sha,
            "preserved_workbooks_sha256": wb_shas,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "n_holm_tests": len(stat_rows),
            "n_holm_sig": sum(1 for r in stat_rows if r.get("sig_holm_05") in (True, "True")),
            "figures": figs,
            "wandb": {"run_id": wb_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"], "status": "online_ok" if args.wandb_mode == "online" else args.wandb_mode},
            "next_stages_started": False,
        }
        (doc_dir / "stage_11_12g_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12G complete in {elapsed}s | wb={wb_out.name} ({n_sheets} sheets, sha={wb_sha}) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
