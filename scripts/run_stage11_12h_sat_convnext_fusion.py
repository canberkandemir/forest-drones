#!/usr/bin/env python3
"""Stage 11.12H: SAT-Distilled ViT-S and ConvNeXt-Tiny Complementary Thermal Fusion.

Controlled ZERO-retraining heterogeneous CNN-ViT fusion study across:
  - ForestPersonsIR val600 (primary; cal100-only tuning; test1376 locked)
  - Real AOS Zenodo 4024677 (secondary; 40 non-TEST vps, strict 6-fold OOF LOSO; TEST locked)
  - Authorized POP dev200 (separate Zero-Shot a64 & target-domain cal200 recalibration; TEST locked)

Fixed SHA-256-verified models:
  - A: Original DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64) [frozen winner control]
  - B: SAT-Distilled ViT-S/16 Web + Dino U-Net (Stage 11.12D Arm 3, strict OOF O1-O6; rep O6)
  - C: DINOv3 ConvNeXt-Tiny Web + Dino U-Net (Stage 11.5)

No retraining, no protected TEST access, and frozen_winner_changed = false.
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
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr28_multiview_multimodal_fusion import run_canonical_mr25_exact
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation.boundary_occlusion import decompose_ir_detection_errors
from forestpersons.stage11_12a_dinovtree_fusion import (
    POS_SCENES,
    compute_stage11_12a_holm_contrasts,
    evaluate_40vp_dual_loso,
)
from forestpersons.stage11_12h_sat_convnext_fusion import (
    POSITIVE_AOS_SCENES,
    assert_stage11_12h_split_allowed,
    blend_prob_maps_fp32,
    compute_effective_latency,
    compute_image_level_holm_contrasts,
    compute_small_and_occluded_recall_audit,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_selective_activation_frame,
    fuse_thermal_pair_frame,
    measure_heterogeneous_dual_compute,
    select_atomic_threshold_at_iou,
    select_nested_loso_params_aos,
    sha256_file,
    subset_aos_probs_by_keys,
    verify_oof_fold_assignment,
    verify_pair_alignment_record,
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
    with path.open("r", encoding="utf-8", newline="") as f:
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
        "Stage 11.12G": "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12G.xlsx",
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


def _load_ir_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        ids = [str(int(x)) for x in z["image_ids"].tolist()]
        sw = [int(x) for x in z["source_widths"].tolist()]
        sh = [int(x) for x in z["source_heights"].tolist()]
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": ids,
            "sizes": list(zip(sw, sh)),
            "file_names": [str(x) for x in z["file_names"].tolist()],
        }


def _load_keyed_probs_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": [str(k) for k in z["keys"].tolist()],
        }


def _load_pop_split(art_root: Path, cfg_ds: Mapping[str, Any], split_name: str) -> dict[str, Any]:
    assert_stage11_12h_split_allowed(split_name)
    pop_val = art_root / cfg_ds["pop_dataset_rel"]
    man_root = art_root / cfg_ds["pop_manifests_rel"]
    coco = json.loads((pop_val / "Annotations/val.json").read_text(encoding="utf-8"))
    im_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)
    man = json.loads((man_root / f"{split_name}.json").read_text(encoding="utf-8"))
    recs = sorted(man["images"], key=lambda r: int(r["image_id"]))
    keys: list[str] = []
    sizes: list[tuple[int, int]] = []
    fnames: list[str] = []
    gt_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    flight_by_id: dict[str, str] = {}
    for it in recs:
        iid = int(it["image_id"])
        sk = str(iid)
        fn = str(im_by_id[iid]["file_name"])
        fl = fn.split("_")[0]
        assert_stage11_12h_split_allowed(split_name, fl)
        with Image.open(pop_val / "JPEGImages" / fn) as im:
            sw, sh = im.size
        keys.append(sk)
        sizes.append((int(sw), int(sh)))
        fnames.append(fn)
        flight_by_id[sk] = fl
        gt_by_id[sk] = [
            EvaluationGroundTruth(
                sk,
                int(a["id"]),
                [
                    float(a["bbox"][0]),
                    float(a["bbox"][1]),
                    float(a["bbox"][0]) + float(a["bbox"][2]),
                    float(a["bbox"][1]) + float(a["bbox"][3]),
                ],
            )
            for a in anns_by_img.get(iid, [])
            if float(a["bbox"][2]) > 0 and float(a["bbox"][3]) > 0
        ]
    return {"keys": keys, "sizes": sizes, "file_names": fnames, "gt_by_id": gt_by_id, "flight_by_id": flight_by_id}


def _build_mv_from_src_dets(
    vp_list: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    src_dets_by_fk: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    conf_floor: float = 0.50,
    rescue_thr: float = 0.995,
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


def _eval_aos_subset(
    vp_list: Sequence[Mapping[str, Any]],
    preds_by_vp: Mapping[str, Sequence[EvaluationPrediction]],
    scenes: Sequence[str],
    *,
    fp_budget: float = 0.425,
) -> dict[str, float]:
    ev = evaluate_40vp_dual_loso(
        [v for v in vp_list if v["scene"] in set(scenes) or v["is_empty"]],
        preds_by_vp,
        fp_budget=fp_budget,
    )
    return {
        "R25_micro": float(ev["LOSO_R25_micro"]),
        "R25_macro": float(ev["LOSO_R25_macro"]),
        "R50": float(ev["LOSO_R50"]),
        "AP50": float(ev["AP50"]),
        "FP25": float(ev["LOSO_FP25"]),
        "empty_FP": float(ev["empty_FP"]),
    }


def _tune_single_frame_fusion(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_da: Mapping[str, Sequence[Mapping[str, Any]]],
    cal_db: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    method: str,
    grid: Sequence[dict[str, Any]],
    fp_budget: float = 0.425,
    iou_thr: float = 0.50,
    iou_match: float = 0.30,
) -> tuple[dict[str, Any], float]:
    best_key = None
    best_p = dict(grid[0])
    best_t = 0.99
    for idx, prm in enumerate(grid):
        preds_ev = {
            iid: _dicts_to_preds(
                iid,
                fuse_thermal_pair_frame(
                    cal_da.get(iid, []),
                    cal_db.get(iid, []),
                    method=method,
                    w_vits=float(prm.get("w_vits", 0.50)),
                    iou_match=iou_match,
                    center_tol_px=None,
                    rescue_floor=float(prm.get("rescue_floor", 0.99)),
                    protect_thr=float(prm.get("protect_thr", 0.992)),
                    loc_w_vits=float(prm.get("loc_w_vits", 0.50)),
                ),
            )
            for iid in cal_ids
        }
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=iou_thr)
        key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_p = dict(prm)
            best_t = float(sel["threshold"])
    return best_p, best_t


def _tune_single_frame_prob_blend(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_pa: Mapping[str, np.ndarray],
    cal_pb: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    *,
    mode: str,
    weights: Sequence[float],
    fp_budget: float = 0.425,
) -> tuple[float, float]:
    best_key = None
    best_w = float(weights[0])
    best_t = 0.99
    for idx, w in enumerate(weights):
        blended = {k: blend_prob_maps_fp32(cal_pa[k], cal_pb[k], mode=mode, w_vits=w) for k in cal_ids}
        dets = extract_dets_from_prob_dict(blended, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        preds_ev = {k: _dicts_to_preds(k, dets[k]) for k in cal_ids}
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=0.50)
        key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_w = float(w)
            best_t = float(sel["threshold"])
    return best_w, best_t


def _run_single_frame_suite(
    dataset_label: str,
    *,
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_po: Mapping[str, np.ndarray],
    cal_pd: Mapping[str, np.ndarray],
    cal_pc: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    eval_po: Mapping[str, np.ndarray],
    eval_pd: Mapping[str, np.ndarray],
    eval_pc: Mapping[str, np.ndarray],
    eval_sizes: Mapping[str, tuple[int, int]],
    eval_groups: Mapping[str, str],
    cfg: Mapping[str, Any],
    use_fixed_a64_thr: bool = True,
    gray_by_id: Mapping[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, float], list[dict[str, Any]]]:
    """Run E1-E10 + matched Orig+CNX controls on IR val600 or POP dev200."""

    fg = cfg["fusion_grids"]
    fp_b = float(fg["fp_budget"])
    sel_prot = float(fg["sel_act_protect_ir_pop"])

    cal_do = extract_dets_from_prob_dict(cal_po, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_dd = extract_dets_from_prob_dict(cal_pd, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_dc = extract_dets_from_prob_dict(cal_pc, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")

    ev_do = extract_dets_from_prob_dict(eval_po, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dd = extract_dets_from_prob_dict(eval_pd, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dc = extract_dets_from_prob_dict(eval_pc, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")

    def _sel_thr(c_preds: Mapping[str, Sequence[EvaluationPrediction]]) -> float:
        if use_fixed_a64_thr:
            return 0.99
        return float(select_atomic_threshold_at_iou(cal_ids, cal_gt, c_preds, fp_budget=fp_b, iou_thr=0.50)["threshold"])

    rows: list[dict[str, Any]] = []
    ev_map: dict[str, dict[str, Any]] = {}
    vis_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []
    sel_rates: dict[str, float] = {}
    weight_sweep_rows: list[dict[str, Any]] = []

    po_ev_p = {k: _dicts_to_preds(k, ev_do[k]) for k in eval_ids}
    pd_ev_p = {k: _dicts_to_preds(k, ev_dd[k]) for k in eval_ids}
    pc_ev_p = {k: _dicts_to_preds(k, ev_dc[k]) for k in eval_ids}

    po_cal_p = {k: _dicts_to_preds(k, cal_do[k]) for k in cal_ids}
    pd_cal_p = {k: _dicts_to_preds(k, cal_dd[k]) for k in cal_ids}
    pc_cal_p = {k: _dicts_to_preds(k, cal_dc[k]) for k in cal_ids}

    thr_o = _sel_thr(po_cal_p)
    thr_d = _sel_thr(pd_cal_p)
    thr_c = _sel_thr(pc_cal_p)

    # Establish Arm 3 and Orig baseline op_preds for exact TP/FP decompositions
    base_d = evaluate_single_frame_suite(eval_ids, eval_gt, pd_ev_p, conf_threshold=thr_d, primary_iou=0.50, fp_budget=fp_b, group_by_id=eval_groups)
    base_d_op = base_d["op_preds"]
    base_o = evaluate_single_frame_suite(eval_ids, eval_gt, po_ev_p, conf_threshold=thr_o, primary_iou=0.50, fp_budget=fp_b, group_by_id=eval_groups)
    base_o_op = base_o["op_preds"]

    def _rec(eid: str, lbl: str, exp_grp: str, pair_type: str, ev: dict[str, Any], cfg_note: str, act_rate: float | None = None) -> None:
        ev_map[eid] = ev
        n_frag = n_dup = n_clut = n_locfp = ""
        if gray_by_id is not None:
            nf = nd = nc = nl = 0
            for iid in eval_ids:
                sw_i, sh_i = eval_sizes[iid]
                sx_i, sy_i = 320.0 / max(float(sw_i), 1.0), 256.0 / max(float(sh_i), 1.0)
                gt_320 = [[g.box[0] * sx_i, g.box[1] * sy_i, g.box[2] * sx_i, g.box[3] * sy_i] for g in eval_gt[iid]]
                pr_320 = [
                    ([d["box"][0] * sx_i, d["box"][1] * sy_i, d["box"][2] * sx_i, d["box"][3] * sy_i], float(d["confidence"]))
                    for d in ev["op_preds"][iid]
                ]
                tax = decompose_ir_detection_errors(gt_320, pr_320, gray_by_id[iid], score_thr=0.0, iou_match=0.50)
                nf += int(tax["fragmented_gt"])
                nd += int(tax["duplicate_fragment"])
                nc += int(tax["warm_glare_fp"]) + int(tax["cool_canopy_clutter_fp"])
                nl += int(tax["loc_error_iou10_50"])
            n_frag, n_dup, n_clut, n_locfp = nf, nd, nc, nl

        aud50 = compute_small_and_occluded_recall_audit(eval_ids, eval_gt, ev["op_preds"], iou_thr=0.50)
        aud25 = compute_small_and_occluded_recall_audit(eval_ids, eval_gt, ev["op_preds"], iou_thr=0.25)

        ev_vs_o = evaluate_single_frame_suite(
            eval_ids, eval_gt,
            {k: _dicts_to_preds(k, ev["op_preds"][k]) for k in eval_ids},
            conf_threshold=0.0, primary_iou=0.50, fp_budget=fp_b,
            baseline_op_preds=base_o_op, group_by_id=eval_groups,
        )
        dc = ev.get("decomp", {})
        dc_o = ev_vs_o.get("decomp", {})

        rows.append({
            "dataset": dataset_label,
            "exp_id": eid,
            "short_label": lbl,
            "exp_group": exp_grp,
            "pair_type": pair_type,
            "conf_thr": ev["conf_threshold"],
            "R25": ev["R25"], "R50": ev["R50"], "R75": ev["R75"],
            "P50": ev["P50"], "F1_50": ev["F1_50"],
            "FP50_img": ev["FP50_img"], "FP25_img": ev["FP25_img"],
            "fp_budget_ok": ev["fp_budget_ok"],
            "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"], "FROC75_0425": ev["FROC75_0425"],
            "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
            "ctr_err_px": ev["ctr_err_px"], "mean_matched_iou": ev["mean_matched_iou"],
            "fragmented_gt": n_frag, "duplicate_frag": n_dup,
            "clutter_fp": n_clut, "loc_fp": n_locfp,
            "act_rate": round(act_rate, 4) if act_rate is not None else "",
            "R50_small": aud50["R_small"] if aud50["R_small"] is not None else "",
            "R50_medium": aud50["R_medium"] if aud50["R_medium"] is not None else "",
            "R50_large": aud50["R_large"] if aud50["R_large"] is not None else "",
            "params": cfg_note,
        })
        vis_rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl, "pair_type": pair_type,
            "total_gt": aud50["total_gt"],
            "R50_small": aud50["R_small"] if aud50["R_small"] is not None else "",
            "n_gt_small": aud50["n_gt_small"], "missed_small_50": aud50["missed_small"],
            "R50_medium": aud50["R_medium"] if aud50["R_medium"] is not None else "",
            "missed_medium_50": aud50["missed_medium"],
            "R50_large": aud50["R_large"] if aud50["R_large"] is not None else "",
            "missed_large_50": aud50["missed_large"],
            "R25_small": aud25["R_small"] if aud25["R_small"] is not None else "",
            "missed_small_25": aud25["missed_small"],
            **{f"R{vl}": aud50.get(f"R{vl}", "") for vl in (20, 40, 70, 100)},
            **{f"missed_R{vl}": aud50.get(f"missed_R{vl}", "") for vl in (20, 40, 70, 100)},
            "fragmented_gt": n_frag, "duplicate_frag": n_dup, "clutter_fp": n_clut, "loc_fp": n_locfp,
        })
        decomp_rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl, "pair_type": pair_type,
            "vs_arm3_tp_rescued": dc.get("tp_rescued_vs_vits", 0),
            "vs_arm3_tp_lost": dc.get("vits_lost", 0),
            "vs_arm3_fp_net_delta": dc.get("fp_net_delta", 0),
            "vs_arm3_fp_suppressed": dc.get("fp_suppressed_count", 0),
            "vs_arm3_fp_added": dc.get("fp_added_count", 0),
            "vs_arm3_mean_iou_delta": dc.get("mean_iou_delta_vs_vits", 0.0),
            "vs_orig_tp_rescued": dc_o.get("tp_rescued_vs_vits", 0),
            "vs_orig_tp_lost": dc_o.get("vits_lost", 0),
            "vs_orig_fp_net_delta": dc_o.get("fp_net_delta", 0),
            "vs_orig_mean_iou_delta": dc_o.get("mean_iou_delta_vs_vits", 0.0),
        })

    # E1: Independent single-model baselines
    _rec("E1a_orig_vits", "E1a: Orig ViT-S (16C.7)", "E1_baseline", "single_orig",
         evaluate_single_frame_suite(eval_ids, eval_gt, po_ev_p, conf_threshold=thr_o, baseline_op_preds=base_d_op, group_by_id=eval_groups), "single_16c7")
    _rec("E1b_arm3_dist", "E1b: SAT-Dist Arm 3 (O6)", "E1_baseline", "single_arm3",
         evaluate_single_frame_suite(eval_ids, eval_gt, pd_ev_p, conf_threshold=thr_d, baseline_op_preds=base_d_op, group_by_id=eval_groups), "single_arm3_O6")
    _rec("E1c_convnext", "E1c: ConvNeXt-Tiny (11.5)", "E1_baseline", "single_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, pc_ev_p, conf_threshold=thr_c, baseline_op_preds=base_d_op, group_by_id=eval_groups), "single_cnx")

    # E2: Matched Original ViT-S + ConvNeXt-Tiny reference controls (Stage 11.12B)
    for eid, lbl, mode, kw in [
        ("E2_ref_orig_cnx_prob50", "E2 Ref: Orig+CNX Prob 50/50", "prob_w", {"w": 0.50}),
        ("E2b_ref_orig_cnx_agree", "E2b Ref: Orig+CNX Agree CTRL", "agree", {}),
        ("E2c_ref_orig_cnx_prob_max", "E2c Ref: Orig+CNX Prob Max", "prob_max", {}),
    ]:
        if mode == "prob_w":
            cb = {k: blend_prob_maps_fp32(cal_po[k], cal_pc[k], mode="weighted", w_vits=kw["w"]) for k in cal_ids}
            eb = {k: blend_prob_maps_fp32(eval_po[k], eval_pc[k], mode="weighted", w_vits=kw["w"]) for k in eval_ids}
            cp = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
            ep = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
            note = "ref_11_12b_prob50"
        elif mode == "prob_max":
            cb = {k: blend_prob_maps_fp32(cal_po[k], cal_pc[k], mode="max", w_vits=0.50) for k in cal_ids}
            eb = {k: blend_prob_maps_fp32(eval_po[k], eval_pc[k], mode="max", w_vits=0.50) for k in eval_ids}
            cp = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
            ep = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
            note = "ref_11_12b_max"
        else:
            cp = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_do[k], cal_dc[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in cal_ids}
            ep = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dc[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
            note = "ref_11_12b_agree_ctrl"
        _rec(eid, lbl, "E2_ref_orig_cnx", "orig_cnx_ref",
             evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=_sel_thr(cp), baseline_op_preds=base_d_op, group_by_id=eval_groups), note)

    # E2d: Orig + CNX WBF (matched cal100/cal200-tuned control)
    bp_wo, bt_wo = _tune_single_frame_fusion(cal_ids, cal_gt, cal_do, cal_dc, method="wbf", grid=[{"w_vits": w} for w in (0.50, 0.60, 0.70, 0.80)], fp_budget=fp_b)
    e2d_p = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dc[k], method="wbf", w_vits=bp_wo["w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E2d_ref_orig_cnx_wbf", f"E2d Ref: Orig+CNX WBF (w={bp_wo['w_vits']:.2f})", "E2_ref_orig_cnx", "orig_cnx_ref",
         evaluate_single_frame_suite(eval_ids, eval_gt, e2d_p, conf_threshold=(0.99 if use_fixed_a64_thr else bt_wo), baseline_op_preds=base_d_op, group_by_id=eval_groups), str(bp_wo))

    # E3: Distilled ViT-S (Arm 3) + ConvNeXt-Tiny 50/50 FP32 prob blend
    cb3 = {k: blend_prob_maps_fp32(cal_pd[k], cal_pc[k], mode="weighted", w_vits=0.50) for k in cal_ids}
    eb3 = {k: blend_prob_maps_fp32(eval_pd[k], eval_pc[k], mode="weighted", w_vits=0.50) for k in eval_ids}
    cp3 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb3, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    ep3 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb3, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    _rec("E3_arm3_cnx_prob50", "E3: Arm3+CNX Prob 50/50", "E3_prob50", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep3, conf_threshold=_sel_thr(cp3), baseline_op_preds=base_d_op, group_by_id=eval_groups), "mode=weighted,w_arm3=0.50")

    # E4: Development-calibrated weighted FP32 prob fusion (+ sweep diagnostic!)
    bw, bt_pw = _tune_single_frame_prob_blend(cal_ids, cal_gt, cal_pd, cal_pc, cal_sizes, mode="weighted", weights=fg["prob_weights_arm3"], fp_budget=fp_b)
    cb4 = {k: blend_prob_maps_fp32(cal_pd[k], cal_pc[k], mode="weighted", w_vits=bw) for k in cal_ids}
    eb4 = {k: blend_prob_maps_fp32(eval_pd[k], eval_pc[k], mode="weighted", w_vits=bw) for k in eval_ids}
    cp4 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb4, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    ep4 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb4, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    _rec("E4_arm3_cnx_prob_w", f"E4: Arm3+CNX Prob W ({bw:.2f})", "E4_prob_w", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep4, conf_threshold=(0.99 if use_fixed_a64_thr else bt_pw), baseline_op_preds=base_d_op, group_by_id=eval_groups), f"mode=weighted,w_arm3={bw:.2f}")

    # Weight sweep diagnostic (descriptive curve only — never used for selection!)
    if use_fixed_a64_thr and dataset_label == "ForestPersonsIR_val600":
        for w_sw in fg["prob_weights_arm3"]:
            eb_sw = {k: blend_prob_maps_fp32(eval_pd[k], eval_pc[k], mode="weighted", w_vits=float(w_sw)) for k in eval_ids}
            ep_sw = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb_sw, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
            ev_sw = evaluate_single_frame_suite(eval_ids, eval_gt, ep_sw, conf_threshold=0.99, primary_iou=0.50, fp_budget=fp_b)
            weight_sweep_rows.append({
                "dataset": dataset_label, "w_arm3": float(w_sw),
                "R50": ev_sw["R50"], "R75": ev_sw["R75"], "F1_50": ev_sw["F1_50"],
                "FP50_img": ev_sw["FP50_img"], "AP50": ev_sw["AP50"], "AP75": ev_sw["AP75"],
                "fp_budget_ok": ev_sw["fp_budget_ok"],
            })

    # E4b: Geometric mean FP32 probability fusion diagnostic
    cb4g = {k: blend_prob_maps_fp32(cal_pd[k], cal_pc[k], mode="geom_mean", w_vits=0.50) for k in cal_ids}
    eb4g = {k: blend_prob_maps_fp32(eval_pd[k], eval_pc[k], mode="geom_mean", w_vits=0.50) for k in eval_ids}
    cp4g = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb4g, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    ep4g = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb4g, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    _rec("E4b_arm3_cnx_prob_geom", "E4b: Arm3+CNX Prob GeomMean", "E4_prob_w", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep4g, conf_threshold=_sel_thr(cp4g), baseline_op_preds=base_d_op, group_by_id=eval_groups), "mode=geom_mean")

    # E5: Probability maximum fusion
    cb5 = {k: blend_prob_maps_fp32(cal_pd[k], cal_pc[k], mode="max", w_vits=0.50) for k in cal_ids}
    eb5 = {k: blend_prob_maps_fp32(eval_pd[k], eval_pc[k], mode="max", w_vits=0.50) for k in eval_ids}
    cp5 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(cb5, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    ep5 = {k: _dicts_to_preds(k, d) for k, d in extract_dets_from_prob_dict(eb5, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90").items()}
    _rec("E5_arm3_cnx_prob_max", "E5: Arm3+CNX Prob Max", "E5_prob_max", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep5, conf_threshold=_sel_thr(cp5), baseline_op_preds=base_d_op, group_by_id=eval_groups), "mode=max")

    # E6: Weighted Box Fusion
    bp_w6, bt_w6 = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dd, cal_dc, method="wbf", grid=[{"w_vits": w} for w in fg["prob_weights_arm3"]], fp_budget=fp_b)
    ep6 = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dd[k], ev_dc[k], method="wbf", w_vits=bp_w6["w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E6_arm3_cnx_wbf", f"E6: Arm3+CNX WBF (w={bp_w6['w_vits']:.2f})", "E6_wbf", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep6, conf_threshold=(0.99 if use_fixed_a64_thr else bt_w6), baseline_op_preds=base_d_op, group_by_id=eval_groups), str(bp_w6))

    # E7: Distilled-primary ConvNeXt rescue
    bp_r7, bt_r7 = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dd, cal_dc, method="vits_primary_rescue", grid=[{"rescue_floor": rf, "loc_w_vits": 0.50} for rf in fg["rescue_floors"]], fp_budget=fp_b)
    ep7 = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dd[k], ev_dc[k], method="vits_primary_rescue", rescue_floor=bp_r7["rescue_floor"], loc_w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E7_arm3_primary_cnx_rescue", "E7: Arm3 Primary + CNX Rescue", "E7_rescue", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep7, conf_threshold=(0.99 if use_fixed_a64_thr else bt_r7), baseline_op_preds=base_d_op, group_by_id=eval_groups), str(bp_r7))

    # E8: ConvNeXt-assisted localization refinement (Arm 3 scores 100% preserved)
    bp_l8, _ = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dd, cal_dc, method="loc_refine", grid=[{"loc_w_vits": lw} for lw in fg["loc_weights_arm3"]], fp_budget=fp_b)
    ep8 = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dd[k], ev_dc[k], method="loc_refine", loc_w_vits=bp_l8["loc_w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E8_arm3_cnx_loc_refine", f"E8: Arm3+CNX LocRef ({bp_l8['loc_w_vits']:.2f})", "E8_loc_refine", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep8, conf_threshold=thr_d, baseline_op_preds=base_d_op, group_by_id=eval_groups), str(bp_l8))

    # E9: Same-modality agreement diagnostic control (Arm 3 ∧ CNX)
    cp9 = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_dd[k], cal_dc[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in cal_ids}
    ep9 = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dd[k], ev_dc[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E9_CTRL_agree_arm3_cnx", "E9 CTRL: Arm3∧CNX Agree", "E9_CTRL", "arm3_cnx",
         evaluate_single_frame_suite(eval_ids, eval_gt, ep9, conf_threshold=_sel_thr(cp9), baseline_op_preds=base_d_op, group_by_id=eval_groups), "diagnostic_only")

    # E10: Selective ConvNeXt activation (prob-blend, det-rescue, matched Orig+CNX control)
    for eid, lbl, ptype, c_pa, c_pb, c_da, c_db, e_pa, e_pb, e_da, e_db, smode in [
        ("E10a_sel_act_prob_arm3_cnx", f"E10a: SelAct Prob Arm3→CNX", "arm3_cnx", cal_pd, cal_pc, cal_dd, cal_dc, eval_pd, eval_pc, ev_dd, ev_dc, "prob_blend"),
        ("E10b_sel_act_det_arm3_cnx", f"E10b: SelAct Det Arm3→CNX", "arm3_cnx", cal_pd, cal_pc, cal_dd, cal_dc, eval_pd, eval_pc, ev_dd, ev_dc, "vits_primary_rescue"),
        ("E10c_ref_sel_act_orig_cnx", f"E10c Ref: SelAct Prob Orig→CNX", "orig_cnx_ref", cal_po, cal_pc, cal_do, cal_dc, eval_po, eval_pc, ev_do, ev_dc, "prob_blend"),
    ]:
        cp_s: dict[str, list[EvaluationPrediction]] = {}
        for k in cal_ids:
            out_c, _, _ = fuse_selective_activation_frame(
                c_pa[k], c_pb[k], c_da[k], c_db[k],
                mode=smode, w_vits=0.50, orig_size=cal_sizes[k], protect_thr=sel_prot, rescue_floor=0.99, loc_w_vits=0.50,
            )
            cp_s[k] = _dicts_to_preds(k, out_c)
        ep_s: dict[str, list[EvaluationPrediction]] = {}
        n_act = 0
        for k in eval_ids:
            out_e, act, _ = fuse_selective_activation_frame(
                e_pa[k], e_pb[k], e_da[k], e_db[k],
                mode=smode, w_vits=0.50, orig_size=eval_sizes[k], protect_thr=sel_prot, rescue_floor=0.99, loc_w_vits=0.50,
            )
            if act:
                n_act += 1
            ep_s[k] = _dicts_to_preds(k, out_e)
        arate = n_act / max(len(eval_ids), 1)
        sel_rates[eid] = arate
        _rec(eid, f"{lbl} ({arate*100:.1f}%)", "E10_selective", ptype,
             evaluate_single_frame_suite(eval_ids, eval_gt, ep_s, conf_threshold=_sel_thr(cp_s), baseline_op_preds=base_d_op, group_by_id=eval_groups),
             f"mode={smode},protect={sel_prot},act={arate:.4f}", act_rate=arate)

    return rows, ev_map, vis_rows, decomp_rows, sel_rates, weight_sweep_rows


def _generate_8_figures(
    fig_dir: Path,
    *,
    ir_rows: Sequence[Mapping[str, Any]],
    ir_vis_rows: Sequence[Mapping[str, Any]],
    w_sweep_rows: Sequence[Mapping[str, Any]],
    aos_rows: Sequence[Mapping[str, Any]],
    pop_zs_rows: Sequence[Mapping[str, Any]],
    pop_rc_rows: Sequence[Mapping[str, Any]],
    comp_rows: Sequence[Mapping[str, Any]],
    compute_info: Mapping[str, Any],
    sel_eff_rows: Sequence[Mapping[str, Any]],
    align_rows: Sequence[Mapping[str, Any]],
    ir_gal: Sequence[Mapping[str, Any]],
    aos_gal: Sequence[Mapping[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    saved: list[str] = []

    def _dbox(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.4, ls: str = "-") -> None:
        for b in boxes:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw, linestyle=ls))

    # Fig 01: Architecture Diagram
    fig, ax = plt.subplots(figsize=(14.4, 5.4))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.4); ax.axis("off")
    def _bx(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=7.6, color="#334155")
    def _ar(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))

    _bx(0.25, 2.2, 2.0, 1.4, "Thermal Input\n(256×320 FP32)", "IR val600 | POP dev200\nAOS 564 non-TEST views", "#E2E8F0", "#475569")
    _bx(2.75, 3.6, 3.0, 1.25, "Model B: SAT-Distilled Arm 3", "ViT-S/16 Web + Dino U-Net\nOOF O1–O6 (rep O6 IR/POP)", "#DBEAFE", "#2563EB")
    _bx(2.75, 2.0, 3.0, 1.25, "Model C: ConvNeXt-Tiny (11.5)", "LVD-1689M CNN + Dino U-Net\nZero backbone sharing", "#D1FAE5", "#059669")
    _bx(2.75, 0.4, 3.0, 1.25, "Model A: Orig ViT-S (16C.7)", "Matched 11.12B reference ctrl\nFrozen winner unchanged", "#FEE2E2", "#DC2626")
    _bx(6.35, 2.0, 3.25, 2.1, "Stage 11.12H Fusion (E3–E10)", "Prob 50/50 | Prob W | GeomMean | Max\nWBF | Rescue | LocRef | SelAct\nE9 CTRL: Arm3 ∧ CNX Agree", "#FEF3C7", "#D97706")
    _bx(10.2, 2.95, 3.9, 1.5, "Single-Frame Benchmarks", "IR val600 (primary, a64 thr=0.99)\nPOP dev200 ZS & cal200 Recal\nFragmentation, clutter, size & vis audit", "#ECFDF5", "#059669")
    _bx(10.2, 1.0, 3.9, 1.5, "AOS 40-vp Strict OOF LOSO", "E11 Order 1: Per-View → MR-25\nE12 Order 2: MR-25 → Fuse\nB=5,000 + exact sign-flip + Holm", "#EFF6FF", "#2563EB")
    _ar(2.25, 3.1, 2.75, 4.2); _ar(2.25, 2.85, 2.75, 2.6); _ar(2.25, 2.55, 2.75, 1.0)
    _ar(5.75, 4.2, 6.35, 3.5); _ar(5.75, 2.6, 6.35, 2.95); _ar(5.75, 1.0, 6.35, 2.3)
    _ar(9.6, 3.3, 10.2, 3.7); _ar(9.6, 2.65, 10.2, 1.75)
    fig.suptitle("Stage 11.12H — Heterogeneous SAT-Distilled ViT-S + ConvNeXt-Tiny Thermal Fusion (Zero Retraining)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "01_architecture_diagram_stage11_12h.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: IR val600 Recall vs FP50 Pareto & AP75 vs F1@50
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.2))
    cmap_p = {"single_orig": "#DC2626", "single_arm3": "#2563EB", "single_cnx": "#059669", "orig_cnx_ref": "#64748B", "arm3_cnx": "#7C3AED"}
    for r in ir_rows:
        col = cmap_p.get(r["pair_type"], "#334155")
        mk = "^" if "CTRL" in r["exp_id"] or "agree" in r["exp_id"] else ("s" if r["pair_type"] == "orig_cnx_ref" else "o")
        sz = 115 if r["exp_id"] in ("E1b_arm3_dist", "E2_ref_orig_cnx_prob50", "E3_arm3_cnx_prob50", "E5_arm3_cnx_prob_max", "E9_CTRL_agree_arm3_cnx") else 78
        axes[0].scatter(r["FP50_img"], r["R50"], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        axes[1].scatter(r["AP75"], r["F1_50"], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
    # Selective clean annotations (avoid cluttering overlapping clusters)
    ann_ir = {
        "E1a_orig_vits": ("E1a Orig", (6, -12), (6, -12)),
        "E1b_arm3_dist": ("E1b Arm3", (-10, 9), (-16, 10)),
        "E1c_convnext": ("E1c CNX", (-6, -13), (-16, -13)),
        "E2_ref_orig_cnx_prob50": ("E2 Ref O+C 50", (6, -12), (6, -3)),
        "E2b_ref_orig_cnx_agree": ("E2b Ref Agr", (6, -10), (6, -3)),
        "E3_arm3_cnx_prob50": ("E3 A3+C 50", (6, 7), (-54, -4)),
        "E4b_arm3_cnx_prob_geom": ("E4b Geom", (-12, -13), (-24, 10)),
        "E5_arm3_cnx_prob_max": ("E5 Max", (-38, 8), (-42, 4)),
        "E6_arm3_cnx_wbf": ("E6 WBF", (6, 3), (6, -2)),
        "E9_CTRL_agree_arm3_cnx": ("E9 CTRL Agr", (6, 6), (6, 4)),
        "E10a_sel_act_prob_arm3_cnx": ("E10a SelAct", (-48, -12), (-54, -10)),
    }
    for r in ir_rows:
        if r["exp_id"] in ann_ir:
            txt, off0, off1 = ann_ir[r["exp_id"]]
            axes[0].annotate(txt, (r["FP50_img"], r["R50"]), xytext=off0, textcoords="offset points", fontsize=7.0, fontweight="bold")
            axes[1].annotate(txt, (r["AP75"], r["F1_50"]), xytext=off1, textcoords="offset points", fontsize=7.0, fontweight="bold")
    axes[0].axvline(0.425, color="#0F172A", ls="--", lw=1.3, label="0.425 FP budget")
    axes[0].set_xlabel("FP50 / image (lower is better)"); axes[0].set_ylabel("IR val600 Recall50")
    axes[0].set_title("IR val600: Recall50 vs FP50/image", fontweight="bold"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8.0, loc="lower right")
    axes[1].set_xlabel("IR val600 AP75"); axes[1].set_ylabel("IR val600 F1@50")
    axes[1].set_title("IR val600: Localization (AP75) vs F1@50", fontweight="bold"); axes[1].grid(True, alpha=0.3)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Orig ViT-S", markerfacecolor="#DC2626", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Arm 3 (O6)", markerfacecolor="#2563EB", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="ConvNeXt-T", markerfacecolor="#059669", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", label="Ref Orig+CNX (11.12B)", markerfacecolor="#64748B", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Arm3+CNX (11.12H)", markerfacecolor="#7C3AED", markeredgecolor="k", markersize=8),
        plt.Line2D([0], [0], marker="^", color="w", label="Agree CTRL", markerfacecolor="#7C3AED", markeredgecolor="k", markersize=8),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Stage 11.12H — ForestPersonsIR val600 Recall–FP & AP75–F1 Frontiers (a64, thr=0.99)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fn = "02_ir_val600_pareto_and_ap75_f1.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: IR val600 E1-E10 Bars + Weight Sweep
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    yi = np.arange(len(ir_rows))
    axes[0].barh(yi - 0.25, [r["R50"] for r in ir_rows], 0.24, color="#2563EB", label="R50")
    axes[0].barh(yi, [r["AP75"] for r in ir_rows], 0.24, color="#059669", label="AP75")
    axes[0].barh(yi + 0.25, [r["FP50_img"] for r in ir_rows], 0.24, color="#EA580C", label="FP50/img")
    axes[0].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP")
    axes[0].set_yticks(yi); axes[0].set_yticklabels([r["short_label"] for r in ir_rows], fontsize=7.5); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600: All Arms (E1–E10 + Refs)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=7.8)

    if w_sweep_rows:
        ws = [r["w_arm3"] for r in w_sweep_rows]
        axes[1].plot(ws, [r["R50"] for r in w_sweep_rows], "o-", color="#2563EB", lw=2.0, label="R50")
        axes[1].plot(ws, [r["AP75"] for r in w_sweep_rows], "s-", color="#059669", lw=2.0, label="AP75")
        axes[1].plot(ws, [r["F1_50"] for r in w_sweep_rows], "^-", color="#7C3AED", lw=2.0, label="F1@50")
        axes[1].plot(ws, [r["FP50_img"] for r in w_sweep_rows], "D--", color="#EA580C", lw=1.8, label="FP50/img")
        axes[1].axhline(0.425, color="#0F172A", ls="--", lw=1.1, label="0.425 FP")
        axes[1].set_xlabel("w_arm3 (1 - w_cnx)"); axes[1].set_ylabel("Metric / FP Rate")
        axes[1].set_ylim(0.15, 1.03); axes[1].grid(True, alpha=0.3)
        axes[1].set_title("IR val600: FP32 Prob Blend Weight Sweep", fontweight="bold")
        axes[1].legend(fontsize=7.8, loc="center right")
    fig.suptitle("Stage 11.12H — ForestPersonsIR val600 Full Comparison & Probability-Weight Sweep", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fn = "03_ir_val600_full_comparison_and_wsweep.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: Small & Heavily Occluded Recall Audit + Fragmentation / Clutter
    key_ids = [
        "E1a_orig_vits", "E1b_arm3_dist", "E1c_convnext", "E2_ref_orig_cnx_prob50",
        "E3_arm3_cnx_prob50", "E5_arm3_cnx_prob_max", "E9_CTRL_agree_arm3_cnx", "E10a_sel_act_prob_arm3_cnx",
    ]
    vmap = {r["exp_id"]: r for r in ir_vis_rows}
    sel_v = [vmap[k] for k in key_ids if k in vmap]
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8))
    xv = np.arange(len(sel_v))
    short_n = [r["short_label"].replace("E2 Ref: ", "E2 ").replace("E10a: ", "E10a ").split("(")[0].strip() for r in sel_v]
    axes[0].bar(xv - 0.25, [float(r["R50_small"]) if r["R50_small"] != "" else 0.0 for r in sel_v], 0.24, color="#2563EB", label="R50 Small (<32²)")
    axes[0].bar(xv, [float(r["R70"]) if r["R70"] != "" else 0.0 for r in sel_v], 0.24, color="#D97706", label="R70 (Heavy Occ)")
    axes[0].bar(xv + 0.25, [float(r["R100"]) if r["R100"] != "" else 0.0 for r in sel_v], 0.24, color="#DC2626", label="R100 (Very Heavy)")
    axes[0].set_xticks(xv); axes[0].set_xticklabels(short_n, rotation=24, ha="right", fontsize=7.6)
    axes[0].set_ylim(0.55, 1.05); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=7.8)
    axes[0].set_title("Does Agreement Sacrifice Small/Occluded Recall?", fontweight="bold")

    axes[1].bar(xv - 0.25, [float(r["fragmented_gt"]) if r["fragmented_gt"] != "" else 0.0 for r in sel_v], 0.24, color="#7C3AED", label="Fragmented GT")
    axes[1].bar(xv, [float(r["clutter_fp"]) if r["clutter_fp"] != "" else 0.0 for r in sel_v], 0.24, color="#EA580C", label="Warm+Cool Clutter FP")
    axes[1].bar(xv + 0.25, [float(r["loc_fp"]) if r["loc_fp"] != "" else 0.0 for r in sel_v], 0.24, color="#0EA5E9", label="Loc Error (IoU .1-.5)")
    axes[1].set_xticks(xv); axes[1].set_xticklabels(short_n, rotation=24, ha="right", fontsize=7.6)
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=7.6)
    axes[1].set_title("IR val600: Fragmentation, Clutter & Loc-Error Counts", fontweight="bold")
    fig.suptitle("Stage 11.12H — Small/Occluded Recall Audit & Error Taxonomy on IR val600", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "04_small_occluded_and_error_taxonomy.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: AOS 40-vp Strict OOF LOSO (Order 1 vs Order 2)
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.8), gridspec_kw={"width_ratios": [1.05, 1.35]})
    omap = {"E1_baseline": "#DC2626", "E2_ref_orig_cnx": "#64748B", "Order1_Fuse_then_MV": "#2563EB", "Order2_MV_then_Fuse": "#059669", "E9_CTRL": "#7C3AED"}
    in_rows = [r for r in aos_rows if r["LOSO_R25_micro"] >= 0.85]
    off_rows = [r for r in aos_rows if r["LOSO_R25_micro"] < 0.85]
    for r in in_rows:
        axes[0].scatter(r["LOSO_R25_micro"], r["AP50"], c=omap.get(r["order"], "#334155"),
                        s=105 if r["fp_budget_ok"] else 75, marker="o" if r["fp_budget_ok"] else "x",
                        edgecolors="k" if r["fp_budget_ok"] else None, linewidths=0.8, zorder=4)
    ann_aos = {
        "E1a_orig_vits": ("E1a Orig", (-44, 7)),
        "E1b_arm3_dist": ("E1b Arm3", (-56, 8)),
        "E1c_convnext": ("E1c CNX", (-46, 6)),
        "E11a_pv_prob50_mv": ("E11a PV50", (6, -11)),
        "E11c_pv_prob_max_mv": ("E11c Max", (8, -4)),
        "E11g_pv_sel_act_mv": ("E11g SelAct", (8, -4)),
        "E11b_pv_prob_w_nested_mv": ("E11b W", (-44, -12)),
        "E12a_mv_wbf": ("E12a WBF", (-48, 8)),
        "E12c_mv_loc_refine": ("E12c Loc", (6, 6)),
    }
    for r in in_rows:
        if r["exp_id"] in ann_aos:
            txt, off = ann_aos[r["exp_id"]]
            axes[0].annotate(txt, (r["LOSO_R25_micro"], r["AP50"]), xytext=off, textcoords="offset points", fontsize=7.0, fontweight="bold")
    if off_rows:
        note = "Off-scale (<0.85 R25m): " + ", ".join(f"{r['short_label'].split(':')[0]}({r['LOSO_R25_micro']:.2f})" for r in off_rows)
        axes[0].text(0.02, 0.96, note, transform=axes[0].transAxes, va="top", fontsize=6.8, color="#B91C1C",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8))
    axes[0].set_xlim(0.895, 0.996); axes[0].set_ylim(0.05, 0.72)
    axes[0].set_xlabel("AOS 40-vp LOSO Recall25 (micro)"); axes[0].set_ylabel("AOS 40-vp AP50")
    axes[0].grid(True, alpha=0.3); axes[0].set_title("AOS Recall25 vs AP50 (o=≤0.425 FP, x=>0.425)", fontweight="bold")

    ya = np.arange(len(aos_rows))
    axes[1].barh(ya - 0.25, [r["LOSO_R25_micro"] for r in aos_rows], 0.24, color="#2563EB", label="R25m")
    axes[1].barh(ya, [r["AP50"] for r in aos_rows], 0.24, color="#059669", label="AP50")
    axes[1].barh(ya + 0.25, [r["LOSO_FP25"] for r in aos_rows], 0.24, color="#EA580C", label="FP25/vp")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP")
    axes[1].set_yticks(ya); axes[1].set_yticklabels([r["short_label"] for r in aos_rows], fontsize=7.2); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.08); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("AOS 40-vp: All Arms (Order 1 E11 vs Order 2 E12)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=7.6)
    fig.suptitle("Stage 11.12H — Real AOS Zenodo 4024677 (Strict 6-Fold OOF LOSO, Non-TEST)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fn = "05_aos_40vp_order1_vs_order2.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: POP dev200 (ZS vs cal200 Recal) & Cross-Stage Benchmark Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.2))
    yp = np.arange(len(pop_zs_rows))
    axes[0].barh(yp - 0.18, [r["FP50_img"] for r in pop_zs_rows], 0.34, color="#EA580C", label="POP ZS FP50")
    axes[0].barh(yp + 0.18, [r["FP50_img"] for r in pop_rc_rows], 0.34, color="#2563EB", label="POP Recal FP50")
    axes[0].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP")
    axes[0].set_yticks(yp); axes[0].set_yticklabels([r["short_label"] for r in pop_zs_rows], fontsize=7.2); axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("POP dev200: FP50/img (ZS vs cal200 Recal)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.6)

    ir_comp = [r for r in comp_rows if r["benchmark"] == "IR_val600"]
    yc = np.arange(len(ir_comp))
    axes[1].barh(yc - 0.24, [float(r["R50"]) for r in ir_comp], 0.23, color="#2563EB", label="R50")
    axes[1].barh(yc, [float(r["AP75"]) for r in ir_comp], 0.23, color="#059669", label="AP75")
    axes[1].barh(yc + 0.24, [float(r["FP50_img"]) for r in ir_comp], 0.23, color="#EA580C", label="FP50")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP")
    axes[1].set_yticks(yc); axes[1].set_yticklabels([r["system_label"] for r in ir_comp], fontsize=7.6); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.08); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("IR val600 vs Prior Stages (11.12B/C/D/F)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=7.6)
    fig.suptitle("Stage 11.12H — POP dev200 Transfer & Prior-Benchmark Comparison", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fn = "06_pop_dev200_and_prior_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 07: Heterogeneous Compute Cost, E10 Selective Activation & Alignment
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    lbls_c = ["Single\nArm 3\n(24.5M)", "Single\nConvNeXt-T\n(30.7M)"] + [
        f"SelAct\n{r['split']}\n({float(r['activation_rate'])*100:.0f}%)" for r in sel_eff_rows
    ] + ["Dual\nAlways-On\n(55.3M)"]
    vals_c = [compute_info["single_arm3_ms"], compute_info["single_convnext_ms"]] + [
        float(r["effective_ms"]) for r in sel_eff_rows
    ] + [compute_info["dual_always_on_ms"]]
    cols_c = ["#2563EB", "#059669"] + ["#7C3AED"] * len(sel_eff_rows) + ["#DC2626"]
    bars = axes[0].bar(np.arange(len(vals_c)), vals_c, color=cols_c, width=0.58)
    for b, v in zip(bars, vals_c):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.0, fontweight="bold")
    axes[0].set_xticks(np.arange(len(lbls_c))); axes[0].set_xticklabels(lbls_c, fontsize=7.6)
    axes[0].set_ylabel("Latency (ms / image, MPS FP32)"); axes[0].set_ylim(0, max(vals_c) * 1.24)
    axes[0].grid(axis="y", alpha=0.3); axes[0].set_title(f"Heterogeneous Dual Cost (No Sharing, +{compute_info['dual_overhead_vs_arm3_pct']:.1f}%)", fontweight="bold")

    a_pairs = [f"{r['split']}\n({r['pair'].replace('_vs_', ' vs ')})" for r in align_rows if r["pair"] == "Arm3_vs_CNX"]
    a_r = [r["pixel_pearson_r"] for r in align_rows if r["pair"] == "Arm3_vs_CNX"]
    a_d = [r["fg_dice"] for r in align_rows if r["pair"] == "Arm3_vs_CNX"]
    xa = np.arange(len(a_pairs))
    axes[1].bar(xa - 0.18, a_r, 0.34, color="#2563EB", label="Pearson r")
    axes[1].bar(xa + 0.18, a_d, 0.34, color="#059669", label="FG (P≥0.30) Dice")
    axes[1].set_xticks(xa); axes[1].set_xticklabels(a_pairs, fontsize=7.5)
    axes[1].set_ylim(0, 1.08); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.0)
    axes[1].set_title("Arm 3 vs ConvNeXt-Tiny FP32 Alignment (0.0 px)", fontweight="bold")
    fig.suptitle("Stage 11.12H — Compute Overhead, Selective Activation & Complementarity Audit", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "07_compute_selact_and_alignment.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 08: Qualitative Gallery (IR val600 + AOS non-TEST)
    gal_all = list(ir_gal) + list(aos_gal)
    fig, axes = plt.subplots(len(gal_all), 4, figsize=(14.6, 3.2 * len(gal_all)))
    for ri, it in enumerate(gal_all):
        sh_im, sw_im = it["img"].shape[:2]
        ph, pw = it["pd"].shape[:2]
        sx_p, sy_p = float(pw) / max(float(sw_im), 1.0), float(ph) / max(float(sh_im), 1.0)
        gt_prob = [[b[0] * sx_p, b[1] * sy_p, b[2] * sx_p, b[3] * sy_p] for b in it["gt"]]
        axes[ri, 0].imshow(it["pd"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 0], gt_prob, "#22C55E", 1.2)
        axes[ri, 0].set_title(f"{it['title']}: Arm 3 Prob", fontsize=8.1, fontweight="bold")
        axes[ri, 1].imshow(it["pc"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 1], gt_prob, "#22C55E", 1.2)
        axes[ri, 1].set_title("ConvNeXt-Tiny Prob", fontsize=8.1, fontweight="bold")
        axes[ri, 2].imshow(it["pb"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 2], gt_prob, "#22C55E", 1.2)
        axes[ri, 2].set_title("E3/E11a 50/50 Blend", fontsize=8.1, fontweight="bold")
        axes[ri, 3].imshow(it["img"], cmap="gray")
        _dbox(axes[ri, 3], it["gt"], "#22C55E", 1.6)
        _dbox(axes[ri, 3], it["b_arm3"], "#3B82F6", 1.2, "--")
        _dbox(axes[ri, 3], it["b_blend"], "#FACC15", 1.4)
        axes[ri, 3].set_title(f"G=GT B--=Arm3({len(it['b_arm3'])}) Y=50/50({len(it['b_blend'])})", fontsize=8.0, fontweight="bold")
        for c in range(4):
            axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12H — Qualitative FP32 ProbMaps & Fusion Gallery (IR val600 & AOS Non-TEST)", fontsize=11.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_qualitative_fusion_gallery.png"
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
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12h_sat_convnext_fusion.json")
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

    out_dir = art_root / "outputs/stage11_12h_sat_convnext_fusion"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12h"
    for d in (out_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/9] Verifying 17 preserved workbooks, bibs (225/237), 8 decoder ckpts & strict OOF mapping...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    orig_sha = sha256_file(art_root / ck["vits16_orig_ckpt_rel"])
    assert orig_sha == ck["vits16_orig_ckpt_sha256"], orig_sha
    cnx_sha = sha256_file(art_root / ck["convnext_ckpt_rel"])
    assert cnx_sha == ck["convnext_ckpt_sha256"], cnx_sha
    arm3_shas: dict[str, str] = {}
    oof_assign = {s: s for s in POSITIVE_AOS_SCENES}
    verify_oof_fold_assignment(oof_assign)
    for sc in POSITIVE_AOS_SCENES:
        got = sha256_file(art_root / ck["arm3_oof_ckpts_rel"][sc])
        assert got == ck["arm3_oof_ckpts_sha256"][sc], f"Arm 3 {sc} SHA mismatch"
        arm3_shas[sc] = got

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12h_sat_convnext_fusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12h",
            tags=("publication", "stage-11-12h", "sat-distill", "arm3", "convnext-tiny", "thermal-fusion"),
        ),
        config={
            "stage": "11.12H", "device": str(device), "retraining_executed": False,
            "frozen_winner_changed": False, "protected_test_accessed": False,
            "oof_assignment_verified": True, "fp_budget": cfg["fusion_grids"]["fp_budget"],
        },
        job_type="fusion_eval",
    )

    try:
        from forestpersons.segmentation.convnext_dino_unet import load_convnext_dino_unet_checkpoint
        from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
        from scripts.run_phase16c6_dino_unet_thermal import ThermalMaskDataset
        from scripts.run_phase16c7_dino_unet_calibration import load_eval_gt_with_sequences

        pc = cfg["prob_caches"]
        print("[1/9] Loading all 15 exact FP32 probability-map caches (zero retraining)...", flush=True)
        ir_cal_o = _load_ir_npz(art_root / pc["vits_ir_cal_rel"])
        ir_val_o = _load_ir_npz(art_root / pc["vits_ir_val_rel"])
        ir_cal_d = _load_keyed_probs_npz(art_root / pc["arm3_ir_cal_rel"])
        ir_val_d = _load_keyed_probs_npz(art_root / pc["arm3_ir_val_rel"])
        ir_cal_c = _load_ir_npz(art_root / pc["cnx_ir_cal_rel"])
        ir_val_c = _load_ir_npz(art_root / pc["cnx_ir_val_rel"])

        pop_cal_o = _load_keyed_probs_npz(art_root / pc["vits_pop_cal_rel"])
        pop_dev_o = _load_keyed_probs_npz(art_root / pc["vits_pop_dev_rel"])
        pop_cal_d = _load_keyed_probs_npz(art_root / pc["arm3_pop_cal_rel"])
        pop_dev_d = _load_keyed_probs_npz(art_root / pc["arm3_pop_dev_rel"])
        pop_cal_c = _load_keyed_probs_npz(art_root / pc["cnx_pop_cal_rel"])
        pop_dev_c = _load_keyed_probs_npz(art_root / pc["cnx_pop_dev_rel"])

        aos_o_raw = _load_keyed_probs_npz(art_root / pc["vits_aos_rel"])
        aos_d_raw = _load_keyed_probs_npz(art_root / pc["arm3_aos_oof_rel"])
        aos_c_raw = _load_keyed_probs_npz(art_root / pc["cnx_aos_rel"])

        # Datasets & GT
        ir_root = art_root / cfg["datasets"]["ir_dataset_rel"]
        cal_iids, cal_gt_i, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_iids, val_gt_i, _, val_seq_i = load_eval_gt_with_sequences(ir_root, "val")
        ir_cal_ids = [str(x) for x in cal_iids]
        ir_val_ids = [str(x) for x in val_iids]
        ir_cal_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in cal_gt_i.items()}
        ir_val_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in val_gt_i.items()}
        ir_val_seq = {str(k): str(v) for k, v in val_seq_i.items()}

        va_ds = ThermalMaskDataset(ir_root, "val", mask_mode="box_mask", training=False, seed=20261210)
        ir_val_gray: dict[str, np.ndarray] = {}
        sample_ir_tensor = None
        for i in range(len(va_ds)):
            it = va_ds[i]
            if sample_ir_tensor is None:
                sample_ir_tensor = it["image"].unsqueeze(0)
            ir_val_gray[str(int(it["image_id"]))] = it["image"].numpy()[0]

        pop_cal = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_cal_split"])
        pop_dev = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_dev_split"])

        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12h_split_allowed(str(v["split"]), str(v["scene"]))
        src_keys = sorted(th_frame_u8.keys())
        assert aos_d_raw["keys"] == src_keys, "arm3_aos_oof_fp32 keys do not match exact 564 sorted src_keys!"
        p_orig_aos = subset_aos_probs_by_keys(aos_o_raw["probs"], aos_o_raw["keys"], src_keys)
        p_arm3_aos = aos_d_raw["probs"].astype(np.float32)
        p_cnx_aos = subset_aos_probs_by_keys(aos_c_raw["probs"], aos_c_raw["keys"], src_keys)
        del aos_o_raw, aos_c_raw

        # [2/9] Spatial Alignment & Complementarity Audit
        print("[2/9] Verifying FP32 spatial alignment across Arm3-CNX and Orig-CNX on all 5 splits...", flush=True)
        align_rows = [
            verify_pair_alignment_record("Arm3_vs_CNX", "IR_cal100", ir_cal_d["probs"], ir_cal_d["keys"], ir_cal_c["probs"], ir_cal_c["keys"], sizes_a=ir_cal_o["sizes"], sizes_b=ir_cal_c["sizes"]),
            verify_pair_alignment_record("Arm3_vs_CNX", "IR_val600", ir_val_d["probs"], ir_val_d["keys"], ir_val_c["probs"], ir_val_c["keys"], sizes_a=ir_val_o["sizes"], sizes_b=ir_val_c["sizes"]),
            verify_pair_alignment_record("Arm3_vs_CNX", "AOS_564_src", p_arm3_aos, src_keys, p_cnx_aos, src_keys),
            verify_pair_alignment_record("Arm3_vs_CNX", "POP_cal200", pop_cal_d["probs"], pop_cal_d["keys"], pop_cal_c["probs"], pop_cal_c["keys"], sizes_a=pop_cal["sizes"], sizes_b=pop_cal["sizes"]),
            verify_pair_alignment_record("Arm3_vs_CNX", "POP_dev200", pop_dev_d["probs"], pop_dev_d["keys"], pop_dev_c["probs"], pop_dev_c["keys"], sizes_a=pop_dev["sizes"], sizes_b=pop_dev["sizes"]),
            verify_pair_alignment_record("Orig_vs_CNX", "IR_cal100", ir_cal_o["probs"], ir_cal_o["keys"], ir_cal_c["probs"], ir_cal_c["keys"], sizes_a=ir_cal_o["sizes"], sizes_b=ir_cal_c["sizes"]),
            verify_pair_alignment_record("Orig_vs_CNX", "IR_val600", ir_val_o["probs"], ir_val_o["keys"], ir_val_c["probs"], ir_val_c["keys"], sizes_a=ir_val_o["sizes"], sizes_b=ir_val_c["sizes"]),
            verify_pair_alignment_record("Orig_vs_CNX", "AOS_564_src", p_orig_aos, src_keys, p_cnx_aos, src_keys),
            verify_pair_alignment_record("Orig_vs_CNX", "POP_cal200", pop_cal_o["probs"], pop_cal_o["keys"], pop_cal_c["probs"], pop_cal_c["keys"], sizes_a=pop_cal["sizes"], sizes_b=pop_cal["sizes"]),
            verify_pair_alignment_record("Orig_vs_CNX", "POP_dev200", pop_dev_o["probs"], pop_dev_o["keys"], pop_dev_c["probs"], pop_dev_c["keys"], sizes_a=pop_dev["sizes"], sizes_b=pop_dev["sizes"]),
        ]
        for ar in align_rows[:5]:
            print(f"  [align] {ar['pair']:12s} {ar['split']:12s} | r={ar['pixel_pearson_r']:.4f} | fg_dice={ar['fg_dice']:.4f} | a_only={ar['model_a_only_fg_px']} | b_only={ar['model_b_only_fg_px']}", flush=True)

        # [3/9] Honest Heterogeneous Dual-Backbone Compute Benchmark
        print("[3/9] Benchmarking heterogeneous Arm3 (ViT-S) + ConvNeXt-Tiny MPS FP32 latency...", flush=True)
        arm3_m, _ = build_dino_unet_from_spec("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        pl_a3 = torch.load(art_root / ck["arm3_oof_ckpts_rel"][ck["representative_non_aos_fold"]], map_location="cpu", weights_only=False)
        arm3_m.load_trainable_state_dict(pl_a3["trainable_state"] if "trainable_state" in pl_a3 else pl_a3)
        arm3_m.to(device).eval()

        cnx_m, _ = load_convnext_dino_unet_checkpoint(
            art_root / ck["convnext_ckpt_rel"], device=device, local_files_only=args.local_files_only, verify_cache=False
        )
        compute_info = measure_heterogeneous_dual_compute(arm3_m, cnx_m, sample_ir_tensor, device, n_warmup=6, n_iters=30)
        print(f"  [compute] arm3={compute_info['single_arm3_ms']:.2f} ms | cnx={compute_info['single_convnext_ms']:.2f} ms | dual_always_on={compute_info['dual_always_on_ms']:.2f} ms (+{compute_info['dual_overhead_vs_arm3_pct']:.1f}%, no sharing)", flush=True)
        del arm3_m, cnx_m
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # [4/9] Primary: ForestPersonsIR val600 + Separate POP dev200 ZS & Recal
        print("[4/9] Running E1-E10 + controls on ForestPersonsIR val600 (primary) & POP dev200...", flush=True)
        ir_cal_po = {k: ir_cal_o["probs"][i] for i, k in enumerate(ir_cal_o["keys"])}
        ir_cal_pd = {k: ir_cal_d["probs"][i] for i, k in enumerate(ir_cal_d["keys"])}
        ir_cal_pc = {k: ir_cal_c["probs"][i] for i, k in enumerate(ir_cal_c["keys"])}
        ir_val_po = {k: ir_val_o["probs"][i] for i, k in enumerate(ir_val_o["keys"])}
        ir_val_pd = {k: ir_val_d["probs"][i] for i, k in enumerate(ir_val_d["keys"])}
        ir_val_pc = {k: ir_val_c["probs"][i] for i, k in enumerate(ir_val_c["keys"])}
        ir_cal_sz = dict(zip(ir_cal_o["keys"], ir_cal_o["sizes"]))
        ir_val_sz = dict(zip(ir_val_o["keys"], ir_val_o["sizes"]))

        ir_rows, ir_ev_map, ir_vis_rows, ir_decomp_rows, ir_sel_rates, w_sweep_rows = _run_single_frame_suite(
            "ForestPersonsIR_val600",
            cal_ids=ir_cal_ids, cal_gt=ir_cal_gt, cal_po=ir_cal_po, cal_pd=ir_cal_pd, cal_pc=ir_cal_pc, cal_sizes=ir_cal_sz,
            eval_ids=ir_val_ids, eval_gt=ir_val_gt, eval_po=ir_val_po, eval_pd=ir_val_pd, eval_pc=ir_val_pc, eval_sizes=ir_val_sz,
            eval_groups=ir_val_seq, cfg=cfg, use_fixed_a64_thr=True, gray_by_id=ir_val_gray,
        )
        # Verify exact historical baselines on IR val600
        exp = cfg["expected_baselines"]
        assert abs(ir_ev_map["E1a_orig_vits"]["R50"] - exp["ir_orig_R50"]) < 0.002, ir_ev_map["E1a_orig_vits"]
        assert abs(ir_ev_map["E1a_orig_vits"]["AP75"] - exp["ir_orig_AP75"]) < 0.004, ir_ev_map["E1a_orig_vits"]
        assert abs(ir_ev_map["E1b_arm3_dist"]["R50"] - exp["ir_arm3_R50"]) < 0.002, ir_ev_map["E1b_arm3_dist"]
        assert abs(ir_ev_map["E1b_arm3_dist"]["AP75"] - exp["ir_arm3_AP75"]) < 0.004, ir_ev_map["E1b_arm3_dist"]
        assert abs(ir_ev_map["E1c_convnext"]["R50"] - exp["ir_cnx_R50"]) < 0.002, ir_ev_map["E1c_convnext"]
        assert abs(ir_ev_map["E1c_convnext"]["AP75"] - exp["ir_cnx_AP75"]) < 0.004, ir_ev_map["E1c_convnext"]
        assert abs(ir_ev_map["E2_ref_orig_cnx_prob50"]["R50"] - exp["ir_e2_orig_cnx_R50"]) < 0.002, ir_ev_map["E2_ref_orig_cnx_prob50"]
        assert abs(ir_ev_map["E2_ref_orig_cnx_prob50"]["AP75"] - exp["ir_e2_orig_cnx_AP75"]) < 0.004, ir_ev_map["E2_ref_orig_cnx_prob50"]
        assert abs(ir_ev_map["E2_ref_orig_cnx_prob50"]["FP50_img"] - exp["ir_e2_orig_cnx_FP50"]) < 0.002, ir_ev_map["E2_ref_orig_cnx_prob50"]
        print(f"  [IR VERIFIED] E1a={ir_ev_map['E1a_orig_vits']['R50']:.4f}/{ir_ev_map['E1a_orig_vits']['AP75']:.4f} | E1b={ir_ev_map['E1b_arm3_dist']['R50']:.4f}/{ir_ev_map['E1b_arm3_dist']['AP75']:.4f} | E1c={ir_ev_map['E1c_convnext']['R50']:.4f}/{ir_ev_map['E1c_convnext']['AP75']:.4f} | E2={ir_ev_map['E2_ref_orig_cnx_prob50']['R50']:.4f}/{ir_ev_map['E2_ref_orig_cnx_prob50']['AP75']:.4f}/{ir_ev_map['E2_ref_orig_cnx_prob50']['FP50_img']:.4f}", flush=True)
        for eid in ("E3_arm3_cnx_prob50", "E4_arm3_cnx_prob_w", "E4b_arm3_cnx_prob_geom", "E5_arm3_cnx_prob_max", "E6_arm3_cnx_wbf", "E7_arm3_primary_cnx_rescue", "E8_arm3_cnx_loc_refine", "E9_CTRL_agree_arm3_cnx", "E10a_sel_act_prob_arm3_cnx"):
            r = ir_ev_map[eid]
            print(f"  [IR] {eid:28s} | R50={r['R50']:.4f} | AP75={r['AP75']:.4f} | F1={r['F1_50']:.4f} | FP50={r['FP50_img']:.4f} | ok={r['fp_budget_ok']}", flush=True)

        # POP dev200 (TWO strictly separate suites: ZS a64 & cal200 Recalibrated)
        pop_cal_po = {k: pop_cal_o["probs"][i] for i, k in enumerate(pop_cal_o["keys"])}
        pop_cal_pd = {k: pop_cal_d["probs"][i] for i, k in enumerate(pop_cal_d["keys"])}
        pop_cal_pc = {k: pop_cal_c["probs"][i] for i, k in enumerate(pop_cal_c["keys"])}
        pop_dev_po = {k: pop_dev_o["probs"][i] for i, k in enumerate(pop_dev_o["keys"])}
        pop_dev_pd = {k: pop_dev_d["probs"][i] for i, k in enumerate(pop_dev_d["keys"])}
        pop_dev_pc = {k: pop_dev_c["probs"][i] for i, k in enumerate(pop_dev_c["keys"])}
        pop_cal_sz = dict(zip(pop_cal["keys"], pop_cal["sizes"]))
        pop_dev_sz = dict(zip(pop_dev["keys"], pop_dev["sizes"]))

        pop_zs_rows, pop_zs_map, pop_zs_vis, _, pop_zs_sel, _ = _run_single_frame_suite(
            "POP_dev200_ZS_a64",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_po=pop_cal_po, cal_pd=pop_cal_pd, cal_pc=pop_cal_pc, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_po=pop_dev_po, eval_pd=pop_dev_pd, eval_pc=pop_dev_pc, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=True,
        )
        pop_rc_rows, pop_rc_map, pop_rc_vis, _, pop_rc_sel, _ = _run_single_frame_suite(
            "POP_dev200_Recal_cal200",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_po=pop_cal_po, cal_pd=pop_cal_pd, cal_pc=pop_cal_pc, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_po=pop_dev_po, eval_pd=pop_dev_pd, eval_pc=pop_dev_pc, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=False,
        )

        # [5/9] Secondary: AOS Zenodo 4024677 (40 non-TEST vps, strict 6-fold OOF LOSO)
        print("[5/9] Running E1-E12 (Order 1 E11 & Order 2 E12) on AOS 40-vp strict OOF LOSO...", flush=True)
        fg = cfg["fusion_grids"]
        fp_b = float(fg["fp_budget"])
        sel_prot_aos = float(fg["sel_act_protect_aos"])
        src_po_d = {k: p_orig_aos[i] for i, k in enumerate(src_keys)}
        src_pd_d = {k: p_arm3_aos[i] for i, k in enumerate(src_keys)}
        src_pc_d = {k: p_cnx_aos[i] for i, k in enumerate(src_keys)}
        aos_sz = {k: (512, 512) for k in src_keys}
        emp_vps = [v for v in vp_list if v["is_empty"]]

        src_do = extract_dets_from_prob_dict(src_po_d, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_dd = extract_dets_from_prob_dict(src_pd_d, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_dc = extract_dets_from_prob_dict(src_pc_d, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")

        mv_o = _build_mv_from_src_dets(vp_list, K, src_do, conf_floor=0.50, rescue_thr=0.995)
        mv_d = _build_mv_from_src_dets(vp_list, K, src_dd, conf_floor=0.50, rescue_thr=0.995)
        mv_c = _build_mv_from_src_dets(vp_list, K, src_dc, conf_floor=0.50, rescue_thr=0.995)
        mv_od = {k: _preds_to_dicts(v) for k, v in mv_o.items()}
        mv_dd = {k: _preds_to_dicts(v) for k, v in mv_d.items()}
        mv_cd = {k: _preds_to_dicts(v) for k, v in mv_c.items()}

        ev_o0 = evaluate_40vp_dual_loso(vp_list, mv_o, fp_budget=fp_b)
        assert abs(ev_o0["LOSO_R25_micro"] - exp["aos_orig_R25_micro"]) < 0.002, ev_o0
        assert abs(ev_o0["LOSO_R25_macro"] - exp["aos_orig_R25_macro"]) < 0.002, ev_o0
        assert abs(ev_o0["FROC25_0425"] - exp["aos_orig_FROC25"]) < 0.002, ev_o0
        assert abs(ev_o0["AP50"] - exp["aos_orig_AP50"]) < 0.004, ev_o0
        ev_d0 = evaluate_40vp_dual_loso(vp_list, mv_d, fp_budget=fp_b)
        assert abs(ev_d0["LOSO_R25_micro"] - exp["aos_arm3_R25_micro"]) < 0.003, ev_d0
        assert abs(ev_d0["AP50"] - exp["aos_arm3_AP50"]) < 0.005, ev_d0
        ev_c0 = evaluate_40vp_dual_loso(vp_list, mv_c, fp_budget=fp_b)
        assert abs(ev_c0["LOSO_R25_micro"] - exp["aos_cnx_R25_micro"]) < 0.003, ev_c0
        print(f"  [AOS VERIFIED] E1a={ev_o0['LOSO_R25_micro']:.4f}/{ev_o0['AP50']:.4f} | E1b={ev_d0['LOSO_R25_micro']:.4f}/{ev_d0['AP50']:.4f} | E1c={ev_c0['LOSO_R25_micro']:.4f}/{ev_c0['AP50']:.4f}", flush=True)

        aos_rows: list[dict[str, Any]] = []
        aos_ev_map: dict[str, dict[str, Any]] = {}
        aos_scene_rows: list[dict[str, Any]] = []
        nested_cal_rows: list[dict[str, Any]] = []
        aos_sel_rates: dict[str, float] = {}
        all_vps_s = [str(v["vp_id"]) for v in vp_list]
        flat_gt_aos = [g for v in vp_list for g in v["gts"]]
        gt_by_vp = {str(v["vp_id"]): v["gts"] for v in vp_list}

        def _reg_aos(eid: str, lbl: str, order: str, preds_map: Mapping[str, Sequence[EvaluationPrediction]], note: str = "", act_rate: float | None = None) -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(vp_list, preds_map, baseline_op_preds=ev_d0["op_preds"], fp_budget=fp_b)
            aos_ev_map[eid] = ev
            su = evaluate_sar_detection_suite(flat_gt_aos, [p for vid in all_vps_s for p in preds_map.get(vid, [])], all_vps_s, confidence_threshold=0.99, fp_budgets=(fp_b,))
            aud25 = compute_small_and_occluded_recall_audit(all_vps_s, gt_by_vp, ev["op_preds"], iou_thr=0.25)
            aos_rows.append({
                "exp_id": eid, "short_label": lbl, "order": order,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "LOSO_R50": ev["LOSO_R50"], "LOSO_R75": round(float(su["operating_by_iou"]["iou75"]["recall"]), 4),
                "LOSO_P25_micro": ev["LOSO_P25_micro"], "LOSO_F1_25": ev["LOSO_F1_25"],
                "LOSO_FP25": ev["LOSO_FP25"], "fp_budget_ok": ev["fp_budget_ok"],
                "empty_FP": ev["empty_FP"], "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"],
                "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "mean_matched_iou25": ev["mean_matched_iou25"], "ctr_err_px": ev["ctr_err_px"],
                "tp25_gained_vs_arm3": ev["decomp"]["tp_rescued_vs_A"],
                "tp25_lost_vs_arm3": ev["decomp"]["th_lost_vs_A"],
                "fp_net_delta_vs_arm3": ev["decomp"]["fp_net_delta"],
                "R25_small": aud25["R_small"] if aud25["R_small"] is not None else "",
                "n_gt_small": aud25["n_gt_small"],
                "act_rate": round(act_rate, 4) if act_rate is not None else "",
                "params": note,
            })
            for sc in POS_SCENES:
                aos_scene_rows.append({"exp_id": eid, "short_label": lbl, "scene": sc, **ev["per_scene"][sc]})
            return ev

        _reg_aos("E1a_orig_vits", "E1a: Orig ViT-S MR-25", "E1_baseline", mv_o, "single_16c7")
        _reg_aos("E1b_arm3_dist", "E1b: Arm 3 OOF MR-25", "E1_baseline", mv_d, "strict_oof_O1..O6")
        _reg_aos("E1c_convnext", "E1c: ConvNeXt-Tiny MR-25", "E1_baseline", mv_c, "single_cnx")

        # E2 matched Orig + CNX AOS controls
        pb_oc50 = {fk: blend_prob_maps_fp32(src_po_d[fk], src_pc_d[fk], mode="weighted", w_vits=0.50) for fk in src_keys}
        _reg_aos("E2_ref_orig_cnx_pv50", "E2 Ref: Orig+CNX PV50→MV", "E2_ref_orig_cnx",
                 _build_mv_from_src_dets(vp_list, K, extract_dets_from_prob_dict(pb_oc50, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")), "ref_11_12b_E9b")
        _reg_aos("E2b_ref_orig_cnx_mv_wbf", "E2b Ref: Orig+CNX MV→WBF", "E2_ref_orig_cnx",
                 {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_od[str(v["vp_id"])], mv_cd[str(v["vp_id"])], method="wbf", w_vits=0.50, iou_match=0.25, center_tol_px=18.0)) for v in vp_list}, "ref_11_12b_E8b")

        # E11: Order 1 — Per-view fusion -> canonical MR-25
        for eid, lbl, mode, kw in [
            ("E11a_pv_prob50_mv", "E11a [F→MV]: Prob 50/50", "weighted", {"w_vits": 0.50}),
            ("E11a2_pv_prob_geom_mv", "E11a2 [F→MV]: GeomMean", "geom_mean", {"w_vits": 0.50}),
            ("E11c_pv_prob_max_mv", "E11c [F→MV]: Prob Max", "max", {"w_vits": 0.50}),
        ]:
            pm = {fk: blend_prob_maps_fp32(src_pd_d[fk], src_pc_d[fk], mode=mode, **kw) for fk in src_keys}
            dets = extract_dets_from_prob_dict(pm, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", _build_mv_from_src_dets(vp_list, K, dets), f"mode={mode}")

        # E11b: Strict 5-scene nested LOSO weighted prob blend
        pb_grid_mv: dict[float, dict[str, list[EvaluationPrediction]]] = {}
        for w in fg["prob_weights_arm3"]:
            pmw = {fk: blend_prob_maps_fp32(src_pd_d[fk], src_pc_d[fk], mode="weighted", w_vits=float(w)) for fk in src_keys}
            dw = extract_dets_from_prob_dict(pmw, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            pb_grid_mv[float(w)] = _build_mv_from_src_dets(vp_list, K, dw)
        e11b_preds: dict[str, list[EvaluationPrediction]] = {}
        for held_sc in POSITIVE_AOS_SCENES:
            res_n = select_nested_loso_params_aos(
                held_sc,
                [{"w_arm3": float(w)} for w in fg["prob_weights_arm3"]],
                lambda p, devs: _eval_aos_subset(vp_list, pb_grid_mv[float(p["w_arm3"])], devs, fp_budget=fp_b),
                objective="prob_blend_r25_ap50",
                fp_budget=fp_b,
            )
            nested_cal_rows.append({"exp_id": "E11b_pv_prob_w_nested_mv", "held_out_scene": held_sc, "dev_scenes": res_n["dev_scenes"], "feasible": res_n["feasible"], "chosen_params": str(res_n["params"]), **res_n["dev_metrics"]})
            ws = float(res_n["params"]["w_arm3"])
            for v in vp_list:
                if v["scene"] == held_sc:
                    e11b_preds[str(v["vp_id"])] = pb_grid_mv[ws][str(v["vp_id"])]
        for v in emp_vps:
            e11b_preds[str(v["vp_id"])] = pb_grid_mv[0.50][str(v["vp_id"])]
        _reg_aos("E11b_pv_prob_w_nested_mv", "E11b [F→MV]: Prob W (Nested)", "Order1_Fuse_then_MV", e11b_preds, "nested_5scene_loso")

        for eid, lbl, meth, kw, cf in [
            ("E11d_pv_wbf_mv", "E11d [F→MV]: PV WBF (0.50)", "wbf", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}, 0.40),
            ("E11e_pv_rescue_mv", "E11e [F→MV]: PV Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "loc_w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
            ("E11f_pv_loc_refine_mv", "E11f [F→MV]: PV LocRef", "loc_refine", {"loc_w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
            ("E11h_CTRL_pv_agree_mv", "E11h CTRL [F→MV]: Agree", "agree_only_ctrl", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
        ]:
            dets = {fk: fuse_thermal_pair_frame(src_dd[fk], src_dc[fk], method=meth, **kw) for fk in src_keys}
            _reg_aos(eid, lbl, ("E9_CTRL" if "CTRL" in eid else "Order1_Fuse_then_MV"), _build_mv_from_src_dets(vp_list, K, dets, conf_floor=cf), str(kw))

        # E11g: Per-view Selective ConvNeXt activation -> MR-25
        pv_sel_dets: dict[str, list[dict[str, Any]]] = {}
        n_act_pv = 0
        for fk in src_keys:
            out_s, act, _ = fuse_selective_activation_frame(
                src_pd_d[fk], src_pc_d[fk], src_dd[fk], src_dc[fk],
                mode="prob_blend", w_vits=0.50, orig_size=(512, 512), protect_thr=sel_prot_aos, rescue_floor=0.99,
            )
            if act:
                n_act_pv += 1
            pv_sel_dets[fk] = out_s
        ar_pv = n_act_pv / max(len(src_keys), 1)
        aos_sel_rates["E11g_pv_sel_act_mv"] = ar_pv
        _reg_aos("E11g_pv_sel_act_mv", f"E11g [F→MV]: SelAct ({ar_pv*100:.1f}%)", "Order1_Fuse_then_MV",
                 _build_mv_from_src_dets(vp_list, K, pv_sel_dets), f"protect={sel_prot_aos},act={ar_pv:.4f}", act_rate=ar_pv)

        # E12: Order 2 — Independent MR-25 -> post-consensus fusion
        for eid, lbl, meth, kw in [
            ("E12a_mv_wbf", "E12a [MV→F]: WBF (0.50)", "wbf", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E12b_mv_rescue", "E12b [MV→F]: Arm3+Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "loc_w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E12c_mv_loc_refine", "E12c [MV→F]: LocRef (0.50)", "loc_refine", {"loc_w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E12d_mv_sel_act", "E12d [MV→F]: SelAct", "selective_low_conf", {"protect_thr": sel_prot_aos, "rescue_floor": 0.99, "loc_w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E12e_CTRL_mv_agree", "E12e CTRL [MV→F]: Agree", "agree_only_ctrl", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
        ]:
            pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_dd[str(v["vp_id"])], mv_cd[str(v["vp_id"])], method=meth, **kw)) for v in vp_list}
            _reg_aos(eid, lbl, ("E9_CTRL" if "CTRL" in eid else "Order2_MV_then_Fuse"), pm, str(kw))

        # Matched Orig+CNX Order 2 agreement control
        _reg_aos("E12f_ref_mv_agree_orig_cnx", "E12f Ref: Orig∧CNX Agree", "E2_ref_orig_cnx",
                 {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_od[str(v["vp_id"])], mv_cd[str(v["vp_id"])], method="agree_only_ctrl", w_vits=0.50, iou_match=0.25, center_tol_px=18.0)) for v in vp_list}, "ref_11_12b_E10")

        # Selective activation effective latency table
        sel_eff_rows: list[dict[str, Any]] = []
        for split_lbl, eid, ar in [
            ("IR_val600", "E10a_sel_act_prob_arm3_cnx", ir_sel_rates["E10a_sel_act_prob_arm3_cnx"]),
            ("POP_dev200_ZS", "E10a_sel_act_prob_arm3_cnx", pop_zs_sel["E10a_sel_act_prob_arm3_cnx"]),
            ("AOS_564_src", "E11g_pv_sel_act_mv", ar_pv),
        ]:
            lat = compute_effective_latency(compute_info["single_arm3_ms"], compute_info["single_convnext_ms"], ar)
            sel_eff_rows.append({"split": split_lbl, "exp_id": eid, **lat, "always_on_measured_ms": compute_info["dual_always_on_ms"]})

        # Prior Benchmark Comparison CSV (verified from archived Stage 11.12B/C/D/F CSVs!)
        b_ir = {r["exp_id"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_12b/ir_val600_experiments_1_to_10.csv")}
        c_ir = {r["exp_id"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_12c/ir_val600_experiments_1_to_10.csv")}
        d_ir = {r["arm_id"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_12d/ir_val600_distillation_arms.csv")}
        f_aos = {r["exp_id"]: r for r in _read_csv(_REPO_ROOT / "docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv")}
        def _f(v: Any) -> float:
            return round(float(v), 5)

        def _b(v: Any) -> bool:
            return v if isinstance(v, bool) else str(v).strip().lower() == "true"

        comp_rows: list[dict[str, Any]] = [
            {"benchmark": "IR_val600", "stage": "11.12B", "system_label": "11.12B E6a/b: Orig+CNX 50/50", "R50": _f(b_ir["E6b_prob_equal50"]["R50"]), "AP50": _f(b_ir["E6b_prob_equal50"]["AP50"]), "AP75": _f(b_ir["E6b_prob_equal50"]["AP75"]), "F1_50": _f(b_ir["E6b_prob_equal50"]["F1_50"]), "FP50_img": _f(b_ir["E6b_prob_equal50"]["FP50_img"]), "budget_ok": _b(b_ir["E6b_prob_equal50"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12B", "system_label": "11.12B E10: Orig∧CNX Agree CTRL", "R50": _f(b_ir["E10_CTRL_agree_only"]["R50"]), "AP50": _f(b_ir["E10_CTRL_agree_only"]["AP50"]), "AP75": _f(b_ir["E10_CTRL_agree_only"]["AP75"]), "F1_50": _f(b_ir["E10_CTRL_agree_only"]["F1_50"]), "FP50_img": _f(b_ir["E10_CTRL_agree_only"]["FP50_img"]), "budget_ok": _b(b_ir["E10_CTRL_agree_only"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12C", "system_label": "11.12C E4a: ViT-S+SAT WBF", "R50": _f(c_ir["E4a_wbf_vits_sat"]["R50"]), "AP50": _f(c_ir["E4a_wbf_vits_sat"]["AP50"]), "AP75": _f(c_ir["E4a_wbf_vits_sat"]["AP75"]), "F1_50": _f(c_ir["E4a_wbf_vits_sat"]["F1_50"]), "FP50_img": _f(c_ir["E4a_wbf_vits_sat"]["FP50_img"]), "budget_ok": _b(c_ir["E4a_wbf_vits_sat"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12C", "system_label": "11.12C E7c: ViT-S+SAT Prob Max", "R50": _f(c_ir["E7c_prob_max_sat"]["R50"]), "AP50": _f(c_ir["E7c_prob_max_sat"]["AP50"]), "AP75": _f(c_ir["E7c_prob_max_sat"]["AP75"]), "F1_50": _f(c_ir["E7c_prob_max_sat"]["F1_50"]), "FP50_img": _f(c_ir["E7c_prob_max_sat"]["FP50_img"]), "budget_ok": _b(c_ir["E7c_prob_max_sat"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12D", "system_label": "11.12D Arm 3: SAT→ViT-S (O6)", "R50": _f(d_ir["arm3_sat_feat_kd"]["R50"]), "AP50": _f(d_ir["arm3_sat_feat_kd"]["AP50"]), "AP75": _f(d_ir["arm3_sat_feat_kd"]["AP75"]), "F1_50": _f(d_ir["arm3_sat_feat_kd"]["F1_50"]), "FP50_img": _f(d_ir["arm3_sat_feat_kd"]["FP50_img"]), "budget_ok": _b(d_ir["arm3_sat_feat_kd"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12H", "system_label": "11.12H E3: Arm3+CNX 50/50", "R50": _f(ir_ev_map["E3_arm3_cnx_prob50"]["R50"]), "AP50": _f(ir_ev_map["E3_arm3_cnx_prob50"]["AP50"]), "AP75": _f(ir_ev_map["E3_arm3_cnx_prob50"]["AP75"]), "F1_50": _f(ir_ev_map["E3_arm3_cnx_prob50"]["F1_50"]), "FP50_img": _f(ir_ev_map["E3_arm3_cnx_prob50"]["FP50_img"]), "budget_ok": _b(ir_ev_map["E3_arm3_cnx_prob50"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12H", "system_label": "11.12H E5: Arm3+CNX Prob Max", "R50": _f(ir_ev_map["E5_arm3_cnx_prob_max"]["R50"]), "AP50": _f(ir_ev_map["E5_arm3_cnx_prob_max"]["AP50"]), "AP75": _f(ir_ev_map["E5_arm3_cnx_prob_max"]["AP75"]), "F1_50": _f(ir_ev_map["E5_arm3_cnx_prob_max"]["F1_50"]), "FP50_img": _f(ir_ev_map["E5_arm3_cnx_prob_max"]["FP50_img"]), "budget_ok": _b(ir_ev_map["E5_arm3_cnx_prob_max"]["fp_budget_ok"])},
            {"benchmark": "IR_val600", "stage": "11.12H", "system_label": "11.12H E9 CTRL: Arm3∧CNX Agree", "R50": _f(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["R50"]), "AP50": _f(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["AP50"]), "AP75": _f(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["AP75"]), "F1_50": _f(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["F1_50"]), "FP50_img": _f(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["FP50_img"]), "budget_ok": _b(ir_ev_map["E9_CTRL_agree_arm3_cnx"]["fp_budget_ok"])},
            {"benchmark": "AOS_40vp", "stage": "11.12F", "system_label": "11.12F E12a: Orig+Arm3 [MV→Ref]", "R50": _f(f_aos["E12a_postmv_nested"]["LOSO_R50"]), "AP50": _f(f_aos["E12a_postmv_nested"]["AP50"]), "AP75": _f(f_aos["E12a_postmv_nested"]["AP75"]), "F1_50": _f(f_aos["E12a_postmv_nested"]["LOSO_F1_25"]), "FP50_img": _f(f_aos["E12a_postmv_nested"]["LOSO_FP25"]), "budget_ok": _b(f_aos["E12a_postmv_nested"]["fp_budget_ok"])},
            {"benchmark": "AOS_40vp", "stage": "11.12H", "system_label": "11.12H E11a: Arm3+CNX PV50→MV", "R50": _f(aos_ev_map["E11a_pv_prob50_mv"]["LOSO_R50"]), "AP50": _f(aos_ev_map["E11a_pv_prob50_mv"]["AP50"]), "AP75": _f(aos_ev_map["E11a_pv_prob50_mv"]["AP75"]), "F1_50": _f(aos_ev_map["E11a_pv_prob50_mv"]["LOSO_F1_25"]), "FP50_img": _f(aos_ev_map["E11a_pv_prob50_mv"]["LOSO_FP25"]), "budget_ok": _b(aos_ev_map["E11a_pv_prob50_mv"]["fp_budget_ok"])},
            {"benchmark": "AOS_40vp", "stage": "11.12H", "system_label": "11.12H E11c: Arm3+CNX Max→MV", "R50": _f(aos_ev_map["E11c_pv_prob_max_mv"]["LOSO_R50"]), "AP50": _f(aos_ev_map["E11c_pv_prob_max_mv"]["AP50"]), "AP75": _f(aos_ev_map["E11c_pv_prob_max_mv"]["AP75"]), "F1_50": _f(aos_ev_map["E11c_pv_prob_max_mv"]["LOSO_F1_25"]), "FP50_img": _f(aos_ev_map["E11c_pv_prob_max_mv"]["LOSO_FP25"]), "budget_ok": _b(aos_ev_map["E11c_pv_prob_max_mv"]["fp_budget_ok"])},
            {"benchmark": "AOS_40vp", "stage": "11.12H", "system_label": "11.12H E12c: Arm3+CNX MV→LocRef", "R50": _f(aos_ev_map["E12c_mv_loc_refine"]["LOSO_R50"]), "AP50": _f(aos_ev_map["E12c_mv_loc_refine"]["AP50"]), "AP75": _f(aos_ev_map["E12c_mv_loc_refine"]["AP75"]), "F1_50": _f(aos_ev_map["E12c_mv_loc_refine"]["LOSO_F1_25"]), "FP50_img": _f(aos_ev_map["E12c_mv_loc_refine"]["LOSO_FP25"]), "budget_ok": _b(aos_ev_map["E12c_mv_loc_refine"]["fp_budget_ok"])},
        ]

        # [6/9] Paired Bootstrap (B=5,000) + Exact Sign-Flip + Holm-Bonferroni
        print("[6/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        n_boot = int(cfg["statistics"]["bootstrap_resamples"])
        seed = int(cfg["statistics"]["seed"])
        ir_stats = compute_image_level_holm_contrasts(
            ir_ev_map,
            [
                ("IR_vs_Arm3", "E3 Prob50 - E1b Arm3", "E3_arm3_cnx_prob50", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E4 ProbW - E1b Arm3", "E4_arm3_cnx_prob_w", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E5 ProbMax - E1b Arm3", "E5_arm3_cnx_prob_max", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E6 WBF - E1b Arm3", "E6_arm3_cnx_wbf", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E7 Rescue - E1b Arm3", "E7_arm3_primary_cnx_rescue", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E9 CTRL Agree - E1b Arm3", "E9_CTRL_agree_arm3_cnx", "E1b_arm3_dist"),
                ("IR_vs_Arm3", "E10a SelAct - E1b Arm3", "E10a_sel_act_prob_arm3_cnx", "E1b_arm3_dist"),
                ("IR_Distill_Iso", "E3 Arm3+CNX50 - E2 Orig+CNX50", "E3_arm3_cnx_prob50", "E2_ref_orig_cnx_prob50"),
                ("IR_Distill_Iso", "E5 Arm3+CNXMax - E2c Orig+CNXMax", "E5_arm3_cnx_prob_max", "E2c_ref_orig_cnx_prob_max"),
                ("IR_Distill_Iso", "E6 Arm3+CNXWBF - E2d Orig+CNXWBF", "E6_arm3_cnx_wbf", "E2d_ref_orig_cnx_wbf"),
                ("IR_Distill_Iso", "E9 Agree Arm3+CNX - E2b Orig+CNX", "E9_CTRL_agree_arm3_cnx", "E2b_ref_orig_cnx_agree"),
                ("IR_vs_Orig", "E3 Arm3+CNX50 - E1a Orig", "E3_arm3_cnx_prob50", "E1a_orig_vits"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        aos_stats = compute_stage11_12a_holm_contrasts(
            aos_ev_map,
            [
                ("AOS_vs_Arm3", "E11a PV50 - E1b Arm3", "E11a_pv_prob50_mv", "E1b_arm3_dist"),
                ("AOS_vs_Arm3", "E11b PVW - E1b Arm3", "E11b_pv_prob_w_nested_mv", "E1b_arm3_dist"),
                ("AOS_vs_Arm3", "E11c PVMax - E1b Arm3", "E11c_pv_prob_max_mv", "E1b_arm3_dist"),
                ("AOS_vs_Arm3", "E12a MV-WBF - E1b Arm3", "E12a_mv_wbf", "E1b_arm3_dist"),
                ("AOS_vs_Arm3", "E12c MV-LocRef - E1b Arm3", "E12c_mv_loc_refine", "E1b_arm3_dist"),
                ("AOS_vs_Arm3", "E11h CTRL Agree - E1b Arm3", "E11h_CTRL_pv_agree_mv", "E1b_arm3_dist"),
                ("AOS_Distill_Iso", "E11a Arm3+CNX - E2 Orig+CNX", "E11a_pv_prob50_mv", "E2_ref_orig_cnx_pv50"),
                ("AOS_Distill_Iso", "E12a Arm3+CNX - E2b Orig+CNX", "E12a_mv_wbf", "E2b_ref_orig_cnx_mv_wbf"),
                ("AOS_vs_Orig", "E11a PV50 - E1a Orig", "E11a_pv_prob50_mv", "E1a_orig_vits"),
                ("AOS_vs_Orig", "E11c PVMax - E1a Orig", "E11c_pv_prob_max_mv", "E1a_orig_vits"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        pop_zs_stats = compute_image_level_holm_contrasts(
            pop_zs_map,
            [
                ("POP_ZS", "E3 Prob50 - E1b Arm3", "E3_arm3_cnx_prob50", "E1b_arm3_dist"),
                ("POP_ZS", "E3 Arm3+CNX - E2 Orig+CNX", "E3_arm3_cnx_prob50", "E2_ref_orig_cnx_prob50"),
                ("POP_ZS", "E9 Agree - E1b Arm3", "E9_CTRL_agree_arm3_cnx", "E1b_arm3_dist"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        pop_rc_stats = compute_image_level_holm_contrasts(
            pop_rc_map,
            [
                ("POP_Recal", "E3 Prob50 - E1b Arm3", "E3_arm3_cnx_prob50", "E1b_arm3_dist"),
                ("POP_Recal", "E3 Arm3+CNX - E2 Orig+CNX", "E3_arm3_cnx_prob50", "E2_ref_orig_cnx_prob50"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        all_stats = ir_stats + aos_stats + pop_zs_stats + pop_rc_stats
        for sr in all_stats:
            sr["evidence_note"] = "exploratory_repeated_dev_split"

        # [7/9] Export 9 CSVs & Generate 8 PNG Figures
        print("[7/9] Exporting 9 structured CSVs & generating 8 PNG figures...", flush=True)
        _write_csv(doc_dir / "checkpoint_and_alignment_audit.csv", align_rows)
        _write_csv(doc_dir / "ir_val600_experiments_e1_to_e10.csv", ir_rows)
        _write_csv(doc_dir / "ir_val600_vis_size_frag_and_wsweep.csv", ir_vis_rows + pop_zs_vis + pop_rc_vis)
        _write_csv(doc_dir / "ir_val600_tp_fp_decomposition.csv", ir_decomp_rows)
        _write_csv(doc_dir / "aos_40vp_experiments_e1_to_e12.csv", aos_rows)
        _write_csv(doc_dir / "aos_40vp_per_scene_and_nested_cal.csv", nested_cal_rows + aos_scene_rows)
        _write_csv(doc_dir / "pop_dev200_zs_and_recal.csv", pop_zs_rows + pop_rc_rows)
        _write_csv(doc_dir / "comparison_vs_prior_benchmarks.csv", comp_rows)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", all_stats)
        # Note: compute_info & sel_eff_rows go into workbook + summary JSON as well!

        # Qualitative galleries (3 IR val600 + 2 AOS non-TEST: O1, O6)
        ir_gal: list[dict[str, Any]] = []
        for idx in (5, 120, 340):
            k = ir_val_o["keys"][idx]
            fn = ir_val_o["file_names"][idx]
            with Image.open(ir_root / "images" / fn) as im:
                g_im = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            pd_, pc_ = ir_val_pd[k], ir_val_pc[k]
            ir_gal.append({
                "title": f"IR #{k}", "img": g_im, "pd": pd_, "pc": pc_,
                "pb": blend_prob_maps_fp32(pd_, pc_, mode="weighted", w_vits=0.50),
                "gt": [g.box for g in ir_val_gt[k]],
                "b_arm3": [d["box"] for d in ir_ev_map["E1b_arm3_dist"]["op_preds"].get(k, [])],
                "b_blend": [d["box"] for d in ir_ev_map["E3_arm3_cnx_prob50"]["op_preds"].get(k, [])],
            })
        aos_gal: list[dict[str, Any]] = []
        for sc in ("O1", "O6"):
            v = next(x for x in vp_list if x["scene"] == sc)
            fk = str(v["ref_fkey"])
            vid = str(v["vp_id"])
            g_im = np.asarray(th_frame_u8[fk], dtype=np.float32) / 255.0
            pd_, pc_ = src_pd_d[fk], src_pc_d[fk]
            aos_gal.append({
                "title": f"AOS {sc}", "img": g_im, "pd": pd_, "pc": pc_,
                "pb": blend_prob_maps_fp32(pd_, pc_, mode="weighted", w_vits=0.50),
                "gt": [g.box for g in v["gts"]],
                "b_arm3": [d["box"] for d in aos_ev_map["E1b_arm3_dist"]["op_preds"].get(vid, [])],
                "b_blend": [d["box"] for d in aos_ev_map["E11a_pv_prob50_mv"]["op_preds"].get(vid, [])],
            })

        figs = _generate_8_figures(
            fig_dir,
            ir_rows=ir_rows, ir_vis_rows=ir_vis_rows, w_sweep_rows=w_sweep_rows,
            aos_rows=aos_rows, pop_zs_rows=pop_zs_rows, pop_rc_rows=pop_rc_rows,
            comp_rows=comp_rows, compute_info=compute_info, sel_eff_rows=sel_eff_rows,
            align_rows=align_rows, ir_gal=ir_gal, aos_gal=aos_gal,
        )

        # [8/9] Append 9 sheets -> 156-sheet cumulative workbook
        print("[8/9] Building 156-sheet cumulative workbook...", flush=True)
        sheets: list[tuple[str, Sequence[Mapping[str, Any]]]] = [
            ("S11_12H_IR_E1_E10", ir_rows),
            ("S11_12H_IR_Vis_Size_Frag", ir_vis_rows),
            ("S11_12H_IR_TP_FP_Decomp", ir_decomp_rows),
            ("S11_12H_AOS_E1_E12", aos_rows),
            ("S11_12H_AOS_Nested_Scene", nested_cal_rows + aos_scene_rows),
            ("S11_12H_POP_ZS_Recal", pop_zs_rows + pop_rc_rows),
            ("S11_12H_Prior_Compare", comp_rows),
            ("S11_12H_Align_Compute", align_rows + sel_eff_rows),
            ("S11_12H_Bootstrap_Holm", all_stats),
        ]
        wb_out = art_root / cfg["workbook_out_rel"]
        n_sheets, wb_sha = _build_cumulative_workbook(art_root / cfg["workbook_in_rel"], wb_out, sheets)

        # [9/9] Live online W&B tracking + Summary JSON
        print("[9/9] Logging aggregate metrics, tables & native charts to live online W&B...", flush=True)
        wb_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_id is not None:
            agg = {
                "ir/E1b_arm3_R50": ir_ev_map["E1b_arm3_dist"]["R50"],
                "ir/E1b_arm3_AP75": ir_ev_map["E1b_arm3_dist"]["AP75"],
                "ir/E1b_arm3_FP50": ir_ev_map["E1b_arm3_dist"]["FP50_img"],
                "ir/E2_ref_orig_cnx_FP50": ir_ev_map["E2_ref_orig_cnx_prob50"]["FP50_img"],
                "ir/E2_ref_orig_cnx_AP75": ir_ev_map["E2_ref_orig_cnx_prob50"]["AP75"],
                "ir/E3_arm3_cnx_R50": ir_ev_map["E3_arm3_cnx_prob50"]["R50"],
                "ir/E3_arm3_cnx_AP75": ir_ev_map["E3_arm3_cnx_prob50"]["AP75"],
                "ir/E3_arm3_cnx_FP50": ir_ev_map["E3_arm3_cnx_prob50"]["FP50_img"],
                "ir/E3_arm3_cnx_F1": ir_ev_map["E3_arm3_cnx_prob50"]["F1_50"],
                "ir/E5_max_R50": ir_ev_map["E5_arm3_cnx_prob_max"]["R50"],
                "ir/E5_max_AP75": ir_ev_map["E5_arm3_cnx_prob_max"]["AP75"],
                "ir/E5_max_FP50": ir_ev_map["E5_arm3_cnx_prob_max"]["FP50_img"],
                "ir/E9_agree_R50": ir_ev_map["E9_CTRL_agree_arm3_cnx"]["R50"],
                "ir/E9_agree_FP50": ir_ev_map["E9_CTRL_agree_arm3_cnx"]["FP50_img"],
                "aos/E11a_pv50_R25m": aos_ev_map["E11a_pv_prob50_mv"]["LOSO_R25_micro"],
                "aos/E11a_pv50_AP50": aos_ev_map["E11a_pv_prob50_mv"]["AP50"],
                "aos/E11c_max_R25m": aos_ev_map["E11c_pv_prob_max_mv"]["LOSO_R25_micro"],
                "aos/E11c_max_AP50": aos_ev_map["E11c_pv_prob_max_mv"]["AP50"],
                "aos/E12c_locref_R25m": aos_ev_map["E12c_mv_loc_refine"]["LOSO_R25_micro"],
                "aos/E12c_locref_AP50": aos_ev_map["E12c_mv_loc_refine"]["AP50"],
                "compute/single_arm3_ms": compute_info["single_arm3_ms"],
                "compute/single_convnext_ms": compute_info["single_convnext_ms"],
                "compute/dual_always_on_ms": compute_info["dual_always_on_ms"],
                "compute/dual_overhead_vs_arm3_pct": compute_info["dual_overhead_vs_arm3_pct"],
                "meta/rss_mib": _rss_mib(), "meta/workbook_sheets": n_sheets,
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            for tname, trows in (
                ("stage11_12h_ir_val600", ir_rows),
                ("stage11_12h_aos_40vp", aos_rows),
                ("stage11_12h_prior_compare", comp_rows),
                ("stage11_12h_bootstrap_holm", all_stats),
            ):
                cols_t = list(trows[0].keys())
                tracker.log_table(tname, columns=cols_t, rows=[[None if r.get(k, "") == "" else r.get(k) for k in cols_t] for r in trows])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    t_ir = tracker._wandb.Table(
                        columns=["Experiment", "AP75", "FP50"],
                        data=[[r["short_label"], r["AP75"], r["FP50_img"]] for r in ir_rows],
                    )
                    t_ao = tracker._wandb.Table(
                        columns=["Experiment", "R25_micro", "AP50"],
                        data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"]] for r in aos_rows],
                    )
                    tracker._run.log({
                        "stage11_12h/bar_IR_AP75": tracker._wandb.plot.bar(t_ir, "Experiment", "AP75", title="Stage 11.12H: IR val600 AP75 (E1-E10)"),
                        "stage11_12h/bar_AOS_AP50": tracker._wandb.plot.bar(t_ao, "Experiment", "AP50", title="Stage 11.12H: AOS 40-vp AP50 (E1-E12)"),
                    })
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)
        wb_info = {"run_id": wb_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"], "status": "online_ok" if args.wandb_mode == "online" else args.wandb_mode}

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12H",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "elapsed_seconds": elapsed,
            "retraining_executed": False,
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "oof_assignment_verified": True,
            "oof_assignment": oof_assign,
            "checkpoints_sha256": {
                "vits16_orig_16c7": orig_sha,
                "convnext_tiny_11_5": cnx_sha,
                "arm3_oof": arm3_shas,
            },
            "compute_overhead": compute_info,
            "selective_activation_efficiency": sel_eff_rows,
            "ir_weight_sweep": w_sweep_rows,
            "workbook_out_name": wb_out.name,
            "workbook_out_sheets": n_sheets,
            "workbook_out_sha256": wb_sha,
            "preserved_workbooks_sha256": wb_shas,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "n_holm_tests": len(all_stats),
            "n_holm_sig": sum(1 for r in all_stats if r.get("sig_holm_05") in (True, "True")),
            "figures": figs,
            "wandb": wb_info,
            "next_stages_started": False,
        }
        (doc_dir / "stage_11_12h_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12H complete in {elapsed}s | wb={wb_out.name} ({n_sheets} sheets, sha={wb_sha}) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
