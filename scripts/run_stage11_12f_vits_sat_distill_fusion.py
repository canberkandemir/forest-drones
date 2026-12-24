#!/usr/bin/env python3
"""Stage 11.12F: Original ViT-S and SAT-Distilled ViT-S Recall-Localization Fusion.

Controlled ZERO-retraining fusion study uniting:
  - Model A (frozen primary winner): DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)
  - Model B (localization specialist): Stage 11.12D Arm 3 (SAT-493M -> ViT-S FG-aware KD)

Experiments E1-E12 across strictly non-TEST partitions:
  - AOS Zenodo 4024677 (40 non-TEST viewpoints, strict 6-fold OOF LOSO; TEST locked)
  - ForestPersonsIR val600 (cal100-only tuning; test1376 locked)
  - Authorized POP dev200 (ZS a64 & cal200 recalibration; protected_test900 locked)

Principal hypothesis: E12 — recall-preserving localization refinement (keeps exact
original candidate identities and scores; refines box coordinates using safety-guarded
distilled predictions; downstream Recall25 preservation is measured, never assumed).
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
from forestpersons.stage11_12f_vits_sat_distill_fusion import (
    POSITIVE_AOS_SCENES,
    assert_stage11_12f_split_allowed,
    blend_prob_maps_fp32,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_recall_preserving_loc_refine,
    fuse_thermal_pair_frame,
    measure_dual_model_compute_overhead,
    select_atomic_threshold_at_iou,
    select_nested_loso_params_aos,
    sha256_file,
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


def _load_aos_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": [str(k) for k in z["keys"].tolist()],
        }


def _load_pop_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": [str(k) for k in z["keys"].tolist()],
        }


def _load_pop_split(art_root: Path, cfg_ds: Mapping[str, Any], split_name: str) -> dict[str, Any]:
    assert_stage11_12f_split_allowed(split_name)
    pop_val = art_root / cfg_ds["pop_dataset_rel"]
    man_root = art_root / cfg_ds["pop_manifests_rel"]
    coco = json.loads((pop_val / "Annotations/val.json").read_text(encoding="utf-8"))
    im_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)
    man = json.loads((man_root / f"{split_name}.json").read_text(encoding="utf-8"))
    recs = sorted(man["images"], key=lambda r: int(r["image_id"]))
    imgs = np.empty((len(recs), 3, 256, 320), dtype=np.float32)
    keys: list[str] = []
    sizes: list[tuple[int, int]] = []
    fnames: list[str] = []
    gt_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    flight_by_id: dict[str, str] = {}
    for i, it in enumerate(recs):
        iid = int(it["image_id"])
        sk = str(iid)
        fn = str(im_by_id[iid]["file_name"])
        fl = fn.split("_")[0]
        assert_stage11_12f_split_allowed(split_name, fl)
        with Image.open(pop_val / "JPEGImages" / fn) as im:
            sw, sh = im.size
            g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        imgs[i] = np.stack([g, g, g], axis=0)
        keys.append(sk)
        sizes.append((int(sw), int(sh)))
        fnames.append(fn)
        flight_by_id[sk] = fl
        gt_by_id[sk] = [
            EvaluationGroundTruth(
                sk,
                int(a["id"]),
                [float(a["bbox"][0]), float(a["bbox"][1]), float(a["bbox"][0]) + float(a["bbox"][2]), float(a["bbox"][1]) + float(a["bbox"][3])],
            )
            for a in anns_by_img.get(iid, [])
            if float(a["bbox"][2]) > 0 and float(a["bbox"][3]) > 0
        ]
    return {"imgs": imgs, "keys": keys, "sizes": sizes, "file_names": fnames, "gt_by_id": gt_by_id, "flight_by_id": flight_by_id}


def _infer_probs_from_grids(
    model: Any,
    imgs_np: np.ndarray,
    grids_np: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    model.eval()
    out = np.empty((len(imgs_np), 256, 320), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(np.array(grids_np[i0 : i0 + len(xb)], dtype=np.float32, copy=True)).to(device=device)
            logits = model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
            out[i0 : i0 + len(xb)] = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
    return out


def _infer_probs_full(model: Any, imgs_np: np.ndarray, device: torch.device, *, batch_size: int = 16) -> np.ndarray:
    model.eval()
    out = np.empty((len(imgs_np), 256, 320), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            res = model(xb)
            logits = res["logits"] if isinstance(res, dict) else res
            out[i0 : i0 + len(xb)] = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
    return out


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
    """Compute exact LOSO-calibrated metrics on a subset of positive scenes (used for nested dev selection)."""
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


def _compute_size_recalls(
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    op_preds: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    iou_thr: float = 0.50,
) -> dict[str, float]:
    """Compute recall across COCO-like box area bins (small < 32^2, med < 96^2, large >= 96^2)."""
    from forestpersons.detection import box_iou

    bins = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    for iid in eval_ids:
        gts = eval_gt.get(iid, [])
        prs = [p["box"] for p in op_preds.get(iid, [])]
        used: set[int] = set()
        for g in gts:
            w = max(0.0, float(g.box[2]) - float(g.box[0]))
            h = max(0.0, float(g.box[3]) - float(g.box[1]))
            area = w * h
            bn = "small" if area < 1024.0 else ("medium" if area < 9216.0 else "large")
            bins[bn][1] += 1
            best_j, best_i = -1, -1.0
            for j, pb in enumerate(prs):
                if j in used:
                    continue
                iou = float(box_iou(g.box, pb))
                if iou >= iou_thr and iou > best_i:
                    best_i, best_j = iou, j
            if best_j >= 0:
                used.add(best_j)
                bins[bn][0] += 1
    return {
        f"R50_{k}": (round(v[0] / v[1], 4) if v[1] > 0 else 0.0)
        for k, v in bins.items()
    }


def _tune_single_frame_fusion(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_do: Mapping[str, Sequence[Mapping[str, Any]]],
    cal_dd: Mapping[str, Sequence[Mapping[str, Any]]],
    cal_sizes: Mapping[str, tuple[int, int]],
    *,
    method: str,
    grid: Sequence[dict[str, Any]],
    fp_budget: float = 0.425,
    iou_thr: float = 0.50,
    iou_match: float = 0.30,
    orig_cal_r50: float = 0.0,
) -> tuple[dict[str, Any], float]:
    best_key = None
    best_p = dict(grid[0])
    best_t = 0.99
    for idx, prm in enumerate(grid):
        preds_ev: dict[str, list[EvaluationPrediction]] = {}
        for iid in cal_ids:
            if method == "e12":
                dd, _ = fuse_recall_preserving_loc_refine(
                    cal_do.get(iid, []),
                    cal_dd.get(iid, []),
                    w_orig=float(prm["w_orig"]),
                    iou_match=float(prm["iou_match"]),
                    center_tol_px=float(prm.get("center_tol_px", 18.0)),
                    min_dist_conf=float(prm["min_dist_conf"]),
                    img_size_wh=cal_sizes.get(iid),
                )
            else:
                dd = fuse_thermal_pair_frame(
                    cal_do.get(iid, []),
                    cal_dd.get(iid, []),
                    method=method,
                    w_vits=float(prm.get("w_vits", 0.50)),
                    iou_match=iou_match,
                    center_tol_px=None,
                    rescue_floor=float(prm.get("rescue_floor", 0.99)),
                    protect_thr=float(prm.get("protect_thr", 0.992)),
                    loc_w_vits=float(prm.get("loc_w_vits", 0.50)),
                )
            preds_ev[iid] = _dicts_to_preds(iid, dd)
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=iou_thr)
        if method == "e12":
            key = (1 if sel["recall"] >= orig_cal_r50 - 0.005 else 0, round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        else:
            key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_p = dict(prm)
            best_t = float(sel["threshold"])
    return best_p, best_t


def _tune_single_frame_prob_blend(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_po: Mapping[str, np.ndarray],
    cal_pd: Mapping[str, np.ndarray],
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
        blended = {k: blend_prob_maps_fp32(cal_po[k], cal_pd[k], mode=mode, w_vits=w) for k in cal_ids}
        dets = extract_dets_from_prob_dict(blended, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        preds_ev = {k: _dicts_to_preds(k, dets[k]) for k in cal_ids}
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=0.50)
        key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_w = float(w)
            best_t = float(sel["threshold"])
    return best_w, best_t


def _run_ir_or_pop_suite(
    dataset_label: str,
    *,
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_po: Mapping[str, np.ndarray],
    cal_pd: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    eval_po: Mapping[str, np.ndarray],
    eval_pd: Mapping[str, np.ndarray],
    eval_sizes: Mapping[str, tuple[int, int]],
    eval_groups: Mapping[str, str],
    cfg: Mapping[str, Any],
    use_fixed_a64_thr: bool = False,
    gray_by_id: Mapping[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fg = cfg["fusion_grids"]
    fp_b = float(fg["fp_budget"])
    cal_do = extract_dets_from_prob_dict(cal_po, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_dd = extract_dets_from_prob_dict(cal_pd, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_do = extract_dets_from_prob_dict(eval_po, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dd = extract_dets_from_prob_dict(eval_pd, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")

    def _sel_thr(c_preds: Mapping[str, Sequence[EvaluationPrediction]]) -> float:
        if use_fixed_a64_thr:
            return 0.99
        return float(select_atomic_threshold_at_iou(cal_ids, cal_gt, c_preds, fp_budget=fp_b, iou_thr=0.50)["threshold"])

    rows: list[dict[str, Any]] = []
    ev_map: dict[str, dict[str, Any]] = {}
    vis_rows: list[dict[str, Any]] = []
    e12_ablation_rows: list[dict[str, Any]] = []

    v_cal_p = {k: _dicts_to_preds(k, cal_do[k]) for k in cal_ids}
    d_cal_p = {k: _dicts_to_preds(k, cal_dd[k]) for k in cal_ids}
    v_ev_p = {k: _dicts_to_preds(k, ev_do[k]) for k in eval_ids}
    d_ev_p = {k: _dicts_to_preds(k, ev_dd[k]) for k in eval_ids}

    v_cal_sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, v_cal_p, fp_budget=fp_b, iou_thr=0.50)
    v_thr = 0.99 if use_fixed_a64_thr else float(v_cal_sel["threshold"])
    d_thr = 0.99 if use_fixed_a64_thr else float(select_atomic_threshold_at_iou(cal_ids, cal_gt, d_cal_p, fp_budget=fp_b, iou_thr=0.50)["threshold"])

    e1_ev = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, group_by_id=eval_groups)
    base_op = e1_ev["op_preds"]
    e1_ev = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)
    e2_ev = evaluate_single_frame_suite(eval_ids, eval_gt, d_ev_p, conf_threshold=d_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)

    def _rec(eid: str, lbl: str, exp_grp: str, ev: dict[str, Any], cfg_note: str) -> None:
        ev_map[eid] = ev
        n_frag, n_dup = 0, 0
        if gray_by_id is not None:
            per_img_frag: dict[str, float] = {}
            for iid in eval_ids:
                sw_i, sh_i = eval_sizes[iid]
                sx_i, sy_i = 320.0 / max(float(sw_i), 1.0), 256.0 / max(float(sh_i), 1.0)
                gt_320 = [[g.box[0] * sx_i, g.box[1] * sy_i, g.box[2] * sx_i, g.box[3] * sy_i] for g in eval_gt[iid]]
                pr_320 = [([d["box"][0] * sx_i, d["box"][1] * sy_i, d["box"][2] * sx_i, d["box"][3] * sy_i], float(d["confidence"])) for d in ev["op_preds"][iid]]
                tax = decompose_ir_detection_errors(gt_320, pr_320, gray_by_id[iid], score_thr=0.0, iou_match=0.50)
                n_frag += int(tax["fragmented_gt"])
                n_dup += int(tax["duplicate_fragment"])
                per_img_frag[iid] = float(tax["fragmented_gt"] + tax["duplicate_fragment"])
            ev["per_img_frag"] = per_img_frag
        sz_r = _compute_size_recalls(eval_ids, eval_gt, ev["op_preds"], iou_thr=0.50)
        rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl, "exp_group": exp_grp,
            "conf_thr": ev["conf_threshold"], "R25": ev["R25"], "R50": ev["R50"], "R75": ev["R75"],
            "P50": ev["P50"], "F1_50": ev["F1_50"], "FP50_img": ev["FP50_img"], "FP25_img": ev["FP25_img"],
            "fp_budget_ok": ev["fp_budget_ok"], "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
            "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
            "ctr_err_px": ev["ctr_err_px"], "mean_matched_iou": ev["mean_matched_iou"],
            "fragmented_gt": n_frag if gray_by_id is not None else "",
            "duplicate_frag": n_dup if gray_by_id is not None else "",
            **sz_r, "params": cfg_note,
        })
        vis_rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl,
            **ev["vis_recalls"], **sz_r,
            "fragmented_gt": n_frag if gray_by_id is not None else "",
            "duplicate_frag": n_dup if gray_by_id is not None else "",
        })

    _rec("E1_orig_vits", "E1: Orig ViT-S (16C.7)", "E1_baseline", e1_ev, "single")
    _rec("E2_sat_dist_arm3", "E2: SAT-Dist Arm 3 (O6)", "E2_baseline", e2_ev, "single_oof_rep_O6")

    # E3: Detection-level NMS union
    c_nms = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_do[k], cal_dd[k], method="nms_union", nms_iou=0.50)) for k in cal_ids}
    e_nms = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="nms_union", nms_iou=0.50)) for k in eval_ids}
    _rec("E3_nms_union", "E3: NMS Union (IoU=0.50)", "E3_nms",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_nms, conf_threshold=_sel_thr(c_nms), baseline_op_preds=base_op, group_by_id=eval_groups), "nms=0.50")

    # E4: Weighted Box Fusion
    bp_w, bt_w = _tune_single_frame_fusion(cal_ids, cal_gt, cal_do, cal_dd, cal_sizes, method="wbf", grid=[{"w_vits": w} for w in fg["prob_weights_orig"]], fp_budget=fp_b)
    e_wbf = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="wbf", w_vits=bp_w["w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E4_wbf", f"E4: WBF (w={bp_w['w_vits']:.2f})", "E4_wbf",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_wbf, conf_threshold=(0.99 if use_fixed_a64_thr else bt_w), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_w))

    # E5: Original ViT-S primary + distilled rescue
    bp_r, bt_r = _tune_single_frame_fusion(cal_ids, cal_gt, cal_do, cal_dd, cal_sizes, method="vits_primary_rescue", grid=[{"rescue_floor": rf, "loc_w_vits": 0.40} for rf in fg["rescue_floors"]], fp_budget=fp_b)
    e_res = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="vits_primary_rescue", rescue_floor=bp_r["rescue_floor"], loc_w_vits=0.40, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E5_orig_primary_rescue", f"E5: Orig + Dist Rescue", "E5_rescue",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_res, conf_threshold=(0.99 if use_fixed_a64_thr else bt_r), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_r))

    # E6: Original ViT-S primary + fixed distilled loc refinement
    e_loc = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="loc_refine", loc_w_vits=0.40, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E6_loc_refine", "E6: Orig + Dist LocRef (0.40)", "E6_loc_refine",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_loc, conf_threshold=v_thr, baseline_op_preds=base_op, group_by_id=eval_groups), "loc_w_orig=0.40")

    # E7: Aligned FP32 Probability-Map Fusion (mean, max, dev-calibrated weighted mean)
    bw, bt_pb = _tune_single_frame_prob_blend(cal_ids, cal_gt, cal_po, cal_pd, cal_sizes, mode="weighted", weights=fg["prob_weights_orig"], fp_budget=fp_b)
    for pid, plbl, pmode, pw in [
        ("E7a_prob_mean", "E7a: FP32 Prob Mean (50/50)", "weighted", 0.50),
        ("E7b_prob_max", "E7b: FP32 Prob Max", "max", 0.50),
        ("E7c_prob_weighted", f"E7c: FP32 Prob Weighted ({bw:.2f})", "weighted", bw),
    ]:
        cb = {k: blend_prob_maps_fp32(cal_po[k], cal_pd[k], mode=pmode, w_vits=pw) for k in cal_ids}
        eb = {k: blend_prob_maps_fp32(eval_po[k], eval_pd[k], mode=pmode, w_vits=pw) for k in eval_ids}
        cd = extract_dets_from_prob_dict(cb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        ed = extract_dets_from_prob_dict(eb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        cp = {k: _dicts_to_preds(k, cd[k]) for k in cal_ids}
        ep = {k: _dicts_to_preds(k, ed[k]) for k in eval_ids}
        _rec(pid, plbl, "E7_prob_map",
             evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=_sel_thr(cp), baseline_op_preds=base_op, group_by_id=eval_groups), f"mode={pmode},w={pw:.2f}")

    # E8: Confidence-based selective fusion
    bp_s, bt_s = _tune_single_frame_fusion(cal_ids, cal_gt, cal_do, cal_dd, cal_sizes, method="selective_low_conf", grid=[{"protect_thr": pt, "rescue_floor": 0.99, "loc_w_vits": 0.40} for pt in fg["protect_thrs"]], fp_budget=fp_b)
    e_sel = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="selective_low_conf", protect_thr=bp_s["protect_thr"], rescue_floor=0.99, loc_w_vits=0.40, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E8_selective_fusion", f"E8: Selective (<{bp_s['protect_thr']:.3f})", "E8_selective",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_sel, conf_threshold=(0.99 if use_fixed_a64_thr else bt_s), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_s))

    # E11: Same-modality agreement diagnostic control
    c_ag = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_do[k], cal_dd[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in cal_ids}
    e_ag = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_do[k], ev_dd[k], method="agree_only_ctrl", w_vits=0.50, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E11_CTRL_agree_only", "E11 CTRL: Agree Only (IoU≥0.30)", "E11_CTRL",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_ag, conf_threshold=_sel_thr(c_ag), baseline_op_preds=base_op, group_by_id=eval_groups), "diagnostic_only")

    # E12: Recall-preserving localization refinement (principal hypothesis!)
    e12_grid = [
        {"w_orig": w, "iou_match": iou_m, "min_dist_conf": mdc, "center_tol_px": float(fg["e12_center_tol_px"])}
        for w in fg["e12_w_orig_grid"]
        for iou_m in fg["e12_iou_match_grid"]
        for mdc in fg["e12_min_dist_conf_grid"]
    ]
    bp_e12, _ = _tune_single_frame_fusion(
        cal_ids, cal_gt, cal_do, cal_dd, cal_sizes, method="e12", grid=e12_grid, fp_budget=fp_b, orig_cal_r50=float(v_cal_sel["recall"])
    )
    e12_preds: dict[str, list[EvaluationPrediction]] = {}
    tot_st = {"n_orig": 0, "n_refined": 0, "n_unmatched": 0, "n_rejected_guard": 0}
    for iid in eval_ids:
        dd, st = fuse_recall_preserving_loc_refine(
            ev_do[iid], ev_dd[iid],
            w_orig=float(bp_e12["w_orig"]), iou_match=float(bp_e12["iou_match"]),
            center_tol_px=float(bp_e12["center_tol_px"]), min_dist_conf=float(bp_e12["min_dist_conf"]),
            min_area_ratio=float(fg["e12_area_ratio_bounds"][0]), max_area_ratio=float(fg["e12_area_ratio_bounds"][1]),
            max_shift_frac=float(fg["e12_max_shift_frac"]), img_size_wh=eval_sizes[iid],
        )
        for k in tot_st:
            tot_st[k] += int(st[k])
        e12_preds[iid] = _dicts_to_preds(iid, dd)
    e12_ev = evaluate_single_frame_suite(eval_ids, eval_gt, e12_preds, conf_threshold=v_thr, baseline_op_preds=base_op, group_by_id=eval_groups)
    _rec("E12_recall_pres_locref", f"E12: Recall-Pres LocRef (w={bp_e12['w_orig']:.2f})", "E12_principal", e12_ev, str(bp_e12))

    # E12 w_orig ablation sweep (iou_match=0.25, min_dist_conf=0.50)
    for w_ab in fg["e12_w_orig_grid"]:
        ab_preds: dict[str, list[EvaluationPrediction]] = {}
        ab_st = {"n_orig": 0, "n_refined": 0, "n_unmatched": 0, "n_rejected_guard": 0}
        for iid in eval_ids:
            dd, st = fuse_recall_preserving_loc_refine(
                ev_do[iid], ev_dd[iid], w_orig=float(w_ab), iou_match=0.25, center_tol_px=float(fg["e12_center_tol_px"]),
                min_dist_conf=0.50, min_area_ratio=float(fg["e12_area_ratio_bounds"][0]),
                max_area_ratio=float(fg["e12_area_ratio_bounds"][1]), max_shift_frac=float(fg["e12_max_shift_frac"]),
                img_size_wh=eval_sizes[iid],
            )
            for k in ab_st:
                ab_st[k] += int(st[k])
            ab_preds[iid] = _dicts_to_preds(iid, dd)
        ev_ab = evaluate_single_frame_suite(eval_ids, eval_gt, ab_preds, conf_threshold=v_thr, baseline_op_preds=base_op, group_by_id=eval_groups)
        e12_ablation_rows.append({
            "dataset": dataset_label, "variant": f"E12_w_orig_{w_ab:.2f}", "w_orig": w_ab,
            "R25": ev_ab["R25"], "dR25_vs_E1": round(ev_ab["R25"] - e1_ev["R25"], 5),
            "R50": ev_ab["R50"], "dR50_vs_E1": round(ev_ab["R50"] - e1_ev["R50"], 5),
            "AP50": ev_ab["AP50"], "AP75": ev_ab["AP75"], "FP50_img": ev_ab["FP50_img"],
            "ctr_err_px": ev_ab["ctr_err_px"], "mean_matched_iou": ev_ab["mean_matched_iou"],
            **ab_st,
        })
    return rows, ev_map, vis_rows, e12_ablation_rows


def _generate_8_figures(
    fig_dir: Path,
    *,
    aos_rows: Sequence[Mapping[str, Any]],
    e12_ab_aos: Sequence[Mapping[str, Any]],
    e12_ab_ir: Sequence[Mapping[str, Any]],
    ir_rows: Sequence[Mapping[str, Any]],
    pop_zs_rows: Sequence[Mapping[str, Any]],
    pop_rc_rows: Sequence[Mapping[str, Any]],
    compute_info: Mapping[str, Any],
    align_rows: Sequence[Mapping[str, Any]],
    aos_gal: Sequence[dict[str, Any]],
    ir_gal: Sequence[dict[str, Any]],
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
        ax.text(x + w / 2, y + h * 0.65, t, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, s, ha="center", va="center", fontsize=7.2, color="#334155")
    def _ar(x1: float, y1: float, x2: float, y2: float, c: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.7, color=c))
    _bx(0.3, 2.25, 2.1, 1.55, "Shared Frozen\nViT-S/16 Web", "LVD-1689M · 21.6M\nBlocks 3/6/9/12\n256×320 FP32", "#FEF3C7", "#D97706")
    _bx(2.9, 3.40, 2.85, 1.25, "Original Dino U-Net\n(16C.7, a64) [Model A]", "R25m=0.9844 | AP50=0.3143\n2fede9b9... · FROZEN", "#FEE2E2", "#DC2626")
    _bx(2.9, 1.35, 2.85, 1.25, "SAT-Distilled Arm 3\n(OOF O1–O6) [Model B]", "R25m=0.9375 | AP50=0.6111\nStrict Fold-s Isolation", "#DBEAFE", "#2563EB")
    _bx(6.3, 3.40, 3.1, 1.25, "E12 Recall-Preserving\nLoc Refinement (Principal)", "Keep ALL Orig IDs & Scores\nSafety-Guarded Box Blend\nb = w·b_orig + (1−w)·b_dist", "#D1FAE5", "#059669")
    _bx(6.3, 1.35, 3.1, 1.25, "E3–E11 Fusion Suite\n& Dual LOSO Orders", "E3 NMS · E4 WBF · E5 Rescue\nE7 ProbMap (Mean/Max/W)\nE9 Fuse→MV | E10 MV→Fuse", "#E0E7FF", "#4F46E5")
    _bx(9.95, 2.15, 4.1, 1.85, "Non-TEST Benchmarks\n& Strict Guards", "AOS 40-vp (6-Fold OOF LOSO)\nIR val600 (cal100-tuned, frag)\nPOP dev200 (ZS & cal200 recal)\nB=5,000 Bootstrap + Sign-Flip\n138-Sheet Workbook + W&B", "#F8FAFC", "#334155")
    _bx(0.3, 0.35, 13.75, 0.72, "Honest Compute Overhead (Measured on M4 MPS — Never Zero!)", f"Single Orig: {compute_info['single_orig_ms']:.1f} ms  |  Shared-Backbone Dual Decoder: {compute_info['shared_backbone_dual_decoder_ms']:.1f} ms (+{compute_info['shared_overhead_pct']:.1f}%)  |  Independent 2-Model: {compute_info['independent_two_model_ms']:.1f} ms (+{compute_info['independent_overhead_pct']:.1f}%)", "#F1F5F9", "#64748B")
    _ar(2.45, 3.45, 2.85, 4.00, "#DC2626"); _ar(2.45, 2.65, 2.85, 1.98, "#2563EB")
    _ar(5.80, 4.02, 6.25, 4.02, "#059669"); _ar(5.80, 1.98, 6.25, 3.65, "#2563EB")
    _ar(5.80, 3.70, 6.25, 2.25, "#DC2626"); _ar(5.80, 1.98, 6.25, 1.98, "#4F46E5")
    _ar(9.45, 3.92, 9.90, 3.35, "#059669"); _ar(9.45, 2.08, 9.90, 2.75, "#4F46E5")
    ax.text(7.2, 5.40, "Stage 11.12F — Original ViT-S + SAT-Distilled ViT-S Recall–Localization Fusion", ha="center", fontsize=12.6, fontweight="bold", color="#0F172A")
    ax.text(7.2, 5.08, "Zero Retraining · Strict Out-of-Fold Arm 3 Checkpoints (O1–O6) · Exact FP32 Alignment (0.00 px Offset)", ha="center", fontsize=8.5, color="#475569")
    fn = "01_architecture_diagram_stage11_12f.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: AOS Recall-Localization Pareto Frontier
    fig, ax = plt.subplots(figsize=(10.6, 6.8), dpi=150)
    cmap_grp = {
        "E1_baseline": ("#DC2626", "s", 115, "E1: Orig ViT-S"),
        "E2_baseline": ("#2563EB", "D", 115, "E2: Arm 3 (OOF)"),
        "E12_principal": ("#059669", "*", 230, "E12: Recall-Pres LocRef"),
        "Order1_Fuse_then_MV": ("#7C3AED", "^", 85, "E9: Fuse→MV"),
        "Order2_MV_then_Fuse": ("#EA580C", "o", 80, "E10: MV→Fuse"),
        "E11_CTRL": ("#64748B", "X", 100, "E11 CTRL: Agree Only"),
    }
    seen_leg = set()
    for r in aos_rows:
        g = r["order"]
        col, mk, sz, lg = cmap_grp.get(g, ("#334155", "o", 70, g))
        lbl = lg if lg not in seen_leg else None
        seen_leg.add(lg)
        fc = col if r["fp_budget_ok"] else "none"
        ax.scatter(r["LOSO_R25_micro"], r["AP50"], s=sz, marker=mk, facecolors=fc, edgecolors=col, linewidths=1.6, label=lbl, zorder=4)
    # Reference MR-28 B P2b (calibrated RGB-T)
    ax.scatter([0.9896], [0.5558], s=105, marker="P", color="#0F172A", label="Ref: MR-28 B P2b (RGB-T)", zorder=5)
    # Annotate key points without overlap
    key_ann = {
        "E1_orig_vits": (0.9844, 0.3143, (-94, -8), "E1 Orig ViT-S"),
        "E2_sat_dist_arm3": (0.9375, 0.6111, (-10, 14), "E2 Arm 3"),
        "E12a_postmv_nested": (0, 0, (-124, 14), "E12a MV→Ref ★"),
        "E12b_perview_nested": (0, 0, (-112, -2), "E12b PV→Ref"),
        "E9b_pv_prob_max": (0, 0, (12, -6), "E9b Prob Max ★"),
        "E9c_pv_prob_nested": (0, 0, (-108, 6), "E9c Prob-W"),
        "E10a_mv_nms": (0, 0, (-112, -2), "E10a NMS ★"),
    }
    by_id = {r["exp_id"]: r for r in aos_rows}
    for eid, (_, _, off, txt) in key_ann.items():
        if eid in by_id:
            r = by_id[eid]
            ax.annotate(f"{txt}\n({r['LOSO_R25_micro']:.3f}, {r['AP50']:.3f})", (r["LOSO_R25_micro"], r["AP50"]),
                        xytext=off, textcoords="offset points", fontsize=7.4, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.93),
                        arrowprops=dict(arrowstyle="-", lw=0.9, color="#64748B"))
    ax.annotate("MR-28 B P2b (RGB-T)\n(0.990, 0.556)", (0.9896, 0.5558), xytext=(-108, -32), textcoords="offset points",
                fontsize=7.1, bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#94A3B8", alpha=0.93),
                arrowprops=dict(arrowstyle="-", lw=0.8, color="#64748B"))
    ax.set_xlim(0.934, 0.993)
    ax.set_xlabel("AOS 40-vp LOSO Recall@IoU25 (micro, a64)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("AOS 40-vp Strict AP50", fontsize=10.5, fontweight="bold")
    ax.set_title("Stage 11.12F — AOS Recall–Localization Pareto Frontier (Filled = FP25 ≤ 0.425)", fontsize=11.8, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95)
    fig.tight_layout()
    fn = "02_aos_40vp_recall_loc_pareto_frontier.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: AOS E1-E12 Comparison Bars
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.2), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ya = np.arange(len(aos_rows))
    axes[0].barh(ya - 0.25, [r["LOSO_R25_micro"] for r in aos_rows], 0.24, label="R25 micro", color="#1D4ED8")
    axes[0].barh(ya, [r["LOSO_R50"] for r in aos_rows], 0.24, label="R50", color="#0EA5E9")
    axes[0].barh(ya + 0.25, [r["AP50"] for r in aos_rows], 0.24, label="AP50", color="#059669")
    axes[0].axvline(0.9844, color="#1D4ED8", ls=":", lw=1.2)
    axes[0].set_yticks(ya); axes[0].set_yticklabels([r["short_label"] for r in aos_rows], fontsize=7.9); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("AOS 40-vp: R25m, R50 & AP50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.2)
    axes[1].barh(ya - 0.16, [r["LOSO_FP25"] for r in aos_rows], 0.30, label="LOSO FP25/img", color="#EA580C")
    axes[1].barh(ya + 0.16, [r["empty_FP"] for r in aos_rows], 0.30, label="Empty-Forest FP", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.5, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("AOS 40-vp: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.0)
    fig.suptitle("Stage 11.12F — Real AOS Zenodo 4024677 E1–E12 (Strict OOF 6-Fold LOSO)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "03_aos_40vp_e1_to_e12_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: E12 w_orig Sweep (AOS & IR)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))
    aos_p = [r for r in e12_ab_aos if r["mode"] == "E12a_postmv"]
    aos_v = [r for r in e12_ab_aos if r["mode"] == "E12b_perview"]
    ws_a = [r["w_orig"] for r in aos_p]
    axes[0].plot(ws_a, [r["R25_micro"] for r in aos_p], "o-", color="#1D4ED8", lw=2.0, label="E12a Post-MV R25m")
    axes[0].plot(ws_a, [r["AP50"] for r in aos_p], "s-", color="#059669", lw=2.0, label="E12a Post-MV AP50")
    axes[0].plot(ws_a, [r["R25_micro"] for r in aos_v], "o--", color="#60A5FA", lw=1.7, label="E12b Per-View R25m")
    axes[0].plot(ws_a, [r["AP50"] for r in aos_v], "s--", color="#34D399", lw=1.7, label="E12b Per-View AP50")
    axes[0].axhline(0.9844, color="#DC2626", ls=":", lw=1.2, label="E1 R25m (0.9844)")
    axes[0].set_xlabel("w_orig (0.0 = full distilled box, 1.0 = original box)"); axes[0].set_ylabel("Metric Value")
    axes[0].set_ylim(0.25, 1.04); axes[0].grid(True, alpha=0.3); axes[0].set_title("AOS 40-vp: E12 Recall vs AP50 Sweep", fontweight="bold")
    axes[0].legend(fontsize=7.6, loc="lower left")

    ws_i = [r["w_orig"] for r in e12_ab_ir]
    axes[1].plot(ws_i, [r["R50"] for r in e12_ab_ir], "o-", color="#1D4ED8", lw=2.0, label="IR E12 R50")
    axes[1].plot(ws_i, [r["AP75"] for r in e12_ab_ir], "s-", color="#059669", lw=2.0, label="IR E12 AP75")
    axes[1].plot(ws_i, [r["FP50_img"] for r in e12_ab_ir], "^-", color="#EA580C", lw=1.9, label="IR E12 FP50/img")
    axes[1].axhline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP budget")
    axes[1].set_xlabel("w_orig (0.0 = full distilled box, 1.0 = original box)"); axes[1].set_ylabel("Metric / FP Rate")
    axes[1].set_ylim(0.15, 1.04); axes[1].grid(True, alpha=0.3); axes[1].set_title("IR val600: E12 R50, AP75 & FP50 Sweep", fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="center right")
    fig.suptitle("Stage 11.12F — E12 Recall-Preserving Localization Refinement Sensitivity (w_orig)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "04_e12_recall_preserving_refinement_analysis.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: IR val600 & POP dev200
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.2))
    yi = np.arange(len(ir_rows))
    axes[0].barh(yi - 0.25, [r["R50"] for r in ir_rows], 0.24, color="#2563EB", label="IR R50")
    axes[0].barh(yi, [r["AP75"] for r in ir_rows], 0.24, color="#059669", label="IR AP75")
    axes[0].barh(yi + 0.25, [r["FP50_img"] for r in ir_rows], 0.24, color="#EA580C", label="IR FP50/img")
    axes[0].axvline(0.425, color="#0F172A", ls="--", lw=1.3, label="0.425 FP")
    axes[0].set_yticks(yi); axes[0].set_yticklabels([r["short_label"] for r in ir_rows], fontsize=7.8); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600 (a64, cal100-tuned)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=7.5)

    yp = np.arange(len(pop_zs_rows))
    axes[1].barh(yp - 0.18, [r["R50"] for r in pop_zs_rows], 0.34, color="#0EA5E9", label="POP ZS R50")
    axes[1].barh(yp + 0.18, [r["R50"] for r in pop_rc_rows], 0.34, color="#1D4ED8", label="POP Recal R50")
    axes[1].set_yticks(yp); axes[1].set_yticklabels([r["short_label"] for r in pop_zs_rows], fontsize=7.8); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 0.55); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("POP dev200 (ZS vs cal200 Recal)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=7.8)
    fig.suptitle("Stage 11.12F — ForestPersonsIR val600 & Authorized POP dev200 Comparison", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fn = "05_ir_val600_and_pop_dev200_comparison.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: Compute Overhead & Alignment
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
    clbls = ["Single\nOrig ViT-S", "Single\nArm 3", "Shared-BB\nDual Dec", "Independent\n2-Model"]
    cvals = [compute_info["single_orig_ms"], compute_info["single_dist_ms"], compute_info["shared_backbone_dual_decoder_ms"], compute_info["independent_two_model_ms"]]
    bars = axes[0].bar(np.arange(4), cvals, color=["#DC2626", "#2563EB", "#059669", "#EA580C"], width=0.56)
    for b, v in zip(bars, cvals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f} ms", ha="center", fontsize=8.4, fontweight="bold")
    axes[0].set_xticks(np.arange(4)); axes[0].set_xticklabels(clbls, fontsize=8.6)
    axes[0].set_ylabel("Latency (ms / image, MPS FP32)"); axes[0].set_ylim(0, max(cvals) * 1.22)
    axes[0].grid(axis="y", alpha=0.3); axes[0].set_title(f"Measured Compute Cost (+{compute_info['shared_overhead_pct']:.1f}% shared / +{compute_info['independent_overhead_pct']:.1f}% indep)", fontweight="bold")

    ds = [r["split"] for r in align_rows]
    xd = np.arange(len(ds))
    axes[1].bar(xd - 0.18, [r["pixel_pearson_r"] for r in align_rows], 0.34, color="#2563EB", label="Pixel Pearson r")
    axes[1].bar(xd + 0.18, [r["fg_dice"] for r in align_rows], 0.34, color="#059669", label="FG (P≥0.30) Dice")
    axes[1].set_xticks(xd); axes[1].set_xticklabels(ds, rotation=16, fontsize=8.1)
    axes[1].set_ylim(0, 1.08); axes[1].grid(axis="y", alpha=0.3); axes[1].set_title("FP32 Prob-Map Alignment & Complementarity (0.0 px)", fontweight="bold")
    axes[1].legend(fontsize=8.0)
    fig.suptitle("Stage 11.12F — Dual-Model Compute Overhead & Spatial Complementarity Audit", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "06_compute_overhead_and_probmap_alignment.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 07: AOS E12 Qualitative Gallery (O1, O5, O6, F8)
    fig, axes = plt.subplots(len(aos_gal), 4, figsize=(14.8, 3.6 * len(aos_gal)))
    for ri, it in enumerate(aos_gal):
        axes[ri, 0].imshow(it["po"], cmap="magma", vmin=0, vmax=1); axes[ri, 0].set_title(f"{it['scene']}: Orig ViT-S Prob", fontsize=8.5, fontweight="bold")
        axes[ri, 1].imshow(it["pd"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("Arm 3 OOF Prob", fontsize=8.5, fontweight="bold")
        axes[ri, 2].imshow(it["pb"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("E7a Mean Prob", fontsize=8.5, fontweight="bold")
        axes[ri, 3].imshow(it["img"], cmap="gray")
        _dbox(axes[ri, 3], it["gt"], "#22C55E", 1.8)
        _dbox(axes[ri, 3], it["b_orig"], "#EF4444", 1.3, "--")
        _dbox(axes[ri, 3], it["b_e12"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT R--=E1({len(it['b_orig'])}) Y=E12({len(it['b_e12'])})", fontsize=8.4, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12F — AOS OOF ProbMaps & E12 Recall-Preserving Box Refinement", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "07_aos_e12_qualitative_box_refinement_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 08: IR val600 Qualitative Gallery
    fig, axes = plt.subplots(len(ir_gal), 4, figsize=(14.8, 3.6 * len(ir_gal)))
    for ri, it in enumerate(ir_gal):
        axes[ri, 0].imshow(it["po"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 0], it["gt"], "#22C55E", 1.3); axes[ri, 0].set_title(f"IR #{it['id']}: Orig ViT-S", fontsize=8.4, fontweight="bold")
        axes[ri, 1].imshow(it["pd"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 1], it["gt"], "#22C55E", 1.3); axes[ri, 1].set_title("Arm 3 (O6)", fontsize=8.4, fontweight="bold")
        axes[ri, 2].imshow(it["pb"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 2], it["gt"], "#22C55E", 1.3); axes[ri, 2].set_title("E7a Mean Prob", fontsize=8.4, fontweight="bold")
        axes[ri, 3].imshow(it["img"], cmap="gray")
        _dbox(axes[ri, 3], it["gt"], "#22C55E", 1.7)
        _dbox(axes[ri, 3], it["b_orig"], "#EF4444", 1.3, "--")
        _dbox(axes[ri, 3], it["b_e12"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT R--=E1({len(it['b_orig'])}) Y=E12({len(it['b_e12'])})", fontsize=8.3, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12F — ForestPersonsIR val600 ProbMaps & E12 Box Refinement", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_ir_val600_qualitative_fusion_gallery.png"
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
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12f_vits_sat_distill_fusion.json")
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

    out_dir = art_root / "outputs/stage11_12f_vits_sat_distill_fusion"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12f"
    for d in (out_dir, cache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/9] Verifying 15 preserved workbooks, bibs (225/237), 7 fixed checkpoints & strict OOF mapping...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    orig_sha = sha256_file(art_root / ck["vits16_orig_ckpt_rel"])
    assert orig_sha == ck["vits16_orig_ckpt_sha256"], orig_sha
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
            run_name="publication_stage_11_12f_vits_sat_distill_fusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12f",
            tags=("publication", "stage-11-12f", "vits", "sat-distill", "arm3", "e12-fusion", "loso"),
        ),
        config={
            "stage": "11.12F", "device": str(device), "retraining_executed": False,
            "frozen_winner_changed": False, "protected_test_accessed": False,
            "oof_assignment_verified": True, "fp_budget": cfg["fusion_grids"]["fp_budget"],
        },
        job_type="fusion_eval",
    )

    try:
        from forestpersons.segmentation import DinoUNetInspired
        from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec, get_backbone_spec
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
        from scripts.run_phase16c6_dino_unet_thermal import ThermalMaskDataset
        from scripts.run_phase16c7_dino_unet_calibration import load_eval_gt_with_sequences

        pc = cfg["prob_and_feat_caches"]
        print("[1/9] Loading Original ViT-S FP32 caches & generating/loading Arm 3 OOF FP32 prob maps...", flush=True)
        ir_cal_o = _load_ir_npz(art_root / pc["vits_ir_cal_rel"])
        ir_val_o = _load_ir_npz(art_root / pc["vits_ir_val_rel"])
        aos_o = _load_aos_npz(art_root / pc["vits_aos_rel"])
        pop_cal_o = _load_pop_npz(art_root / pc["vits_pop_cal_rel"])
        pop_dev_o = _load_pop_npz(art_root / pc["vits_pop_dev_rel"])

        ir_root = art_root / cfg["datasets"]["ir_dataset_rel"]
        def _load_ir_imgs(split: str, mask_mode: str) -> tuple[np.ndarray, list[str]]:
            ds = ThermalMaskDataset(ir_root, split, mask_mode=mask_mode, training=False, seed=20261210)
            imgs = np.empty((len(ds), 3, 256, 320), dtype=np.float32)
            ids: list[str] = []
            for i in range(len(ds)):
                it = ds[i]
                imgs[i] = it["image"].numpy()
                ids.append(str(int(it["image_id"])))
            return imgs, ids

        ca_imgs, ca_ds_ids = _load_ir_imgs("calibration", "thermal_pseudo_mask")
        va_imgs, va_ds_ids = _load_ir_imgs("val", "box_mask")
        assert ca_ds_ids == ir_cal_o["keys"], "IR cal100 key ordering mismatch!"
        assert va_ds_ids == ir_val_o["keys"], "IR val600 key ordering mismatch!"

        cal_iids, cal_gt_i, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_iids, val_gt_i, _, val_seq_i = load_eval_gt_with_sequences(ir_root, "val")
        ir_cal_ids = [str(x) for x in cal_iids]
        ir_val_ids = [str(x) for x in val_iids]
        ir_cal_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in cal_gt_i.items()}
        ir_val_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in val_gt_i.items()}
        ir_val_seq = {str(k): str(v) for k, v in val_seq_i.items()}
        ir_val_gray = {ir_val_ids[i]: va_imgs[i, 0] for i in range(len(va_imgs))}

        pop_cal = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_cal_split"])
        pop_dev = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_dev_split"])
        assert pop_cal["keys"] == pop_cal_o["keys"], "POP cal200 key ordering mismatch!"
        assert pop_dev["keys"] == pop_dev_o["keys"], "POP dev200 key ordering mismatch!"

        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12f_split_allowed(str(v["split"]), str(v["scene"]))
        src_keys = sorted(th_frame_u8.keys())
        aos_src_imgs = np.stack([
            np.stack([np.asarray(Image.fromarray(th_frame_u8[k], mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0] * 3, axis=0)
            for k in src_keys
        ], axis=0)

        # Build shared ViT-S backbone + Original & Arm 3 decoder instances
        spec_vits = get_backbone_spec("vits16_lvd1689m")
        vits_orig, _ = build_dino_unet_from_spec("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        pl_o = torch.load(art_root / ck["vits16_orig_ckpt_rel"], map_location="cpu", weights_only=False)
        vits_orig.load_trainable_state_dict(pl_o["trainable_state"] if "trainable_state" in pl_o else pl_o)
        vits_orig.to(device).eval()

        vits_dist = DinoUNetInspired(
            vits_orig.backbone, hidden_size=spec_vits.hidden_size, layer_indices=spec_vits.layer_indices,
            image_mean=spec_vits.image_mean, image_std=spec_vits.image_std,
        ).to(device).eval()
        arm3_states: dict[str, dict[str, torch.Tensor]] = {}
        for sc in POSITIVE_AOS_SCENES:
            pl = torch.load(art_root / ck["arm3_oof_ckpts_rel"][sc], map_location="cpu", weights_only=False)
            arm3_states[sc] = pl["trainable_state"] if "trainable_state" in pl else pl

        # Load/build exact FP32 Arm 3 caches
        rep_fold = str(ck["representative_non_aos_fold"])
        vits_dist.load_trainable_state_dict(arm3_states[rep_fold])

        def _cache_grid_probs(name: str, imgs_np: np.ndarray, grid_rel: str, keys: Sequence[str]) -> np.ndarray:
            cp = cache_dir / name
            if cp.is_file():
                with np.load(cp, allow_pickle=False) as z:
                    if [str(k) for k in z["keys"].tolist()] == [str(k) for k in keys]:
                        return z["probs"].astype(np.float32)
            grids = np.load(art_root / grid_rel, mmap_mode="r")
            assert len(grids) == len(imgs_np), f"Grid len mismatch {name}: {len(grids)} vs {len(imgs_np)}"
            probs = _infer_probs_from_grids(vits_dist, imgs_np, grids, device, batch_size=16)
            np.savez_compressed(cp, keys=np.array([str(k) for k in keys]), probs=probs, fold=np.array(rep_fold))
            return probs

        p_arm3_ir_cal = _cache_grid_probs("arm3_ir_cal100_fp32.npz", ca_imgs, pc["vs_ir_ca_grids_rel"], ir_cal_o["keys"])
        p_arm3_ir_val = _cache_grid_probs("arm3_ir_val600_fp32.npz", va_imgs, pc["vs_ir_va_grids_rel"], ir_val_o["keys"])
        p_arm3_pop_dev = _cache_grid_probs("arm3_pop_dev200_fp32.npz", pop_dev["imgs"], pc["vs_pop_dev_grids_rel"], pop_dev["keys"])

        cp_pop_cal = cache_dir / "arm3_pop_cal200_fp32.npz"
        if cp_pop_cal.is_file():
            with np.load(cp_pop_cal, allow_pickle=False) as z:
                p_arm3_pop_cal = z["probs"].astype(np.float32)
        else:
            p_arm3_pop_cal = _infer_probs_full(vits_dist, pop_cal["imgs"], device, batch_size=16)
            np.savez_compressed(cp_pop_cal, keys=np.array(pop_cal["keys"]), probs=p_arm3_pop_cal, fold=np.array(rep_fold))

        # AOS strict OOF probability maps (positive scene s -> ONLY fold s; empty F8/F10 -> rep fold O6)
        cp_aos = cache_dir / "arm3_aos_oof_fp32.npz"
        if cp_aos.is_file():
            with np.load(cp_aos, allow_pickle=False) as z:
                assert [str(k) for k in z["keys"].tolist()] == src_keys
                p_arm3_aos = z["probs"].astype(np.float32)
        else:
            g_aos = np.load(art_root / pc["vs_aos_src_grids_rel"], mmap_mode="r")
            assert len(g_aos) == len(src_keys)
            p_arm3_aos = np.empty((len(src_keys), 256, 320), dtype=np.float32)
            for sc in POSITIVE_AOS_SCENES + ("F8", "F10"):
                use_fold = oof_assign[sc] if sc in oof_assign else rep_fold
                vits_dist.load_trainable_state_dict(arm3_states[use_fold])
                idxs = [i for i, k in enumerate(src_keys) if k.split(":")[0] == sc]
                if not idxs:
                    continue
                sub_p = _infer_probs_from_grids(vits_dist, aos_src_imgs[idxs], g_aos[idxs], device, batch_size=16)
                for loc_i, glob_i in enumerate(idxs):
                    p_arm3_aos[glob_i] = sub_p[loc_i]
            np.savez_compressed(cp_aos, keys=np.array(src_keys), probs=p_arm3_aos)

        # 6-fold empty-scene consistency check on F8/F10
        g_aos_emp = np.load(art_root / pc["vs_aos_src_grids_rel"], mmap_mode="r")
        emp_vps = [v for v in vp_list if v["is_empty"]]
        emp_fks = sorted({f"{v['scene']}:{fi:04d}" for v in emp_vps for fi in v["view_indices"]})
        emp_idxs = [src_keys.index(fk) for fk in emp_fks]
        emp_consistency: list[dict[str, Any]] = []
        for f_sc in POSITIVE_AOS_SCENES:
            vits_dist.load_trainable_state_dict(arm3_states[f_sc])
            pe = _infer_probs_from_grids(vits_dist, aos_src_imgs[emp_idxs], g_aos_emp[emp_idxs], device, batch_size=16)
            dd_e = extract_dets_from_prob_dict({fk: pe[i] for i, fk in enumerate(emp_fks)}, {fk: (512, 512) for fk in emp_fks}, mask_threshold=0.30, min_area=64, score_agg="p90")
            mv_e = _build_mv_from_src_dets(emp_vps, K, dd_e, conf_floor=0.50, rescue_thr=0.995)
            n_fp_e = sum(1 for v in emp_vps for p in mv_e[str(v["vp_id"])] if float(p.confidence) >= 0.99)
            emp_consistency.append({"fold": f_sc, "empty_vps": len(emp_vps), "raw_fp_at_099": n_fp_e, "empty_FP_rate": round(n_fp_e / max(len(emp_vps), 1), 4)})
        print(f"  [6-fold empty F8/F10 check] {emp_consistency}", flush=True)

        # Restore O6 for compute benchmark
        vits_dist.load_trainable_state_dict(arm3_states[rep_fold])

        # Align Original ViT-S AOS src prob maps
        aos_src_idx_map = {k[len("src::"):]: i for i, k in enumerate(aos_o["keys"]) if k.startswith("src::")}
        p_orig_aos = np.stack([aos_o["probs"][aos_src_idx_map[k]] for k in src_keys], axis=0).astype(np.float32)

        # [2/9] Spatial Alignment & Complementarity Audit
        print("[2/9] Running FP32 spatial alignment & complementarity audit across all 5 splits...", flush=True)
        align_rows = [
            verify_pair_alignment_record("Orig_vs_Arm3O6", "IR_cal100", ir_cal_o["probs"], ir_cal_o["keys"], p_arm3_ir_cal, ir_cal_o["keys"], sizes_a=ir_cal_o["sizes"], sizes_b=ir_cal_o["sizes"]),
            verify_pair_alignment_record("Orig_vs_Arm3O6", "IR_val600", ir_val_o["probs"], ir_val_o["keys"], p_arm3_ir_val, ir_val_o["keys"], sizes_a=ir_val_o["sizes"], sizes_b=ir_val_o["sizes"]),
            verify_pair_alignment_record("Orig_vs_Arm3OOF", "AOS_1594_src", p_orig_aos, src_keys, p_arm3_aos, src_keys),
            verify_pair_alignment_record("Orig_vs_Arm3O6", "POP_cal200", pop_cal_o["probs"], pop_cal_o["keys"], p_arm3_pop_cal, pop_cal_o["keys"], sizes_a=pop_cal["sizes"], sizes_b=pop_cal["sizes"]),
            verify_pair_alignment_record("Orig_vs_Arm3O6", "POP_dev200", pop_dev_o["probs"], pop_dev_o["keys"], p_arm3_pop_dev, pop_dev_o["keys"], sizes_a=pop_dev["sizes"], sizes_b=pop_dev["sizes"]),
        ]
        for ar in align_rows:
            print(f"  [align] {ar['split']:14s} | r={ar['pixel_pearson_r']:.4f} | fg_dice={ar['fg_dice']:.4f} | orig_only={ar['model_a_only_fg_px']} | arm3_only={ar['model_b_only_fg_px']}", flush=True)

        # [3/9] Honest Dual-Model Compute & Memory Benchmark
        print("[3/9] Benchmarking honest dual-model compute overhead on local device...", flush=True)
        compute_info = measure_dual_model_compute_overhead(
            vits_orig, vits_dist, torch.from_numpy(va_imgs[:1]), device, n_warmup=6, n_iters=30
        )
        print(f"  [compute] single={compute_info['single_orig_ms']:.2f} ms | shared_dual={compute_info['shared_backbone_dual_decoder_ms']:.2f} ms (+{compute_info['shared_overhead_pct']:.1f}%) | indep_2m={compute_info['independent_two_model_ms']:.2f} ms (+{compute_info['independent_overhead_pct']:.1f}%)", flush=True)
        del vits_orig, vits_dist
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # [4/9] IR val600 & POP dev200 Suites
        print("[4/9] Running E1-E8, E11 CTRL & E12 on IR val600 & POP dev200...", flush=True)
        ir_cal_po = {k: ir_cal_o["probs"][i] for i, k in enumerate(ir_cal_o["keys"])}
        ir_cal_pd = {k: p_arm3_ir_cal[i] for i, k in enumerate(ir_cal_o["keys"])}
        ir_val_po = {k: ir_val_o["probs"][i] for i, k in enumerate(ir_val_o["keys"])}
        ir_val_pd = {k: p_arm3_ir_val[i] for i, k in enumerate(ir_val_o["keys"])}
        ir_cal_sz = dict(zip(ir_cal_o["keys"], ir_cal_o["sizes"]))
        ir_val_sz = dict(zip(ir_val_o["keys"], ir_val_o["sizes"]))

        ir_rows, ir_ev_map, ir_vis_rows, e12_ab_ir = _run_ir_or_pop_suite(
            "ForestPersonsIR_val600",
            cal_ids=ir_cal_ids, cal_gt=ir_cal_gt, cal_po=ir_cal_po, cal_pd=ir_cal_pd, cal_sizes=ir_cal_sz,
            eval_ids=ir_val_ids, eval_gt=ir_val_gt, eval_po=ir_val_po, eval_pd=ir_val_pd, eval_sizes=ir_val_sz,
            eval_groups=ir_val_seq, cfg=cfg, use_fixed_a64_thr=True, gray_by_id=ir_val_gray,
        )
        assert abs(ir_ev_map["E1_orig_vits"]["R50"] - 0.9550) < 0.002, ir_ev_map["E1_orig_vits"]
        assert abs(ir_ev_map["E1_orig_vits"]["AP75"] - 0.7938) < 0.005, ir_ev_map["E1_orig_vits"]
        assert abs(ir_ev_map["E2_sat_dist_arm3"]["R50"] - 0.9617) < 0.002, ir_ev_map["E2_sat_dist_arm3"]
        assert abs(ir_ev_map["E2_sat_dist_arm3"]["AP75"] - 0.8488) < 0.005, ir_ev_map["E2_sat_dist_arm3"]
        print(f"  [IR VERIFIED] E1 R50={ir_ev_map['E1_orig_vits']['R50']:.4f}/AP75={ir_ev_map['E1_orig_vits']['AP75']:.4f} | E2 R50={ir_ev_map['E2_sat_dist_arm3']['R50']:.4f}/AP75={ir_ev_map['E2_sat_dist_arm3']['AP75']:.4f}", flush=True)

        pop_cal_po = {k: pop_cal_o["probs"][i] for i, k in enumerate(pop_cal_o["keys"])}
        pop_cal_pd = {k: p_arm3_pop_cal[i] for i, k in enumerate(pop_cal_o["keys"])}
        pop_dev_po = {k: pop_dev_o["probs"][i] for i, k in enumerate(pop_dev_o["keys"])}
        pop_dev_pd = {k: p_arm3_pop_dev[i] for i, k in enumerate(pop_dev_o["keys"])}
        pop_cal_sz = dict(zip(pop_cal["keys"], pop_cal["sizes"]))
        pop_dev_sz = dict(zip(pop_dev["keys"], pop_dev["sizes"]))

        pop_zs_rows, pop_zs_map, pop_zs_vis, _ = _run_ir_or_pop_suite(
            "POP_dev200_ZS_a64",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_po=pop_cal_po, cal_pd=pop_cal_pd, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_po=pop_dev_po, eval_pd=pop_dev_pd, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=True,
        )
        pop_rc_rows, pop_rc_map, _, _ = _run_ir_or_pop_suite(
            "POP_dev200_Recal_cal200",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_po=pop_cal_po, cal_pd=pop_cal_pd, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_po=pop_dev_po, eval_pd=pop_dev_pd, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=False,
        )

        # [5/9] Real AOS Zenodo 4024677 (E1-E12, strict 6-fold OOF LOSO + nested dev calibration!)
        print("[5/9] Running E1-E12 on AOS Zenodo 4024677 (40 non-TEST vps, strict OOF LOSO)...", flush=True)
        fg = cfg["fusion_grids"]
        fp_b = float(fg["fp_budget"])
        src_po_d = {k: p_orig_aos[i] for i, k in enumerate(src_keys)}
        src_pd_d = {k: p_arm3_aos[i] for i, k in enumerate(src_keys)}
        aos_sz = {k: (512, 512) for k in src_keys}
        src_do = extract_dets_from_prob_dict(src_po_d, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_dd = extract_dets_from_prob_dict(src_pd_d, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")

        mv_o = _build_mv_from_src_dets(vp_list, K, src_do, conf_floor=0.50, rescue_thr=0.995)
        mv_d = _build_mv_from_src_dets(vp_list, K, src_dd, conf_floor=0.50, rescue_thr=0.995)
        mv_od = {k: _preds_to_dicts(v) for k, v in mv_o.items()}
        mv_dd = {k: _preds_to_dicts(v) for k, v in mv_d.items()}

        ev_E1 = evaluate_40vp_dual_loso(vp_list, mv_o, fp_budget=fp_b)
        assert abs(ev_E1["FROC25_0425"] - 0.9948) < 0.002, ev_E1
        assert abs(ev_E1["LOSO_R25_micro"] - 0.9844) < 0.002, ev_E1
        assert abs(ev_E1["LOSO_R25_macro"] - 0.9750) < 0.002, ev_E1
        assert abs(ev_E1["AP50"] - 0.3143) < 0.003, ev_E1
        ev_E1 = evaluate_40vp_dual_loso(vp_list, mv_o, baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)

        ev_E2 = evaluate_40vp_dual_loso(vp_list, mv_d, baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)
        assert abs(ev_E2["LOSO_R25_micro"] - 0.9375) < 0.003, ev_E2
        assert abs(ev_E2["AP50"] - 0.6111) < 0.005, ev_E2
        print(f"  [AOS VERIFIED] E1 R25m={ev_E1['LOSO_R25_micro']:.4f}/AP50={ev_E1['AP50']:.4f}/FP={ev_E1['LOSO_FP25']:.4f} | E2 R25m={ev_E2['LOSO_R25_micro']:.4f}/AP50={ev_E2['AP50']:.4f}/FP={ev_E2['LOSO_FP25']:.4f}", flush=True)

        aos_rows: list[dict[str, Any]] = []
        aos_ev_map: dict[str, dict[str, Any]] = {}
        aos_scene_rows: list[dict[str, Any]] = []
        nested_cal_rows: list[dict[str, Any]] = []

        def _reg_aos(eid: str, lbl: str, order: str, preds_map: Mapping[str, Sequence[EvaluationPrediction]], note: str = "") -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(vp_list, preds_map, baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)
            aos_ev_map[eid] = ev
            # Also get full COCO AP/R75 pooled
            flat_gt = [g for v in vp_list for g in v["gts"]]
            flat_pr = [p for v in vp_list for p in ev["op_preds"].get(str(v["vp_id"]), [])]
            # Wait: op_preds is dicts; use raw preds_map for COCO AP & eval suite
            all_vps_s = [str(v["vp_id"]) for v in vp_list]
            su = evaluate_sar_detection_suite(flat_gt, [p for vid in all_vps_s for p in preds_map.get(vid, [])], all_vps_s, confidence_threshold=0.99, fp_budgets=(fp_b,))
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
                "tp25_gained_vs_E1": ev["decomp"]["tp_rescued_vs_A"],
                "tp25_lost_vs_E1": ev["decomp"]["th_lost_vs_A"],
                "fp_net_delta_vs_E1": ev["decomp"]["fp_net_delta"],
                "params": note,
            })
            for sc in POS_SCENES:
                aos_scene_rows.append({"exp_id": eid, "short_label": lbl, "scene": sc, **ev["per_scene"][sc]})
            return ev

        _reg_aos("E1_orig_vits", "E1: Orig ViT-S MR-25", "E1_baseline", mv_o, "single_16c7_a64")
        _reg_aos("E2_sat_dist_arm3", "E2: Arm 3 OOF MR-25", "E2_baseline", mv_d, "strict_oof_O1..O6")

        # E10 (Order 2: Independent MR-25 -> Fusion)
        for eid, lbl, meth, kw in [
            ("E10a_mv_nms", "E10a [MV→F]: NMS Union", "nms_union", {"nms_iou": 0.50}),
            ("E10b_mv_wbf", "E10b [MV→F]: WBF (0.50)", "wbf", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E10c_mv_rescue", "E10c [MV→F]: Orig+Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "loc_w_vits": 0.40, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E10d_mv_locref", "E10d [MV→F]: LocRef (0.40)", "loc_refine", {"loc_w_vits": 0.40, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E10e_mv_selective", "E10e [MV→F]: Selective", "selective_low_conf", {"protect_thr": 0.992, "rescue_floor": 0.99, "loc_w_vits": 0.40, "iou_match": 0.25, "center_tol_px": 18.0}),
        ]:
            pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_od[str(v["vp_id"])], mv_dd[str(v["vp_id"])], method=meth, **kw)) for v in vp_list}
            _reg_aos(eid, lbl, "Order2_MV_then_Fuse", pm, str(kw))

        # E11: Same-modality agreement diagnostic control
        ag_pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_od[str(v["vp_id"])], mv_dd[str(v["vp_id"])], method="agree_only_ctrl", w_vits=0.50, iou_match=0.25, center_tol_px=18.0)) for v in vp_list}
        _reg_aos("E11_CTRL_agree_only", "E11 CTRL: Agree Only", "E11_CTRL", ag_pm, "diagnostic_only")

        # E9 (Order 1: Per-view Fusion -> Canonical MR-25)
        pb_mean = {fk: blend_prob_maps_fp32(src_po_d[fk], src_pd_d[fk], mode="weighted", w_vits=0.50) for fk in src_keys}
        pb_max = {fk: blend_prob_maps_fp32(src_po_d[fk], src_pd_d[fk], mode="max", w_vits=0.50) for fk in src_keys}
        pb_sel = {fk: blend_prob_maps_fp32(src_po_d[fk], src_pd_d[fk], mode="selective_low_conf", w_vits=0.50) for fk in src_keys}
        for eid, lbl, pmaps in [
            ("E9a_pv_prob_mean", "E9a [F→MV]: Prob Mean (50/50)", pb_mean),
            ("E9b_pv_prob_max", "E9b [F→MV]: Prob Max", pb_max),
            ("E9f_pv_prob_sel", "E9f [F→MV]: Prob Selective", pb_sel),
        ]:
            dets = extract_dets_from_prob_dict(pmaps, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", _build_mv_from_src_dets(vp_list, K, dets, conf_floor=0.50, rescue_thr=0.995), eid)

        # Precompute E9c weighted prob-map candidates for STRICT nested LOSO
        pb_grid_mv: dict[float, dict[str, list[EvaluationPrediction]]] = {}
        pb_grid_ev: dict[float, dict[str, Any]] = {}
        for w in fg["prob_weights_orig"]:
            pmaps_w = {fk: blend_prob_maps_fp32(src_po_d[fk], src_pd_d[fk], mode="weighted", w_vits=float(w)) for fk in src_keys}
            dw = extract_dets_from_prob_dict(pmaps_w, aos_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            mv_w = _build_mv_from_src_dets(vp_list, K, dw, conf_floor=0.50, rescue_thr=0.995)
            pb_grid_mv[float(w)] = mv_w
            pb_grid_ev[float(w)] = evaluate_40vp_dual_loso(vp_list, mv_w, fp_budget=fp_b)
        e9c_nested_preds: dict[str, list[EvaluationPrediction]] = {}
        for held_sc in POSITIVE_AOS_SCENES:
            res_n = select_nested_loso_params_aos(
                held_sc,
                [{"w_orig": float(w)} for w in fg["prob_weights_orig"]],
                lambda p, devs: _eval_aos_subset(vp_list, pb_grid_mv[float(p["w_orig"])], devs, fp_budget=fp_b),
                objective="prob_blend_r25_ap50",
                fp_budget=fp_b,
            )
            nested_cal_rows.append({"exp_id": "E9c_pv_prob_nested", "held_out_scene": held_sc, "dev_scenes": res_n["dev_scenes"], "feasible": res_n["feasible"], "chosen_params": str(res_n["params"]), **res_n["dev_metrics"]})
            w_sel = float(res_n["params"]["w_orig"])
            for v in vp_list:
                if v["scene"] == held_sc:
                    e9c_nested_preds[str(v["vp_id"])] = pb_grid_mv[w_sel][str(v["vp_id"])]
        for v in emp_vps:
            # Empty scenes use fixed equal-weight 0.50 to avoid peeking
            e9c_nested_preds[str(v["vp_id"])] = pb_grid_mv[0.50][str(v["vp_id"])]
        _reg_aos("E9c_pv_prob_nested", "E9c [F→MV]: Prob W (Nested)", "Order1_Fuse_then_MV", e9c_nested_preds, "nested_5scene_loso")

        for eid, lbl, meth, kw, cf in [
            ("E9d_pv_wbf", "E9d [F→MV]: Per-View WBF", "wbf", {"w_vits": 0.50, "iou_match": 0.25, "center_tol_px": 18.0}, 0.40),
            ("E9e_pv_rescue", "E9e [F→MV]: Per-View Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "loc_w_vits": 0.40, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
        ]:
            dets = {fk: fuse_thermal_pair_frame(src_do[fk], src_dd[fk], method=meth, **kw) for fk in src_keys}
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", _build_mv_from_src_dets(vp_list, K, dets, conf_floor=cf, rescue_thr=0.995), str(kw))

        # E12 (PRINCIPAL HYPOTHESIS): Recall-Preserving Localization Refinement (E12a post-MV & E12b per-view)
        print("  [E12] Running strict nested-LOSO grid & w_orig ablations (post-MV & per-view)...", flush=True)
        e12_ab_aos: list[dict[str, Any]] = []
        e12_cands_aos = [
            {"w_orig": float(w), "iou_match": float(im), "min_dist_conf": float(mc)}
            for w in fg["e12_w_orig_grid"]
            for im in (0.15, 0.25)
            for mc in (0.50, 0.80)
        ]

        # Precompute E12a (post-MV) candidate prediction maps
        e12a_maps: dict[tuple[float, float, float], dict[str, list[EvaluationPrediction]]] = {}
        e12a_stats: dict[tuple[float, float, float], dict[str, int]] = {}
        for prm in e12_cands_aos:
            key = (prm["w_orig"], prm["iou_match"], prm["min_dist_conf"])
            pm: dict[str, list[EvaluationPrediction]] = {}
            st_tot = {"n_orig": 0, "n_refined": 0, "n_unmatched": 0, "n_rejected_guard": 0}
            for v in vp_list:
                vid = str(v["vp_id"])
                dd, st = fuse_recall_preserving_loc_refine(
                    mv_od[vid], mv_dd[vid], w_orig=key[0], iou_match=key[1], center_tol_px=float(fg["e12_center_tol_px"]),
                    min_dist_conf=key[2], min_area_ratio=float(fg["e12_area_ratio_bounds"][0]),
                    max_area_ratio=float(fg["e12_area_ratio_bounds"][1]), max_shift_frac=float(fg["e12_max_shift_frac"]),
                    img_size_wh=(512, 512),
                )
                pm[vid] = _dicts_to_preds(vid, dd)
                for k_s in st_tot:
                    st_tot[k_s] += int(st[k_s])
            e12a_maps[key] = pm
            e12a_stats[key] = st_tot

        # Record E12a w_orig ablation at (iou=0.25, mc=0.50)
        for w in fg["e12_w_orig_grid"]:
            key = (float(w), 0.25, 0.50)
            ev_w = evaluate_40vp_dual_loso(vp_list, e12a_maps[key], baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)
            e12_ab_aos.append({
                "mode": "E12a_postmv", "w_orig": float(w), "iou_match": 0.25, "min_dist_conf": 0.50,
                "R25_micro": ev_w["LOSO_R25_micro"], "dR25_vs_E1": round(ev_w["LOSO_R25_micro"] - ev_E1["LOSO_R25_micro"], 5),
                "R50": ev_w["LOSO_R50"], "AP50": ev_w["AP50"], "FP25": ev_w["LOSO_FP25"], "empty_FP": ev_w["empty_FP"],
                "ctr_err_px": ev_w["ctr_err_px"], "tp25_gained": ev_w["decomp"]["tp_rescued_vs_A"],
                "tp25_lost": ev_w["decomp"]["th_lost_vs_A"], **e12a_stats[key],
            })

        e12a_nested_preds: dict[str, list[EvaluationPrediction]] = {}
        for held_sc in POSITIVE_AOS_SCENES:
            res_n = select_nested_loso_params_aos(
                held_sc, e12_cands_aos,
                lambda p, devs: _eval_aos_subset(vp_list, e12a_maps[(float(p["w_orig"]), float(p["iou_match"]), float(p["min_dist_conf"]))], devs, fp_budget=fp_b),
                objective="e12_loc_preserve_r25",
                orig_dev_r25_fn=lambda devs: _eval_aos_subset(vp_list, mv_o, devs, fp_budget=fp_b)["R25_micro"],
                fp_budget=fp_b,
            )
            nested_cal_rows.append({"exp_id": "E12a_postmv_nested", "held_out_scene": held_sc, "dev_scenes": res_n["dev_scenes"], "feasible": res_n["feasible"], "chosen_params": str(res_n["params"]), **res_n["dev_metrics"]})
            ckey = (float(res_n["params"]["w_orig"]), float(res_n["params"]["iou_match"]), float(res_n["params"]["min_dist_conf"]))
            for v in vp_list:
                if v["scene"] == held_sc:
                    e12a_nested_preds[str(v["vp_id"])] = e12a_maps[ckey][str(v["vp_id"])]
        for v in emp_vps:
            e12a_nested_preds[str(v["vp_id"])] = e12a_maps[(0.20, 0.25, 0.50)][str(v["vp_id"])]
        _reg_aos("E12a_postmv_nested", "E12a [MV→Ref]: Rec-Pres (Nested)", "E12_principal", e12a_nested_preds, "nested_5scene_loso")

        # Also log fixed E12a (w=0.00 full distilled box on matched orig candidates!)
        _reg_aos("E12a_postmv_w000", "E12a [MV→Ref]: Rec-Pres (w=0.0)", "E12_principal", e12a_maps[(0.0, 0.25, 0.50)], "w_orig=0.0,iou=0.25,mc=0.50")

        # Precompute E12b (per-view recall-preserving -> MR-25)
        e12b_maps: dict[tuple[float, float, float], dict[str, list[EvaluationPrediction]]] = {}
        e12b_stats: dict[tuple[float, float, float], dict[str, int]] = {}
        for w in fg["e12_w_orig_grid"]:
            key = (float(w), 0.25, 0.50)
            src_ref: dict[str, list[dict[str, Any]]] = {}
            st_tot = {"n_orig": 0, "n_refined": 0, "n_unmatched": 0, "n_rejected_guard": 0}
            for fk in src_keys:
                dd, st = fuse_recall_preserving_loc_refine(
                    src_do[fk], src_dd[fk], w_orig=key[0], iou_match=key[1], center_tol_px=float(fg["e12_center_tol_px"]),
                    min_dist_conf=key[2], min_area_ratio=float(fg["e12_area_ratio_bounds"][0]),
                    max_area_ratio=float(fg["e12_area_ratio_bounds"][1]), max_shift_frac=float(fg["e12_max_shift_frac"]),
                    img_size_wh=(512, 512),
                )
                src_ref[fk] = dd
                for k_s in st_tot:
                    st_tot[k_s] += int(st[k_s])
            mv_r = _build_mv_from_src_dets(vp_list, K, src_ref, conf_floor=0.50, rescue_thr=0.995)
            e12b_maps[key] = mv_r
            e12b_stats[key] = st_tot
            ev_w = evaluate_40vp_dual_loso(vp_list, mv_r, baseline_op_preds=ev_E1["op_preds"], fp_budget=fp_b)
            e12_ab_aos.append({
                "mode": "E12b_perview", "w_orig": float(w), "iou_match": 0.25, "min_dist_conf": 0.50,
                "R25_micro": ev_w["LOSO_R25_micro"], "dR25_vs_E1": round(ev_w["LOSO_R25_micro"] - ev_E1["LOSO_R25_micro"], 5),
                "R50": ev_w["LOSO_R50"], "AP50": ev_w["AP50"], "FP25": ev_w["LOSO_FP25"], "empty_FP": ev_w["empty_FP"],
                "ctr_err_px": ev_w["ctr_err_px"], "tp25_gained": ev_w["decomp"]["tp_rescued_vs_A"],
                "tp25_lost": ev_w["decomp"]["th_lost_vs_A"], **st_tot,
            })

        e12b_cands = [{"w_orig": float(w), "iou_match": 0.25, "min_dist_conf": 0.50} for w in fg["e12_w_orig_grid"]]
        e12b_nested_preds: dict[str, list[EvaluationPrediction]] = {}
        for held_sc in POSITIVE_AOS_SCENES:
            res_n = select_nested_loso_params_aos(
                held_sc, e12b_cands,
                lambda p, devs: _eval_aos_subset(vp_list, e12b_maps[(float(p["w_orig"]), 0.25, 0.50)], devs, fp_budget=fp_b),
                objective="e12_loc_preserve_r25",
                orig_dev_r25_fn=lambda devs: _eval_aos_subset(vp_list, mv_o, devs, fp_budget=fp_b)["R25_micro"],
                fp_budget=fp_b,
            )
            nested_cal_rows.append({"exp_id": "E12b_perview_nested", "held_out_scene": held_sc, "dev_scenes": res_n["dev_scenes"], "feasible": res_n["feasible"], "chosen_params": str(res_n["params"]), **res_n["dev_metrics"]})
            ckey = (float(res_n["params"]["w_orig"]), 0.25, 0.50)
            for v in vp_list:
                if v["scene"] == held_sc:
                    e12b_nested_preds[str(v["vp_id"])] = e12b_maps[ckey][str(v["vp_id"])]
        for v in emp_vps:
            e12b_nested_preds[str(v["vp_id"])] = e12b_maps[(0.20, 0.25, 0.50)][str(v["vp_id"])]
        _reg_aos("E12b_perview_nested", "E12b [PV→MR25]: Rec-Pres (Nested)", "E12_principal", e12b_nested_preds, "nested_5scene_loso")
        _reg_aos("E12b_perview_w000", "E12b [PV→MR25]: Rec-Pres (w=0.0)", "E12_principal", e12b_maps[(0.0, 0.25, 0.50)], "w_orig=0.0,iou=0.25,mc=0.50")

        # [6/9] Paired Statistical Tests (B=5,000 + exact sign-flip + Holm-Bonferroni)
        print("[6/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        n_boot = int(cfg["statistics"]["bootstrap_resamples"])
        seed = int(cfg["statistics"]["seed"])
        aos_stats = compute_stage11_12a_holm_contrasts(
            aos_ev_map,
            [
                ("AOS_vs_E1", "E2 Arm3 - E1 Orig", "E2_sat_dist_arm3", "E1_orig_vits"),
                ("AOS_vs_E1", "E9a ProbMean - E1", "E9a_pv_prob_mean", "E1_orig_vits"),
                ("AOS_vs_E1", "E9b ProbMax - E1", "E9b_pv_prob_max", "E1_orig_vits"),
                ("AOS_vs_E1", "E9c ProbW - E1", "E9c_pv_prob_nested", "E1_orig_vits"),
                ("AOS_vs_E1", "E10b MV->WBF - E1", "E10b_mv_wbf", "E1_orig_vits"),
                ("AOS_vs_E1", "E10d MV->LocRef - E1", "E10d_mv_locref", "E1_orig_vits"),
                ("AOS_vs_E1", "E12a Nested - E1", "E12a_postmv_nested", "E1_orig_vits"),
                ("AOS_vs_E1", "E12a w0 - E1", "E12a_postmv_w000", "E1_orig_vits"),
                ("AOS_vs_E1", "E12b Nested - E1", "E12b_perview_nested", "E1_orig_vits"),
                ("AOS_vs_E1", "E12b w0 - E1", "E12b_perview_w000", "E1_orig_vits"),
                ("AOS_vs_E1", "E11 CTRL - E1", "E11_CTRL_agree_only", "E1_orig_vits"),
                ("AOS_vs_E2", "E12a Nested - E2 Arm3", "E12a_postmv_nested", "E2_sat_dist_arm3"),
                ("AOS_vs_E2", "E12b Nested - E2 Arm3", "E12b_perview_nested", "E2_sat_dist_arm3"),
                ("AOS_vs_E2", "E9c ProbW - E2 Arm3", "E9c_pv_prob_nested", "E2_sat_dist_arm3"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        ir_stats = compute_image_level_holm_contrasts(
            ir_ev_map,
            [
                ("IR_val600", "E2 Arm3 - E1 Orig", "E2_sat_dist_arm3", "E1_orig_vits"),
                ("IR_val600", "E7a Mean - E1", "E7a_prob_mean", "E1_orig_vits"),
                ("IR_val600", "E7c Weighted - E1", "E7c_prob_weighted", "E1_orig_vits"),
                ("IR_val600", "E4 WBF - E1", "E4_wbf", "E1_orig_vits"),
                ("IR_val600", "E12 - E1", "E12_recall_pres_locref", "E1_orig_vits"),
                ("IR_val600", "E12 - E2 Arm3", "E12_recall_pres_locref", "E2_sat_dist_arm3"),
                ("IR_val600", "E11 CTRL - E1", "E11_CTRL_agree_only", "E1_orig_vits"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        pop_stats = compute_image_level_holm_contrasts(
            pop_zs_map,
            [
                ("POP_dev200_ZS", "E2 Arm3 - E1 Orig", "E2_sat_dist_arm3", "E1_orig_vits"),
                ("POP_dev200_ZS", "E7a Mean - E1", "E7a_prob_mean", "E1_orig_vits"),
                ("POP_dev200_ZS", "E12 - E1", "E12_recall_pres_locref", "E1_orig_vits"),
                ("POP_dev200_ZS", "E11 CTRL - E1", "E11_CTRL_agree_only", "E1_orig_vits"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        all_stats = aos_stats + ir_stats + pop_stats
        for sr in all_stats:
            sr["evidence_note"] = "exploratory_repeated_dev_split"

        # Compute Pareto / Compute Table
        pareto_rows: list[dict[str, Any]] = []
        for r in aos_rows:
            is_pareto = False
            if r["fp_budget_ok"]:
                dominated = any(
                    o["fp_budget_ok"] and o["exp_id"] != r["exp_id"]
                    and o["LOSO_R25_micro"] >= r["LOSO_R25_micro"] and o["AP50"] >= r["AP50"]
                    and (o["LOSO_R25_micro"] > r["LOSO_R25_micro"] or o["AP50"] > r["AP50"])
                    for o in aos_rows
                )
                is_pareto = not dominated
            is_single = r["exp_id"] in ("E1_orig_vits", "E2_sat_dist_arm3")
            lat_shared = compute_info["single_orig_ms"] if is_single else compute_info["shared_backbone_dual_decoder_ms"]
            lat_indep = compute_info["single_orig_ms"] if is_single else compute_info["independent_two_model_ms"]
            pareto_rows.append({
                "exp_id": r["exp_id"], "short_label": r["short_label"], "order": r["order"],
                "LOSO_R25_micro": r["LOSO_R25_micro"], "LOSO_R50": r["LOSO_R50"], "AP50": r["AP50"],
                "LOSO_FP25": r["LOSO_FP25"], "fp_budget_ok": r["fp_budget_ok"], "empty_FP": r["empty_FP"],
                "pareto_R25_vs_AP50": is_pareto,
                "latency_shared_bb_ms": lat_shared, "latency_indep_2m_ms": lat_indep,
                "overhead_shared_pct": 0.0 if is_single else compute_info["shared_overhead_pct"],
            })

        # [7/9] Export CSVs
        print("[7/9] Exporting 9 structured CSVs & generating 8 PNG figures...", flush=True)
        _write_csv(doc_dir / "checkpoint_and_alignment_audit.csv", align_rows)
        _write_csv(doc_dir / "ir_val600_experiments_e1_to_e12.csv", ir_rows)
        _write_csv(doc_dir / "ir_val600_visibility_size_and_frag.csv", ir_vis_rows + pop_zs_vis)
        _write_csv(doc_dir / "aos_40vp_experiments_e1_to_e12.csv", aos_rows)
        _write_csv(doc_dir / "aos_40vp_per_scene_and_nested_cal.csv", nested_cal_rows + aos_scene_rows)
        _write_csv(doc_dir / "pop_dev200_experiments_e1_to_e12.csv", pop_zs_rows + pop_rc_rows)
        _write_csv(doc_dir / "e12_recall_preserving_ablation_and_loc.csv", e12_ab_aos + e12_ab_ir)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", all_stats)
        _write_csv(doc_dir / "compute_overhead_and_pareto.csv", pareto_rows)

        # Galleries
        aos_gal: list[dict[str, Any]] = []
        for sc in ("O1", "O5", "O6", "F8"):
            v = next(x for x in vp_list if x["scene"] == sc)
            fk = str(v["ref_fkey"])
            vid = str(v["vp_id"])
            g_im = np.asarray(th_frame_u8[fk], dtype=np.float32) / 255.0
            po, pd_ = src_po_d[fk], src_pd_d[fk]
            aos_gal.append({
                "scene": sc, "img": g_im, "po": po, "pd": pd_,
                "pb": blend_prob_maps_fp32(po, pd_, mode="weighted", w_vits=0.50),
                "gt": [g.box for g in v["gts"]],
                "b_orig": [d["box"] for d in ev_E1["op_preds"].get(vid, [])],
                "b_e12": [d["box"] for d in aos_ev_map["E12a_postmv_nested"]["op_preds"].get(vid, [])],
            })
        ir_gal: list[dict[str, Any]] = []
        for idx in (5, 120, 340):
            k = ir_val_o["keys"][idx]
            fn = ir_val_o["file_names"][idx]
            with Image.open(ir_root / "images" / fn) as im:
                g_im = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            po, pd_ = ir_val_po[k], ir_val_pd[k]
            ir_gal.append({
                "id": k, "img": g_im, "po": po, "pd": pd_,
                "pb": blend_prob_maps_fp32(po, pd_, mode="weighted", w_vits=0.50),
                "gt": [g.box for g in ir_val_gt[k]],
                "b_orig": [d["box"] for d in ir_ev_map["E1_orig_vits"]["op_preds"].get(k, [])],
                "b_e12": [d["box"] for d in ir_ev_map["E12_recall_pres_locref"]["op_preds"].get(k, [])],
            })
        figs = _generate_8_figures(
            fig_dir, aos_rows=aos_rows, e12_ab_aos=e12_ab_aos, e12_ab_ir=e12_ab_ir,
            ir_rows=ir_rows, pop_zs_rows=pop_zs_rows, pop_rc_rows=pop_rc_rows,
            compute_info=compute_info, align_rows=align_rows, aos_gal=aos_gal, ir_gal=ir_gal,
        )

        # [8/9] Build 138-sheet cumulative workbook
        print("[8/9] Building 138-sheet cumulative workbook...", flush=True)
        sheets: list[tuple[str, Sequence[Mapping[str, Any]]]] = [
            ("S11_12F_AOS_E1_E12", aos_rows),
            ("S11_12F_E12_Ablation", e12_ab_aos + e12_ab_ir),
            ("S11_12F_IR_val600", ir_rows),
            ("S11_12F_IR_Vis_Size_Frag", ir_vis_rows),
            ("S11_12F_POP_dev200", pop_zs_rows + pop_rc_rows),
            ("S11_12F_AOS_Nested_Scene", nested_cal_rows + aos_scene_rows),
            ("S11_12F_Align_And_Empty", align_rows + emp_consistency),
            ("S11_12F_Bootstrap_Holm", all_stats),
            ("S11_12F_Compute_Pareto", pareto_rows),
        ]
        wb_out = art_root / cfg["workbook_out_rel"]
        n_sheets, wb_sha = _build_cumulative_workbook(art_root / cfg["workbook_in_rel"], wb_out, sheets)

        # [9/9] W&B Logging + Summary JSON
        print("[9/9] Logging aggregate metrics, tables & native charts to live online W&B...", flush=True)
        wb_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_id is not None:
            agg = {
                "aos/E1_R25_micro": ev_E1["LOSO_R25_micro"], "aos/E1_AP50": ev_E1["AP50"],
                "aos/E2_R25_micro": ev_E2["LOSO_R25_micro"], "aos/E2_AP50": ev_E2["AP50"],
                "aos/E12a_nested_R25_micro": aos_ev_map["E12a_postmv_nested"]["LOSO_R25_micro"],
                "aos/E12a_nested_AP50": aos_ev_map["E12a_postmv_nested"]["AP50"],
                "aos/E12a_nested_R50": aos_ev_map["E12a_postmv_nested"]["LOSO_R50"],
                "aos/E12a_nested_FP25": aos_ev_map["E12a_postmv_nested"]["LOSO_FP25"],
                "aos/E12b_nested_R25_micro": aos_ev_map["E12b_perview_nested"]["LOSO_R25_micro"],
                "aos/E12b_nested_AP50": aos_ev_map["E12b_perview_nested"]["AP50"],
                "aos/E9c_nested_R25_micro": aos_ev_map["E9c_pv_prob_nested"]["LOSO_R25_micro"],
                "aos/E9c_nested_AP50": aos_ev_map["E9c_pv_prob_nested"]["AP50"],
                "ir/E1_R50": ir_ev_map["E1_orig_vits"]["R50"], "ir/E2_R50": ir_ev_map["E2_sat_dist_arm3"]["R50"],
                "ir/E12_R50": ir_ev_map["E12_recall_pres_locref"]["R50"], "ir/E12_AP75": ir_ev_map["E12_recall_pres_locref"]["AP75"],
                "compute/single_orig_ms": compute_info["single_orig_ms"],
                "compute/shared_dual_ms": compute_info["shared_backbone_dual_decoder_ms"],
                "compute/indep_2m_ms": compute_info["independent_two_model_ms"],
                "compute/shared_overhead_pct": compute_info["shared_overhead_pct"],
                "meta/rss_mib": _rss_mib(), "meta/workbook_sheets": n_sheets,
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            for tname, trows in (
                ("stage11_12f_aos_e1_to_e12", aos_rows),
                ("stage11_12f_ir_val600", ir_rows),
                ("stage11_12f_e12_ablation", e12_ab_aos + e12_ab_ir),
                ("stage11_12f_bootstrap_holm", all_stats),
            ):
                cols_t = list(trows[0].keys())
                tracker.log_table(tname, columns=cols_t, rows=[[None if r.get(k, "") == "" else r.get(k) for k in cols_t] for r in trows])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    t_ao = tracker._wandb.Table(
                        columns=["Experiment", "R25_micro", "AP50"],
                        data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"]] for r in aos_rows],
                    )
                    t_ir = tracker._wandb.Table(
                        columns=["Experiment", "R50", "AP75"],
                        data=[[r["short_label"], r["R50"], r["AP75"]] for r in ir_rows],
                    )
                    tracker._run.log({
                        "stage11_12f/bar_AOS_AP50": tracker._wandb.plot.bar(t_ao, "Experiment", "AP50", title="Stage 11.12F: AOS 40-vp Strict AP50 (E1-E12)"),
                        "stage11_12f/bar_IR_AP75": tracker._wandb.plot.bar(t_ir, "Experiment", "AP75", title="Stage 11.12F: IR val600 AP75 (E1-E12)"),
                    })
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)
        wb_info = {"run_id": wb_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"], "status": "online_ok" if args.wandb_mode == "online" else args.wandb_mode}

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12F",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "elapsed_seconds": elapsed,
            "retraining_executed": False,
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "oof_assignment_verified": True,
            "oof_assignment": oof_assign,
            "checkpoints_sha256": {"vits16_orig_16c7": orig_sha, "arm3_oof": arm3_shas},
            "empty_scene_6fold_check": emp_consistency,
            "compute_overhead": compute_info,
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
        (doc_dir / "stage_11_12f_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12F complete in {elapsed}s | wb={wb_out.name} ({n_sheets} sheets, sha={wb_sha}) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
