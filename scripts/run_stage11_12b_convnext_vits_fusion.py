#!/usr/bin/env python3
"""Stage 11.12B: ConvNeXt-Tiny + ViT-S Complementary Thermal Detection Fusion.

Controlled zero-retraining fusion study across:
  - ForestPersonsIR val600 (cal100-only tuning; test1376 locked)
  - Real AOS Zenodo 4024677 (40 non-TEST vps, 6-fold LOSO, Order 1 & Order 2; TEST locked)
  - Authorized POP dev200 (zero-shot a64 + cal200 F13/F14 -> dev200 F15/F16; protected_test900 locked)

All 10 controlled experiments (1-10) preserve unmatched ViT-S detections in
primary candidates; strict agreement (Exp 10) is strictly a diagnostic control.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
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
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr28_multiview_multimodal_fusion import run_canonical_mr25_exact
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.stage11_12a_dinovtree_fusion import (
    POS_SCENES,
    compute_stage11_12a_holm_contrasts,
    evaluate_40vp_dual_loso,
)
from forestpersons.stage11_12b_convnext_vits_fusion import (
    assert_stage11_12b_split_allowed,
    blend_prob_maps_fp32,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_thermal_pair_frame,
    select_atomic_threshold_at_iou,
    sha256_file,
    verify_prob_map_spatial_alignment,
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
            "ckpt_sha256": str(z["checkpoint_sha256"]),
        }


def _load_aos_npz_full(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": [str(k) for k in z["keys"].tolist()],
            "ms_per_image": float(z["ms_per_image"]),
            "ckpt_sha256": str(z["checkpoint_sha256"]),
        }


def _infer_pop_probs_cached(
    model_key: str,
    model_builder: Any,
    imgs_np: np.ndarray,
    keys: Sequence[str],
    sizes: Sequence[tuple[int, int]],
    device: torch.device,
    cache_path: Path,
    batch_size: int = 8,
) -> tuple[np.ndarray, float]:
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            saved_keys = [str(k) for k in z["keys"].tolist()]
            if saved_keys == [str(k) for k in keys]:
                return z["probs"].astype(np.float32), float(z["ms_per_image"])

    model = model_builder()
    model.to(device).eval()
    probs_out = np.empty((len(imgs_np), 256, 320), dtype=np.float32)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            out = model(xb)
            logits = out["logits"] if isinstance(out, dict) else out
            probs_out[i0 : i0 + len(xb)] = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(imgs_np), 1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        probs=probs_out,
        keys=np.array([str(k) for k in keys]),
        source_widths=np.array([s[0] for s in sizes], dtype=np.int32),
        source_heights=np.array([s[1] for s in sizes], dtype=np.int32),
        ms_per_image=np.float32(ms),
    )
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"  [POP] {model_key}: {len(imgs_np)} imgs cached in {ms:.2f} ms/img -> {cache_path.name}", flush=True)
    return probs_out, float(ms)


def _load_pop_split(
    art_root: Path,
    cfg_ds: Mapping[str, Any],
    split_name: str,
) -> dict[str, Any]:
    assert_stage11_12b_split_allowed(split_name)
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
        rec = im_by_id[iid]
        fn = str(rec["file_name"])
        fl = fn.split("_")[0]
        assert_stage11_12b_split_allowed(split_name, fl)
        with Image.open(pop_val / "JPEGImages" / fn) as im:
            sw, sh = im.size
            g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        imgs[i] = np.stack([g, g, g], axis=0)
        keys.append(sk)
        sizes.append((int(sw), int(sh)))
        fnames.append(fn)
        flight_by_id[sk] = fl
        gts: list[EvaluationGroundTruth] = []
        for a in anns_by_img.get(iid, []):
            x, y, w, h = map(float, a["bbox"])
            if w > 0 and h > 0:
                gts.append(EvaluationGroundTruth(sk, int(a["id"]), [x, y, x + w, y + h]))
        gt_by_id[sk] = gts
    return {"imgs": imgs, "keys": keys, "sizes": sizes, "file_names": fnames, "gt_by_id": gt_by_id, "flight_by_id": flight_by_id}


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


def _tune_single_frame_fusion(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_vits_dets: Mapping[str, Sequence[Mapping[str, Any]]],
    cal_cnx_dets: Mapping[str, Sequence[Mapping[str, Any]]],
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
                    cal_vits_dets.get(iid, []),
                    cal_cnx_dets.get(iid, []),
                    method=method,
                    w_vits=float(prm.get("w_vits", 0.60)),
                    iou_match=iou_match,
                    center_tol_px=None,
                    rescue_floor=float(prm.get("rescue_floor", 0.99)),
                    protect_thr=float(prm.get("protect_thr", 0.992)),
                    loc_w_vits=float(prm.get("loc_w_vits", 0.55)),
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
    cal_pv: Mapping[str, np.ndarray],
    cal_pc: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    *,
    mode: str,
    weights: Sequence[float],
    fp_budget: float = 0.425,
    iou_thr: float = 0.50,
) -> tuple[float, float]:
    best_key = None
    best_w = float(weights[0])
    best_t = 0.99
    for idx, w in enumerate(weights):
        blended = {k: blend_prob_maps_fp32(cal_pv[k], cal_pc[k], mode=mode, w_vits=w) for k in cal_ids}
        dets = extract_dets_from_prob_dict(blended, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        preds_ev = {k: _dicts_to_preds(k, dets[k]) for k in cal_ids}
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=iou_thr)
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
    cal_pv: Mapping[str, np.ndarray],
    cal_pc: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    eval_pv: Mapping[str, np.ndarray],
    eval_pc: Mapping[str, np.ndarray],
    eval_sizes: Mapping[str, tuple[int, int]],
    eval_groups: Mapping[str, str],
    cfg: Mapping[str, Any],
    use_fixed_a64_thr: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute Exp 1-7 + 10 (CTRL) on IR val600 or POP dev200."""

    fg = cfg["fusion_grids"]
    fp_b = float(fg["fp_budget"])
    cal_dv = extract_dets_from_prob_dict(cal_pv, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_dc = extract_dets_from_prob_dict(cal_pc, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dv = extract_dets_from_prob_dict(eval_pv, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dc = extract_dets_from_prob_dict(eval_pc, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")

    rows: list[dict[str, Any]] = []
    ev_map: dict[str, dict[str, Any]] = {}
    decomp_rows: list[dict[str, Any]] = []
    prm_rows: list[dict[str, Any]] = []

    def _sel_thr(c_preds: Mapping[str, Sequence[EvaluationPrediction]]) -> float:
        if use_fixed_a64_thr:
            return 0.99
        return float(select_atomic_threshold_at_iou(cal_ids, cal_gt, c_preds, fp_budget=fp_budget_eff, iou_thr=0.50)["threshold"])

    fp_budget_eff = fp_b

    # Exp 1: Single-model baselines
    v_ev_p = {k: _dicts_to_preds(k, ev_dv[k]) for k in eval_ids}
    c_ev_p = {k: _dicts_to_preds(k, ev_dc[k]) for k in eval_ids}
    v_thr = 0.99 if use_fixed_a64_thr else _sel_thr({k: _dicts_to_preds(k, cal_dv[k]) for k in cal_ids})
    c_thr = 0.99 if use_fixed_a64_thr else _sel_thr({k: _dicts_to_preds(k, cal_dc[k]) for k in cal_ids})

    e1_v = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, group_by_id=eval_groups)
    base_op = e1_v["op_preds"]
    e1_v = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)
    e1_c = evaluate_single_frame_suite(eval_ids, eval_gt, c_ev_p, conf_threshold=c_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)

    def _rec(eid: str, lbl: str, exp_grp: str, ev: dict[str, Any], cfg_note: str) -> None:
        ev_map[eid] = ev
        rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl, "exp_group": exp_grp,
            "conf_thr": ev["conf_threshold"], "R25": ev["R25"], "R50": ev["R50"], "R75": ev["R75"],
            "P50": ev["P50"], "F1_50": ev["F1_50"], "FP50_img": ev["FP50_img"], "FP25_img": ev["FP25_img"],
            "fp_budget_ok": ev["fp_budget_ok"], "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
            "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
            "ctr_err_px": ev["ctr_err_px"], "mean_matched_iou": ev["mean_matched_iou"], "params": cfg_note,
        })
        decomp_rows.append({"dataset": dataset_label, "exp_id": eid, "short_label": lbl, **ev["decomp"]})

    _rec("E1_vits_only", "E1: ViT-S 16C.7 (Frozen)", "E1_baseline", e1_v, "single")
    _rec("E1_convnext_only", "E1: ConvNeXt-Tiny (11.5)", "E1_baseline", e1_c, "single")

    # Exp 2: Detection-level NMS union
    c_nms = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_dv[k], cal_dc[k], method="nms_union", nms_iou=0.50)) for k in cal_ids}
    e_nms = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="nms_union", nms_iou=0.50)) for k in eval_ids}
    _rec("E2_det_nms_union", "E2: Det NMS Union (IoU=0.50)", "E2_nms",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_nms, conf_threshold=_sel_thr(c_nms), baseline_op_preds=base_op, group_by_id=eval_groups), "nms=0.50")

    # Exp 3: Weighted Box Fusion
    w_grid = [{"w_vits": w} for w in fg["prob_weights_vits"]]
    bp_w, bt_w = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dv, cal_dc, method="wbf", grid=w_grid, fp_budget=fp_b, iou_thr=0.50, iou_match=0.30)
    prm_rows.append({"dataset": dataset_label, "exp_id": "E3_wbf", "thr": bt_w, **bp_w})
    e_wbf = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="wbf", w_vits=bp_w["w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E3_wbf", f"E3: WBF (w={bp_w['w_vits']:.2f})", "E3_wbf",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_wbf, conf_threshold=(0.99 if use_fixed_a64_thr else bt_w), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_w))

    # Exp 4: ViT-S-primary ConvNeXt rescue
    r_grid = [{"rescue_floor": rf, "loc_w_vits": 0.55} for rf in fg["rescue_floors"]]
    bp_r, bt_r = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dv, cal_dc, method="vits_primary_rescue", grid=r_grid, fp_budget=fp_b, iou_thr=0.50, iou_match=0.30)
    prm_rows.append({"dataset": dataset_label, "exp_id": "E4_vits_primary_cnx_rescue", "thr": bt_r, **bp_r})
    e_res = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="vits_primary_rescue", rescue_floor=bp_r["rescue_floor"], loc_w_vits=0.55, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E4_vits_primary_cnx_rescue", f"E4: ViT-S Primary + CNX Rescue", "E4_rescue",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_res, conf_threshold=(0.99 if use_fixed_a64_thr else bt_r), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_r))

    # Exp 5: ConvNeXt-assisted localization refinement (ViT-S conf unchanged!)
    l_grid = [{"loc_w_vits": lw} for lw in fg["loc_weights_vits"]]
    bp_l, _ = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dv, cal_dc, method="loc_refine", grid=l_grid, fp_budget=fp_b, iou_thr=0.50, iou_match=0.30)
    prm_rows.append({"dataset": dataset_label, "exp_id": "E5_cnx_loc_refine", "thr": v_thr, **bp_l})
    e_loc = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="loc_refine", loc_w_vits=bp_l["loc_w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E5_cnx_loc_refine", f"E5: CNX Loc-Refine (w={bp_l['loc_w_vits']:.2f})", "E5_loc_refine",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_loc, conf_threshold=v_thr, baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_l))

    # Exp 6: Exact FP32 probability-map fusion (weighted cal-tuned, 50/50, geom_mean, max)
    bw, bt_pb = _tune_single_frame_prob_blend(cal_ids, cal_gt, cal_pv, cal_pc, cal_sizes, mode="weighted", weights=fg["prob_weights_vits"], fp_budget=fp_b)
    prm_rows.append({"dataset": dataset_label, "exp_id": "E6a_prob_weighted", "thr": bt_pb, "w_vits": bw})
    for pid, plbl, pmode, pw in [
        ("E6a_prob_weighted", f"E6a: FP32 Prob Blend (w={bw:.2f})", "weighted", bw),
        ("E6b_prob_equal50", "E6b: FP32 Prob Equal (50/50)", "weighted", 0.50),
        ("E6c_prob_geom_mean", "E6c: FP32 Prob Geom-Mean", "geom_mean", 0.50),
        ("E6d_prob_max", "E6d: FP32 Prob Max", "max", 0.50),
    ]:
        cb = {k: blend_prob_maps_fp32(cal_pv[k], cal_pc[k], mode=pmode, w_vits=pw) for k in cal_ids}
        eb = {k: blend_prob_maps_fp32(eval_pv[k], eval_pc[k], mode=pmode, w_vits=pw) for k in eval_ids}
        cd = extract_dets_from_prob_dict(cb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        ed = extract_dets_from_prob_dict(eb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        cp = {k: _dicts_to_preds(k, cd[k]) for k in cal_ids}
        ep = {k: _dicts_to_preds(k, ed[k]) for k in eval_ids}
        _rec(pid, plbl, "E6_prob_map",
             evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=_sel_thr(cp), baseline_op_preds=base_op, group_by_id=eval_groups), f"mode={pmode},w={pw:.2f}")

    # Exp 7: Selective fusion for low-confidence ViT-S candidates only
    s_grid = [{"protect_thr": pt, "rescue_floor": 0.99, "loc_w_vits": 0.55} for pt in fg["protect_thrs"]]
    bp_s, bt_s = _tune_single_frame_fusion(cal_ids, cal_gt, cal_dv, cal_dc, method="selective_low_conf", grid=s_grid, fp_budget=fp_b, iou_thr=0.50, iou_match=0.30)
    prm_rows.append({"dataset": dataset_label, "exp_id": "E7_selective_low_conf", "thr": bt_s, **bp_s})
    e_sel = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="selective_low_conf", protect_thr=bp_s["protect_thr"], rescue_floor=0.99, loc_w_vits=0.55, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E7_selective_low_conf", f"E7: Selective Low-Conf (<{bp_s['protect_thr']:.3f})", "E7_selective",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_sel, conf_threshold=(0.99 if use_fixed_a64_thr else bt_s), baseline_op_preds=base_op, group_by_id=eval_groups), str(bp_s))

    # Exp 7b: Selective uncertain-pixel FP32 prob-map fusion
    csb = {k: blend_prob_maps_fp32(cal_pv[k], cal_pc[k], mode="selective_low_conf", w_vits=0.60) for k in cal_ids}
    esb = {k: blend_prob_maps_fp32(eval_pv[k], eval_pc[k], mode="selective_low_conf", w_vits=0.60) for k in eval_ids}
    c_sd = extract_dets_from_prob_dict(csb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    e_sd = extract_dets_from_prob_dict(esb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    _rec("E7b_selective_probmap", "E7b: Selective ProbMap (0.05..0.70)", "E7_selective",
         evaluate_single_frame_suite(eval_ids, eval_gt, {k: _dicts_to_preds(k, e_sd[k]) for k in eval_ids},
                                     conf_threshold=_sel_thr({k: _dicts_to_preds(k, c_sd[k]) for k in cal_ids}),
                                     baseline_op_preds=base_op, group_by_id=eval_groups), "unc=(0.05,0.70),w=0.60")

    # Exp 10: Agreement-based FP suppression (Diagnostic Control ONLY)
    c_ag = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_dv[k], cal_dc[k], method="agree_only_ctrl", w_vits=0.60, iou_match=0.30, center_tol_px=None)) for k in cal_ids}
    e_ag = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_dc[k], method="agree_only_ctrl", w_vits=0.60, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
    _rec("E10_CTRL_agree_only", "E10 CTRL: Agree Only (IoU≥0.30)", "E10_CTRL",
         evaluate_single_frame_suite(eval_ids, eval_gt, e_ag, conf_threshold=_sel_thr(c_ag), baseline_op_preds=base_op, group_by_id=eval_groups), "diagnostic_control_only")

    return rows, ev_map, decomp_rows, prm_rows


def _generate_8_figures(
    fig_dir: Path,
    *,
    ir_rows: Sequence[Mapping[str, Any]],
    aos_rows: Sequence[Mapping[str, Any]],
    pop_zs_rows: Sequence[Mapping[str, Any]],
    pop_rc_rows: Sequence[Mapping[str, Any]],
    align_rows: Sequence[Mapping[str, Any]],
    ir_vis_rows: Sequence[Mapping[str, Any]],
    aos_scene_rows: Sequence[Mapping[str, Any]],
    aos_decomp_rows: Sequence[Mapping[str, Any]],
    ir_gal: Sequence[dict[str, Any]],
    aos_gal: Sequence[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    def _dbox(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.6) -> None:
        for b in boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw))

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: Architecture Diagram
    fig, ax = plt.subplots(figsize=(13.6, 5.4), dpi=160)
    ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis("off")
    def _bx(x: float, y: float, w: float, h: float, t: str, s: str, fc: str, ec: str) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h * 0.65, t, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, s, ha="center", va="center", fontsize=6.7, color="#334155")
    def _ar(x1: float, y1: float, x2: float, y2: float, c: str = "#475569") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color=c))
    ax.text(7.0, 5.60, "Stage 11.12B — ConvNeXt-Tiny + ViT-S Complementary Thermal Detection Fusion", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")
    ax.text(7.0, 5.25, "Exact FP32 Aligned Probability Maps (256×320, 0.00 px Offset) · Unmatched ViT-S Detections Always Preserved", ha="center", va="center", fontsize=8.2, color="#475569")
    _bx(0.3, 2.7, 2.1, 1.35, "Thermal Input", "256×320 LWIR\nIR / AOS / POP\n(TEST Locked)", "#FEF3C7", "#D97706")
    _bx(2.9, 3.55, 2.75, 1.05, "ViT-S/16 Web + Dino U-Net", "FROZEN Winner (16C.7, a64)\n2fede9b9... · 33.6 ms/img", "#FEE2E2", "#DC2626")
    _bx(2.9, 2.05, 2.75, 1.05, "ConvNeXt-Tiny + Dino U-Net", "Stage 11.5 (CKA 0.19–0.38)\n8e5d72e2... · 19.8 ms/img", "#DBEAFE", "#2563EB")
    _bx(6.2, 3.55, 2.55, 1.05, "Order 2: MV → Fuse (E8)", "Independent MR-25 Consensus\n→ NMS / WBF / Rescue / Loc / Sel", "#DCFCE7", "#16A34A")
    _bx(6.2, 2.05, 2.55, 1.05, "Order 1: Fuse → MV (E9)", "Per-View FP32 Prob / Box Fusion\n→ Canonical MR-25 Consensus", "#E0E7FF", "#4F46E5")
    _bx(9.35, 2.5, 2.25, 1.75, "FP32 Fusion Suite\n(Exp 2–7)", "E2 NMS · E3 WBF\nE4 Rescue · E5 Loc-Ref\nE6 ProbMap · E7 Sel", "#F0FDF4", "#15803D")
    _bx(12.05, 2.7, 1.7, 1.35, "Evaluation &\nHolm Tests", "0.425 FP Budget\nB=5,000 Bootstrap\nIR / AOS / POP", "#F1F5F9", "#334155")
    _ar(2.48, 3.6, 2.82, 4.05, "#DC2626"); _ar(2.48, 3.1, 2.82, 2.55, "#2563EB")
    _ar(5.73, 4.07, 6.12, 4.07, "#16A34A"); _ar(5.73, 2.58, 6.12, 2.58, "#4F46E5")
    _ar(8.83, 4.0, 9.27, 3.6, "#16A34A"); _ar(8.83, 2.6, 9.27, 3.05, "#4F46E5")
    _ar(11.68, 3.38, 11.97, 3.38, "#334155")
    _bx(0.3, 0.45, 8.45, 0.95, "Spatial Alignment & Complementarity Gate (All 3 Datasets)", "Verified dtype=float32 · exact 256×320 · identical image IDs · 0.00 px warp offset · Pearson r & FG Dice logged before blending", "#F8FAFC", "#64748B")
    _bx(9.35, 0.45, 4.4, 0.95, "Exp 10 Diagnostic Control ONLY", "Strict ViT-S ∧ ConvNeXt Agreement\nSeparated from Primary Candidates", "#FEF2F2", "#EF4444")
    fig.tight_layout()
    fn = "01_architecture_diagram_stage11_12b.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight"); plt.close(fig); saved.append(fn)

    # Fig 02: IR val600 (R50, AP75, FP50)
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2), dpi=150, sharey=True)
    y = np.arange(len(ir_rows))
    axes[0].barh(y - 0.25, [r["R50"] for r in ir_rows], height=0.24, color="#1D4ED8", label="Recall50")
    axes[0].barh(y, [r["AP75"] for r in ir_rows], height=0.24, color="#16A34A", label="AP75 (Strict Loc)")
    axes[0].barh(y + 0.25, [r["F1_50"] for r in ir_rows], height=0.24, color="#7C3AED", label="F1@50")
    axes[0].set_yticks(y); axes[0].set_yticklabels([r["short_label"] for r in ir_rows], fontsize=8.0)
    axes[0].invert_yaxis(); axes[0].set_xlim(0, 1.07); axes[0].set_title("IR val600: Recall50, AP75 & F1@50", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3); axes[0].legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    axes[1].barh(y, [r["FP50_img"] for r in ir_rows], height=0.52, color="#EA580C", label="Actual FP50/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP budget")
    axes[1].set_title("IR val600: Operating-Point FP50/image", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.suptitle("Stage 11.12B — ForestPersonsIR val600 (cal100-Selected, Experiments 1–7 & 10)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "02_ir_val600_experiments_recall_ap75_fp.png"
    fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 03: AOS 40-vp (R25 micro/macro, AP50, FP25 & empty FP)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=150, sharey=True)
    ya = np.arange(len(aos_rows))
    axes[0].barh(ya - 0.25, [r["LOSO_R25_micro"] for r in aos_rows], height=0.24, color="#1D4ED8", label="LOSO R25 micro (a64)")
    axes[0].barh(ya, [r["LOSO_R25_macro"] for r in aos_rows], height=0.24, color="#60A5FA", label="LOSO R25 macro (ref)")
    axes[0].barh(ya + 0.25, [r["AP50"] for r in aos_rows], height=0.24, color="#16A34A", label="Strict AP50")
    axes[0].axvline(0.9844, color="#1E3A8A", ls="--", lw=1.0, alpha=0.6)
    axes[0].set_yticks(ya); axes[0].set_yticklabels([r["short_label"] for r in aos_rows], fontsize=7.8)
    axes[0].invert_yaxis(); axes[0].set_xlim(0, 1.07); axes[0].set_title("AOS 40-vp: Recall25 & Strict AP50", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3); axes[0].legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    axes[1].barh(ya - 0.17, [r["LOSO_FP25"] for r in aos_rows], height=0.32, color="#EA580C", label="LOSO FP25/img")
    axes[1].barh(ya + 0.17, [r["empty_FP"] for r in aos_rows], height=0.32, color="#DC2626", label="Empty-Forest FP/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP budget")
    axes[1].set_title("AOS 40-vp: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle("Stage 11.12B — Real AOS Zenodo 4024677 (Order 2 E8 vs Order 1 E9 vs Exp 10 CTRL)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "03_aos_40vp_experiments_orders_and_fp.png"
    fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 04: POP dev200 (Zero-Shot a64 vs cal200 Recalibrated)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=150, sharey=True)
    yp = np.arange(len(pop_zs_rows))
    axes[0].barh(yp - 0.18, [r["R50"] for r in pop_zs_rows], height=0.34, color="#0EA5E9", label="ZS a64 R50")
    axes[0].barh(yp + 0.18, [r["R50"] for r in pop_rc_rows], height=0.34, color="#1D4ED8", label="Recal F13/14 R50")
    axes[0].set_yticks(yp); axes[0].set_yticklabels([r["short_label"] for r in pop_zs_rows], fontsize=7.8)
    axes[0].invert_yaxis(); axes[0].set_xlim(0, 0.65); axes[0].set_title("POP dev200 (F15/F16): Recall50", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3); axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    axes[1].barh(yp - 0.18, [r["FP50_img"] for r in pop_zs_rows], height=0.34, color="#F59E0B", label="ZS a64 FP50/img")
    axes[1].barh(yp + 0.18, [r["FP50_img"] for r in pop_rc_rows], height=0.34, color="#DC2626", label="Recal F13/14 FP50/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.2, label="0.425 FP budget")
    axes[1].set_title("POP dev200: Actual FP50/image", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.suptitle("Stage 11.12B — Authorized POP dev200 Transfer (Zero-Shot a64 vs cal200 Recal)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "04_pop_dev200_zeroshot_and_recal.png"
    fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 05: IR Visibility Heatmap & AOS Per-Scene R25 Heatmap
    ir_exps = [r["exp_id"] for r in ir_rows[:12]]
    vis_cols = ["R20", "R40", "R70", "R100"]
    m_ir = np.zeros((len(ir_exps), 4))
    for ri, eid in enumerate(ir_exps):
        vr = next((x for x in ir_vis_rows if x["exp_id"] == eid and x["breakdown_type"] == "visibility"), None)
        for ci, vc in enumerate(vis_cols):
            m_ir[ri, ci] = float(vr[vc]) if vr and vr.get(vc) != "" else 0.0
    aos_hm_ids = ["E1_vits_only", "E1_convnext_only", "E8b_mv_then_wbf", "E8c_mv_then_rescue", "E8d_mv_then_loc_refine",
                  "E9a_perview_prob_w_then_mv", "E9b_perview_prob50_then_mv", "E9c_perview_wbf_then_mv", "E9f_perview_selective_then_mv", "E10_CTRL_agree_only"]
    aos_lbl = {r["exp_id"]: r["short_label"] for r in aos_rows}
    m_ao = np.zeros((len(aos_hm_ids), len(POS_SCENES)))
    for ri, eid in enumerate(aos_hm_ids):
        for ci, sc in enumerate(POS_SCENES):
            sr = next((x for x in aos_scene_rows if x["exp_id"] == eid and x["scene"] == sc), None)
            m_ao[ri, ci] = float(sr["R25"]) if sr else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150)
    im1 = axes[0].imshow(m_ir, cmap="YlGnBu", vmin=0.70, vmax=1.0, aspect="auto")
    axes[0].set_xticks(np.arange(4)); axes[0].set_xticklabels(vis_cols)
    axes[0].set_yticks(np.arange(len(ir_exps))); axes[0].set_yticklabels([next(r["short_label"] for r in ir_rows if r["exp_id"] == e) for e in ir_exps], fontsize=7.4)
    for ri in range(m_ir.shape[0]):
        for ci in range(4):
            v = m_ir[ri, ci]; axes[0].text(ci, ri, f"{v:.3f}", ha="center", va="center", fontsize=6.7, color="white" if v > 0.87 else "#0F172A")
    axes[0].set_title("IR val600 R50 by Visibility Stratum", fontweight="bold"); fig.colorbar(im1, ax=axes[0], fraction=0.035, pad=0.02)
    im2 = axes[1].imshow(m_ao, cmap="YlGnBu", vmin=0.50, vmax=1.0, aspect="auto")
    axes[1].set_xticks(np.arange(6)); axes[1].set_xticklabels(POS_SCENES)
    axes[1].set_yticks(np.arange(len(aos_hm_ids))); axes[1].set_yticklabels([aos_lbl[e] for e in aos_hm_ids], fontsize=7.4)
    for ri in range(m_ao.shape[0]):
        for ci in range(6):
            v = m_ao[ri, ci]; axes[1].text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=7.0, color="white" if v > 0.78 else "#0F172A")
    axes[1].set_title("AOS 40-vp LOSO R25 by Scene (O1–O6)", fontweight="bold"); fig.colorbar(im2, ax=axes[1], fraction=0.035, pad=0.02)
    fig.suptitle("Stage 11.12B — IR Visibility Breakdown & AOS Per-Scene LOSO R25", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn = "05_ir_visibility_and_aos_scene_heatmaps.png"
    fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 06: Spatial Alignment / Complementarity & AOS FP/TP Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=150)
    ds_names = [r["split"] for r in align_rows]
    xd = np.arange(len(ds_names))
    axes[0].bar(xd - 0.18, [r["pixel_pearson_r"] for r in align_rows], width=0.34, color="#2563EB", label="Pixel Pearson r")
    axes[0].bar(xd + 0.18, [r["fg_dice"] for r in align_rows], width=0.34, color="#16A34A", label="FG (P≥0.30) Dice")
    axes[0].set_xticks(xd); axes[0].set_xticklabels(ds_names, fontsize=8.0, rotation=15)
    axes[0].set_ylim(0, 1.05); axes[0].set_title("FP32 Prob-Map Alignment & Complementarity", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=7.6)
    sub_d = [r for r in aos_decomp_rows if r["system_id"] != "E1_vits_only"]
    yd = np.arange(len(sub_d))
    axes[1].barh(yd - 0.2, [r["fp_net_delta"] for r in sub_d], height=0.36, color="#DC2626", alpha=0.85, label="Net FP Δ vs ViT-S")
    axes[1].barh(yd + 0.2, [r["tp_rescued_vs_A"] - r["th_lost_vs_A"] for r in sub_d], height=0.36, color="#16A34A", alpha=0.85, label="Net TP Δ vs ViT-S")
    axes[1].axvline(0, color="#0F172A", lw=1.0)
    axes[1].set_yticks(yd); axes[1].set_yticklabels([r["short_label"] for r in sub_d], fontsize=7.2)
    axes[1].invert_yaxis(); axes[1].set_title("AOS Net FP & TP Delta vs Frozen ViT-S (A)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.suptitle("Stage 11.12B — Probability-Map Complementarity & AOS FP/TP Trade-Offs", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fn = "06_probmap_alignment_and_loc_fp_decomposition.png"
    fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 07: IR val600 Prob-Map & Box Gallery (3 representative images)
    fig, axes = plt.subplots(len(ir_gal), 4, figsize=(15.0, 3.6 * len(ir_gal)), dpi=130)
    for ri, item in enumerate(ir_gal):
        axes[ri, 0].imshow(item["pv"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 0], item["gt"], "#22C55E", 1.3)
        axes[ri, 0].set_title(f"IR #{item['id']}: ViT-S ProbMap", fontsize=8.4, fontweight="bold")
        axes[ri, 1].imshow(item["pc"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 1], item["gt"], "#22C55E", 1.3)
        axes[ri, 1].set_title("ConvNeXt-Tiny ProbMap", fontsize=8.4, fontweight="bold")
        axes[ri, 2].imshow(item["pb"], cmap="magma", vmin=0, vmax=1); _dbox(axes[ri, 2], item["gt"], "#22C55E", 1.3)
        axes[ri, 2].set_title("FP32 Blend ProbMap (E6a)", fontsize=8.4, fontweight="bold")
        axes[ri, 3].imshow(item["img"], cmap="gray")
        _dbox(axes[ri, 3], item["gt"], "#22C55E", 1.6); _dbox(axes[ri, 3], item["pv_b"], "#EF4444", 1.3); _dbox(axes[ri, 3], item["pb_b"], "#FACC15", 1.4)
        axes[ri, 3].set_title(f"Boxes: G=GT R=ViT-S Y=E6a ({len(item['pb_b'])})", fontsize=8.4, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12B — ForestPersonsIR val600 Complementary FP32 ProbMaps & Detections", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fn = "07_ir_val600_probmap_and_box_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130); plt.close(fig); saved.append(fn)

    # Fig 08: AOS Prob-Map & Fusion Overlay Gallery (O1, O5, O6, F8)
    fig, axes = plt.subplots(len(aos_gal), 4, figsize=(15.0, 3.6 * len(aos_gal)), dpi=130)
    for ri, item in enumerate(aos_gal):
        axes[ri, 0].imshow(item["pv"], cmap="magma", vmin=0, vmax=1); axes[ri, 0].set_title(f"{item['scene']}: ViT-S ProbMap", fontsize=8.4, fontweight="bold")
        axes[ri, 1].imshow(item["pc"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("ConvNeXt-Tiny ProbMap", fontsize=8.4, fontweight="bold")
        axes[ri, 2].imshow(item["pb"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("FP32 Blend ProbMap (50/50)", fontsize=8.4, fontweight="bold")
        axes[ri, 3].imshow(item["img"], cmap="gray")
        _dbox(axes[ri, 3], item["gt"], "#22C55E", 1.5); _dbox(axes[ri, 3], item["v_b"], "#EF4444", 1.3); _dbox(axes[ri, 3], item["f_b"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT R=ViT-S({len(item['v_b'])}) Y=E9b({len(item['f_b'])})", fontsize=8.4, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12B — AOS Zenodo 4024677 Complementary ProbMaps & Order-1 Fusion Overlays", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_aos_probmap_and_fusion_overlay_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130); plt.close(fig); saved.append(fn)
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
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12b_convnext_vits_fusion.json")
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

    out_dir = art_root / "outputs/stage11_12b_convnext_vits_fusion"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12b"
    for d in (out_dir, cache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/9] Verifying 11 preserved workbooks, bibs (225/237), and fixed checkpoints...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    vits_sha = sha256_file(art_root / ck["vits16_ckpt_rel"])
    cnx_sha = sha256_file(art_root / ck["convnext_ckpt_rel"])
    assert vits_sha == ck["vits16_ckpt_sha256"], vits_sha
    assert cnx_sha == ck["convnext_ckpt_sha256"], cnx_sha

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12b_convnext_vits_fusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12b",
            tags=("publication", "stage-11-12b", "convnext-tiny", "vits16", "thermal", "fusion", "loso"),
        ),
        config={
            "stage": "11.12B",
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
        from scripts.run_phase16c7_dino_unet_calibration import load_eval_gt_with_sequences
        from forestpersons.segmentation import load_dino_unet_inspired
        from forestpersons.segmentation.convnext_dino_unet import load_convnext_dino_unet_checkpoint

        # 1. Load cached IR & AOS FP32 probability maps + infer/cache POP cal200/dev200
        print("[1/9] Loading exact FP32 prob maps for IR & AOS; caching POP cal200/dev200...", flush=True)
        pc = cfg["prob_caches"]
        ir_cal_v = _load_ir_npz(art_root / pc["vits_ir_cal_rel"])
        ir_val_v = _load_ir_npz(art_root / pc["vits_ir_val_rel"])
        ir_cal_c = _load_ir_npz(art_root / pc["cnx_ir_cal_rel"])
        ir_val_c = _load_ir_npz(art_root / pc["cnx_ir_val_rel"])
        aos_v = _load_aos_npz_full(art_root / pc["vits_aos_rel"])
        aos_c = _load_aos_npz_full(art_root / pc["cnx_aos_rel"])

        pop_cal = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_cal_split"])
        pop_dev = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_dev_split"])

        def _build_vits() -> Any:
            m = load_dino_unet_inspired(local_files_only=args.local_files_only)
            pl = torch.load(art_root / ck["vits16_ckpt_rel"], map_location="cpu", weights_only=False)
            m.load_trainable_state_dict(pl["trainable_state"] if isinstance(pl, dict) and "trainable_state" in pl else pl)
            return m

        def _build_cnx() -> Any:
            m, _ = load_convnext_dino_unet_checkpoint(art_root / ck["convnext_ckpt_rel"], device="cpu", local_files_only=args.local_files_only, verify_cache=False)
            return m

        pop_cal_pv, ms_v_pc = _infer_pop_probs_cached("vits16", _build_vits, pop_cal["imgs"], pop_cal["keys"], pop_cal["sizes"], device, cache_dir / "vits_pop_cal200_fp32.npz")
        pop_dev_pv, ms_v_pd = _infer_pop_probs_cached("vits16", _build_vits, pop_dev["imgs"], pop_dev["keys"], pop_dev["sizes"], device, cache_dir / "vits_pop_dev200_fp32.npz")
        pop_cal_pc, ms_c_pc = _infer_pop_probs_cached("convnext_tiny", _build_cnx, pop_cal["imgs"], pop_cal["keys"], pop_cal["sizes"], device, cache_dir / "cnx_pop_cal200_fp32.npz")
        pop_dev_pc, ms_c_pd = _infer_pop_probs_cached("convnext_tiny", _build_cnx, pop_dev["imgs"], pop_dev["keys"], pop_dev["sizes"], device, cache_dir / "cnx_pop_dev200_fp32.npz")

        # 2. Strict spatial alignment & pixelwise complementarity audit
        print("[2/9] Verifying exact FP32 spatial alignment across IR, AOS, and POP...", flush=True)
        align_rows = [
            {"split": "IR_cal100", **verify_prob_map_spatial_alignment(ir_cal_v["probs"], ir_cal_v["keys"], ir_cal_c["probs"], ir_cal_c["keys"], sizes_a=ir_cal_v["sizes"], sizes_b=ir_cal_c["sizes"])},
            {"split": "IR_val600", **verify_prob_map_spatial_alignment(ir_val_v["probs"], ir_val_v["keys"], ir_val_c["probs"], ir_val_c["keys"], sizes_a=ir_val_v["sizes"], sizes_b=ir_val_c["sizes"])},
            {"split": "AOS_1754", **verify_prob_map_spatial_alignment(aos_v["probs"], aos_v["keys"], aos_c["probs"], aos_c["keys"])},
            {"split": "POP_cal200", **verify_prob_map_spatial_alignment(pop_cal_pv, pop_cal["keys"], pop_cal_pc, pop_cal["keys"], sizes_a=pop_cal["sizes"], sizes_b=pop_cal["sizes"])},
            {"split": "POP_dev200", **verify_prob_map_spatial_alignment(pop_dev_pv, pop_dev["keys"], pop_dev_pc, pop_dev["keys"], sizes_a=pop_dev["sizes"], sizes_b=pop_dev["sizes"])},
        ]
        for ar in align_rows:
            print(f"  [ALIGN OK] {ar['split']:10s} | shape={ar['map_shape']} r={ar['pixel_pearson_r']:.4f} fg_dice={ar['fg_dice']:.4f} disagree={ar['fg_disagree_frac']:.5f}", flush=True)

        # 3. ForestPersonsIR val600 (Experiments 1-7 + 10 CTRL)
        print("[3/9] Running Experiments 1-7 & 10 CTRL on ForestPersonsIR val600...", flush=True)
        ir_root = art_root / cfg["datasets"]["ir_dataset_rel"]
        cal_iids, cal_gt_i, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_iids, val_gt_i, _, val_seq_i = load_eval_gt_with_sequences(ir_root, "val")
        ir_cal_ids = [str(x) for x in cal_iids]
        ir_val_ids = [str(x) for x in val_iids]
        ir_cal_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in cal_gt_i.items()}
        ir_val_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in val_gt_i.items()}
        ir_val_seq = {str(k): str(v) for k, v in val_seq_i.items()}

        ir_cal_pv_d = {k: ir_cal_v["probs"][i] for i, k in enumerate(ir_cal_v["keys"])}
        ir_cal_pc_d = {k: ir_cal_c["probs"][i] for i, k in enumerate(ir_cal_c["keys"])}
        ir_val_pv_d = {k: ir_val_v["probs"][i] for i, k in enumerate(ir_val_v["keys"])}
        ir_val_pc_d = {k: ir_val_c["probs"][i] for i, k in enumerate(ir_val_c["keys"])}
        ir_cal_sz = dict(zip(ir_cal_v["keys"], ir_cal_v["sizes"]))
        ir_val_sz = dict(zip(ir_val_v["keys"], ir_val_v["sizes"]))

        ir_rows, ir_ev_map, ir_decomp, ir_prms = _run_ir_or_pop_suite(
            "ForestPersonsIR_val600",
            cal_ids=ir_cal_ids, cal_gt=ir_cal_gt, cal_pv=ir_cal_pv_d, cal_pc=ir_cal_pc_d, cal_sizes=ir_cal_sz,
            eval_ids=ir_val_ids, eval_gt=ir_val_gt, eval_pv=ir_val_pv_d, eval_pc=ir_val_pc_d, eval_sizes=ir_val_sz,
            eval_groups=ir_val_seq, cfg=cfg, use_fixed_a64_thr=True,
        )
        # Verify exact single-model baseline reproduction!
        assert abs(ir_ev_map["E1_vits_only"]["R50"] - 0.9550) < 0.002, ir_ev_map["E1_vits_only"]
        assert abs(ir_ev_map["E1_vits_only"]["AP75"] - 0.7938) < 0.005, ir_ev_map["E1_vits_only"]
        assert abs(ir_ev_map["E1_convnext_only"]["R50"] - 0.9400) < 0.002, ir_ev_map["E1_convnext_only"]
        assert abs(ir_ev_map["E1_convnext_only"]["AP75"] - 0.8265) < 0.005, ir_ev_map["E1_convnext_only"]
        print(f"  [IR VERIFIED] ViT-S R50={ir_ev_map['E1_vits_only']['R50']:.4f}/AP75={ir_ev_map['E1_vits_only']['AP75']:.4f} | CNX R50={ir_ev_map['E1_convnext_only']['R50']:.4f}/AP75={ir_ev_map['E1_convnext_only']['AP75']:.4f}", flush=True)

        ir_vis_rows: list[dict[str, Any]] = []
        for r in ir_rows:
            eid = r["exp_id"]
            ev = ir_ev_map[eid]
            ir_vis_rows.append({"exp_id": eid, "short_label": r["short_label"], "breakdown_type": "visibility", **ev["vis_recalls"]})
            for sk, sv in ev["group_stats"].items():
                ir_vis_rows.append({"exp_id": eid, "short_label": r["short_label"], "breakdown_type": f"seq_{sk}", "R_seq": sv["R"], "FP_img": sv["FP_img"], "n_img": sv["n_img"], "n_gt": sv["n_gt"]})

        # 4. Authorized POP dev200 (zero-shot a64 + cal200 F13/F14 recalibrated)
        print("[4/9] Running Experiments 1-7 & 10 CTRL on POP dev200 (ZS a64 & cal200 recal)...", flush=True)
        pop_cal_pv_d = {k: pop_cal_pv[i] for i, k in enumerate(pop_cal["keys"])}
        pop_cal_pc_d = {k: pop_cal_pc[i] for i, k in enumerate(pop_cal["keys"])}
        pop_dev_pv_d = {k: pop_dev_pv[i] for i, k in enumerate(pop_dev["keys"])}
        pop_dev_pc_d = {k: pop_dev_pc[i] for i, k in enumerate(pop_dev["keys"])}
        pop_cal_sz = dict(zip(pop_cal["keys"], pop_cal["sizes"]))
        pop_dev_sz = dict(zip(pop_dev["keys"], pop_dev["sizes"]))

        pop_zs_rows, pop_zs_map, pop_zs_decomp, _ = _run_ir_or_pop_suite(
            "POP_dev200_ZS_a64",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_pv=pop_cal_pv_d, cal_pc=pop_cal_pc_d, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_pv=pop_dev_pv_d, eval_pc=pop_dev_pc_d, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=True,
        )
        pop_rc_rows, pop_rc_map, pop_rc_decomp, pop_prms = _run_ir_or_pop_suite(
            "POP_dev200_Recal_cal200",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_pv=pop_cal_pv_d, cal_pc=pop_cal_pc_d, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_pv=pop_dev_pv_d, eval_pc=pop_dev_pc_d, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, use_fixed_a64_thr=False,
        )

        # 5. Real AOS Zenodo 4024677 (Experiments 1-10: Order 2 E8 & Order 1 E9!)
        print("[5/9] Running Experiments 1-10 on AOS Zenodo 4024677 (40 non-TEST vps, 6-fold LOSO)...", flush=True)
        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12b_split_allowed(str(v["split"]), str(v["scene"]))

        src_pv_map: dict[str, np.ndarray] = {}
        src_pc_map: dict[str, np.ndarray] = {}
        for i, k in enumerate(aos_v["keys"]):
            if k.startswith("src::"):
                fk = k[len("src::"):]
                src_pv_map[fk] = aos_v["probs"][i]
                src_pc_map[fk] = aos_c["probs"][i]
        aos_src_sz = {fk: (512, 512) for fk in src_pv_map}
        src_dv = extract_dets_from_prob_dict(src_pv_map, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_dc = extract_dets_from_prob_dict(src_pc_map, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")

        mv_v = _build_mv_from_src_dets(vp_list, K, src_dv, conf_floor=0.50, rescue_thr=0.995)
        mv_c = _build_mv_from_src_dets(vp_list, K, src_dc, conf_floor=0.50, rescue_thr=0.995)
        mv_vd = {k: _preds_to_dicts(v) for k, v in mv_v.items()}
        mv_cd = {k: _preds_to_dicts(v) for k, v in mv_c.items()}

        ev_A = evaluate_40vp_dual_loso(vp_list, mv_v, fp_budget=0.425)
        assert abs(ev_A["FROC25_0425"] - 0.99479) < 1e-3, ev_A["FROC25_0425"]
        assert abs(ev_A["LOSO_R25_micro"] - 0.98438) < 1e-3, ev_A["LOSO_R25_micro"]
        assert abs(ev_A["LOSO_R25_macro"] - 0.97500) < 1e-3, ev_A["LOSO_R25_macro"]
        ev_A = evaluate_40vp_dual_loso(vp_list, mv_v, baseline_op_preds=ev_A["op_preds"], fp_budget=0.425)
        print(f"  [AOS VERIFIED] ViT-S FROC25={ev_A['FROC25_0425']:.4f} R25m={ev_A['LOSO_R25_micro']:.4f} R25M={ev_A['LOSO_R25_macro']:.4f} FP25={ev_A['LOSO_FP25']:.4f} emp={ev_A['empty_FP']:.4f}", flush=True)

        aos_rows: list[dict[str, Any]] = []
        aos_ev_map: dict[str, dict[str, Any]] = {}
        aos_decomp: list[dict[str, Any]] = []
        aos_scene_rows: list[dict[str, Any]] = []

        def _reg_aos(eid: str, lbl: str, order: str, preds_map: Mapping[str, Sequence[EvaluationPrediction]]) -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(vp_list, preds_map, baseline_op_preds=ev_A["op_preds"], fp_budget=0.425)
            aos_ev_map[eid] = ev
            aos_rows.append({
                "exp_id": eid, "short_label": lbl, "order": order,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "LOSO_R50": ev["LOSO_R50"], "LOSO_P25_micro": ev["LOSO_P25_micro"], "LOSO_F1_25": ev["LOSO_F1_25"],
                "LOSO_FP25": ev["LOSO_FP25"], "fp_budget_ok": ev["fp_budget_ok"],
                "empty_FP": ev["empty_FP"], "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"],
                "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "mean_matched_iou25": ev["mean_matched_iou25"], "ctr_err_px": ev["ctr_err_px"],
            })
            aos_decomp.append({"system_id": eid, "short_label": lbl, **ev["decomp"]})
            for sc in POS_SCENES:
                aos_scene_rows.append({"exp_id": eid, "short_label": lbl, "scene": sc, **ev["per_scene"][sc]})
            return ev

        # Exp 1: Single-model AOS MR-25 baselines
        _reg_aos("E1_vits_only", "E1: ViT-S MR-25 (Frozen)", "single_mv", mv_v)
        _reg_aos("E1_convnext_only", "E1: ConvNeXt-T MR-25 (11.5)", "single_mv", mv_c)

        # Exp 8 (Order 2): Independent MR-25 consensus -> Cross-backbone fusion
        for eid, lbl, meth, kw in [
            ("E8a_mv_then_nms", "E8a [MV→Fuse]: NMS Union", "nms_union", {"nms_iou": 0.50}),
            ("E8b_mv_then_wbf", "E8b [MV→Fuse]: WBF (0.60)", "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E8c_mv_then_rescue", "E8c [MV→Fuse]: ViT-S Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E8d_mv_then_loc_refine", "E8d [MV→Fuse]: Loc-Refine", "loc_refine", {"loc_w_vits": 0.55, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E8e_mv_then_selective", "E8e [MV→Fuse]: Selective", "selective_low_conf", {"protect_thr": 0.992, "rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}),
        ]:
            pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_vd[str(v["vp_id"])], mv_cd[str(v["vp_id"])], method=meth, **kw)) for v in vp_list}
            _reg_aos(eid, lbl, "Order2_MV_then_Fuse", pm)

        # Exp 9 (Order 1): Per-view FP32 probability-map or box fusion -> Canonical MR-25 consensus
        pv_prob_w_maps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_pc_map[fk], mode="weighted", w_vits=0.65) for fk in src_pv_map}
        pv_prob_50_maps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_pc_map[fk], mode="weighted", w_vits=0.50) for fk in src_pv_map}
        pv_prob_gm_maps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_pc_map[fk], mode="geom_mean", w_vits=0.50) for fk in src_pv_map}
        pv_prob_mx_maps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_pc_map[fk], mode="max", w_vits=0.50) for fk in src_pv_map}
        pv_prob_sel_maps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_pc_map[fk], mode="selective_low_conf", w_vits=0.60) for fk in src_pv_map}

        for eid, lbl, pmaps in [
            ("E9a_perview_prob_w_then_mv", "E9a [Fuse→MV]: Prob (0.65/0.35)", pv_prob_w_maps),
            ("E9b_perview_prob50_then_mv", "E9b [Fuse→MV]: Prob (50/50)", pv_prob_50_maps),
            ("E9b2_perview_geom_then_mv", "E9b2 [Fuse→MV]: Prob Geom-Mean", pv_prob_gm_maps),
            ("E9b3_perview_max_then_mv", "E9b3 [Fuse→MV]: Prob Max", pv_prob_mx_maps),
            ("E9f_perview_selective_then_mv", "E9f [Fuse→MV]: Selective Prob", pv_prob_sel_maps),
        ]:
            dets = extract_dets_from_prob_dict(pmaps, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", _build_mv_from_src_dets(vp_list, K, dets, conf_floor=0.50, rescue_thr=0.995))

        for eid, lbl, meth, kw, cf in [
            ("E9c_perview_wbf_then_mv", "E9c [Fuse→MV]: Per-View WBF", "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}, 0.40),
            ("E9d_perview_loc_refine_then_mv", "E9d [Fuse→MV]: Per-View LocRef", "loc_refine", {"loc_w_vits": 0.55, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
            ("E9e_perview_rescue_then_mv", "E9e [Fuse→MV]: Per-View Rescue", "vits_primary_rescue", {"rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
        ]:
            dets = {fk: fuse_thermal_pair_frame(src_dv[fk], src_dc[fk], method=meth, **kw) for fk in src_dv}
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", _build_mv_from_src_dets(vp_list, K, dets, conf_floor=cf, rescue_thr=0.995))

        # Exp 10: Agreement-based FP suppression (Diagnostic Control ONLY)
        ag_pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_vd[str(v["vp_id"])], mv_cd[str(v["vp_id"])], method="agree_only_ctrl", w_vits=0.60, iou_match=0.25, center_tol_px=18.0)) for v in vp_list}
        _reg_aos("E10_CTRL_agree_only", "E10 CTRL: Agree Only (IoU≥0.25)", "E10_CTRL", ag_pm)

        # 6. Paired statistical comparisons (B=5,000 + exact sign-flip + Holm-Bonferroni)
        print("[6/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        n_boot = int(cfg["statistics"]["bootstrap_resamples"])
        seed = int(cfg["statistics"]["seed"])
        ir_stats = compute_image_level_holm_contrasts(
            ir_ev_map,
            [
                ("IR_val600", "CNX - ViT-S", "E1_convnext_only", "E1_vits_only"),
                ("IR_val600", "E3 WBF - ViT-S", "E3_wbf", "E1_vits_only"),
                ("IR_val600", "E4 Rescue - ViT-S", "E4_vits_primary_cnx_rescue", "E1_vits_only"),
                ("IR_val600", "E5 LocRef - ViT-S", "E5_cnx_loc_refine", "E1_vits_only"),
                ("IR_val600", "E6a ProbW - ViT-S", "E6a_prob_weighted", "E1_vits_only"),
                ("IR_val600", "E6b Prob50 - ViT-S", "E6b_prob_equal50", "E1_vits_only"),
                ("IR_val600", "E7 Sel - ViT-S", "E7_selective_low_conf", "E1_vits_only"),
                ("IR_val600", "E10 CTRL - ViT-S", "E10_CTRL_agree_only", "E1_vits_only"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        pop_stats = compute_image_level_holm_contrasts(
            pop_zs_map,
            [
                ("POP_dev200_ZS", "CNX - ViT-S", "E1_convnext_only", "E1_vits_only"),
                ("POP_dev200_ZS", "E6b Prob50 - ViT-S", "E6b_prob_equal50", "E1_vits_only"),
                ("POP_dev200_ZS", "E6d ProbMax - ViT-S", "E6d_prob_max", "E1_vits_only"),
                ("POP_dev200_ZS", "E4 Rescue - ViT-S", "E4_vits_primary_cnx_rescue", "E1_vits_only"),
                ("POP_dev200_ZS", "E10 CTRL - ViT-S", "E10_CTRL_agree_only", "E1_vits_only"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        aos_stats = compute_stage11_12a_holm_contrasts(
            aos_ev_map,
            [
                ("AOS_vs_ViTS", "CNX - ViT-S", "E1_convnext_only", "E1_vits_only"),
                ("AOS_vs_ViTS", "E8b MV->WBF - ViT-S", "E8b_mv_then_wbf", "E1_vits_only"),
                ("AOS_vs_ViTS", "E8c MV->Rescue - ViT-S", "E8c_mv_then_rescue", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9a ProbW->MV - ViT-S", "E9a_perview_prob_w_then_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9b Prob50->MV - ViT-S", "E9b_perview_prob50_then_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9c WBF->MV - ViT-S", "E9c_perview_wbf_then_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9f SelProb->MV - ViT-S", "E9f_perview_selective_then_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E10 CTRL - ViT-S", "E10_CTRL_agree_only", "E1_vits_only"),
                ("AOS_order", "E9c WBF->MV - E8b MV->WBF", "E9c_perview_wbf_then_mv", "E8b_mv_then_wbf"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        all_stats = ir_stats + pop_stats + aos_stats

        # 7. Export CSVs, 8 PNG figures & 102-sheet cumulative workbook
        print("[7/9] Exporting CSVs, 8 PNG figures, and 102-sheet cumulative workbook...", flush=True)
        _write_csv(doc_dir / "checkpoint_and_alignment_audit.csv", align_rows)
        _write_csv(doc_dir / "ir_val600_experiments_1_to_10.csv", ir_rows)
        _write_csv(doc_dir / "ir_val600_visibility_and_sequence.csv", ir_vis_rows)
        _write_csv(doc_dir / "aos_40vp_experiments_1_to_10.csv", aos_rows)
        _write_csv(doc_dir / "aos_40vp_per_scene_and_order.csv", aos_scene_rows)
        _write_csv(doc_dir / "pop_dev200_experiments_1_to_10.csv", pop_zs_rows + pop_rc_rows)
        _write_csv(doc_dir / "fp_suppression_and_loc_decomposition.csv", ir_decomp + aos_decomp + pop_zs_decomp)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", all_stats)
        _write_csv(doc_dir / "dev_fold_selected_params.csv", ir_prms + pop_prms)

        # Prepare galleries
        ir_gal = []
        for idx in (5, 120, 340):
            k = ir_val_v["keys"][idx]
            fn = ir_val_v["file_names"][idx]
            with Image.open(ir_root / "images" / fn) as im:
                g_im = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            pv, pcn = ir_val_pv_d[k], ir_val_pc_d[k]
            pb = blend_prob_maps_fp32(pv, pcn, mode="weighted", w_vits=0.50)
            pb_b = [d["box"] for d in extract_dets_from_prob_dict({k: pb}, ir_val_sz, mask_threshold=0.30, min_area=64, score_agg="p90")[k] if d["confidence"] >= 0.99]
            ir_gal.append({
                "id": k, "img": g_im, "pv": pv, "pc": pcn, "pb": pb,
                "gt": [g.box for g in ir_val_gt[k]],
                "pv_b": [d["box"] for d in ir_ev_map["E1_vits_only"]["op_preds"][k]],
                "pb_b": pb_b,
            })

        aos_gal = []
        for sc in ("O1", "O5", "O6", "F8"):
            v = next(x for x in vp_list if x["scene"] == sc)
            fk = str(v["ref_fkey"])
            vid = str(v["vp_id"])
            aos_gal.append({
                "scene": sc, "img": th_frame_u8[fk],
                "pv": src_pv_map[fk], "pc": src_pc_map[fk], "pb": pv_prob_50_maps[fk],
                "gt": [g.box for g in v["gts"]],
                "v_b": [d["box"] for d in aos_ev_map["E1_vits_only"]["op_preds"][vid]],
                "f_b": [d["box"] for d in aos_ev_map["E9b_perview_prob50_then_mv"]["op_preds"][vid]],
            })

        fig_names = _generate_8_figures(
            fig_dir,
            ir_rows=ir_rows, aos_rows=aos_rows, pop_zs_rows=pop_zs_rows, pop_rc_rows=pop_rc_rows,
            align_rows=align_rows, ir_vis_rows=ir_vis_rows, aos_scene_rows=aos_scene_rows,
            aos_decomp_rows=aos_decomp, ir_gal=ir_gal, aos_gal=aos_gal,
        )

        wb_in = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12A.xlsx"
        wb_out = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12B.xlsx"
        n_sheets, wb_sha = _build_cumulative_workbook(
            wb_in, wb_out,
            [
                ("S11_12B_Align_Audit", align_rows),
                ("S11_12B_IR_val600", ir_rows),
                ("S11_12B_IR_VisSeq", ir_vis_rows),
                ("S11_12B_AOS_40vp", aos_rows),
                ("S11_12B_AOS_PerScene", aos_scene_rows),
                ("S11_12B_POP_dev200", pop_zs_rows + pop_rc_rows),
                ("S11_12B_FP_Decomp", ir_decomp + aos_decomp + pop_zs_decomp),
                ("S11_12B_Bootstrap_Holm", all_stats),
            ],
        )
        assert _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"]) == wb_shas

        print("\n=== STAGE 11.12B HEADLINE: IR val600 ===")
        for r in ir_rows:
            print(f"  {r['short_label']:34s} | R50={r['R50']:.4f} AP50={r['AP50']:.4f} AP75={r['AP75']:.4f} F1={r['F1_50']:.4f} FP50={r['FP50_img']:.4f}")
        print("\n=== STAGE 11.12B HEADLINE: AOS 40-vp ===")
        for r in aos_rows:
            print(f"  {r['short_label']:34s} | R25m={r['LOSO_R25_micro']:.4f} R25M={r['LOSO_R25_macro']:.4f} AP50={r['AP50']:.4f} FROC25={r['FROC25_0425']:.4f} FP25={r['LOSO_FP25']:.4f} emp={r['empty_FP']:.4f}")

        # 8. Log online W&B aggregate metrics, tables, native charts
        print("[8/9] Logging online W&B aggregate metrics, tables, and native charts...", flush=True)
        wb_run_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_run_id is not None:
            agg = {
                "stage11_12b/ir_vits_R50": ir_ev_map["E1_vits_only"]["R50"],
                "stage11_12b/ir_vits_AP75": ir_ev_map["E1_vits_only"]["AP75"],
                "stage11_12b/ir_cnx_R50": ir_ev_map["E1_convnext_only"]["R50"],
                "stage11_12b/ir_cnx_AP75": ir_ev_map["E1_convnext_only"]["AP75"],
                "stage11_12b/ir_E6b_prob50_R50": ir_ev_map["E6b_prob_equal50"]["R50"],
                "stage11_12b/ir_E6b_prob50_AP75": ir_ev_map["E6b_prob_equal50"]["AP75"],
                "stage11_12b/ir_E6b_prob50_FP50": ir_ev_map["E6b_prob_equal50"]["FP50_img"],
                "stage11_12b/aos_vits_R25_micro": ev_A["LOSO_R25_micro"],
                "stage11_12b/aos_vits_R25_macro": ev_A["LOSO_R25_macro"],
                "stage11_12b/aos_E9b_prob50_R25_micro": aos_ev_map["E9b_perview_prob50_then_mv"]["LOSO_R25_micro"],
                "stage11_12b/aos_E9b_prob50_AP50": aos_ev_map["E9b_perview_prob50_then_mv"]["AP50"],
                "stage11_12b/aos_E9b_prob50_FP25": aos_ev_map["E9b_perview_prob50_then_mv"]["LOSO_FP25"],
                "stage11_12b/pop_ms_vits_img": round(ms_v_pd, 2),
                "stage11_12b/pop_ms_cnx_img": round(ms_c_pd, 2),
                "stage11_12b/n_stat_tests": len(all_stats),
                "stage11_12b/n_holm_sig_05": sum(1 for r in all_stats if r.get("sig_holm_05")),
                "stage11_12b/workbook_sheets": n_sheets,
                "stage11_12b/elapsed_seconds": round(time.perf_counter() - t0, 2),
                "stage11_12b/rss_mib": _rss_mib(),
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            tracker.log_table("stage11_12b_ir_val600", columns=list(ir_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in ir_rows[0].keys()] for r in ir_rows])
            tracker.log_table("stage11_12b_aos_40vp", columns=list(aos_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in aos_rows[0].keys()] for r in aos_rows])
            tracker.log_table("stage11_12b_pop_dev200", columns=list(pop_zs_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in pop_zs_rows[0].keys()] for r in pop_zs_rows + pop_rc_rows])
            tracker.log_table("stage11_12b_paired_bootstrap_holm", columns=list(all_stats[0].keys()), rows=[[None if r[k] == "" else r[k] for k in all_stats[0].keys()] for r in all_stats])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    t_ir = tracker._wandb.Table(columns=["Exp", "R50", "AP75", "FP50"], data=[[r["short_label"], r["R50"], r["AP75"], r["FP50_img"]] for r in ir_rows])
                    t_ao = tracker._wandb.Table(columns=["Exp", "R25_micro", "AP50", "FP25"], data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"], r["LOSO_FP25"]] for r in aos_rows])
                    tracker._run.log({
                        "stage11_12b/bar_IR_AP75": tracker._wandb.plot.bar(t_ir, "Exp", "AP75", title="Stage 11.12B: IR val600 AP75"),
                        "stage11_12b/bar_AOS_R25_micro": tracker._wandb.plot.bar(t_ao, "Exp", "R25_micro", title="Stage 11.12B: AOS LOSO R25 (micro)"),
                    })
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12B",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "device": str(device),
            "elapsed_seconds": elapsed,
            "rss_mib": _rss_mib(),
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "airesq_zip_reopened": False,
            "checkpoints_sha256": {"vits16_16c7": vits_sha, "convnext_tiny_11_5": cnx_sha},
            "workbook_out_name": wb_out.name,
            "workbook_out_sheets": n_sheets,
            "workbook_out_sha256": wb_sha,
            "preserved_workbooks_sha256": wb_shas,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "figures": fig_names,
            "wandb": {"run_id": wb_run_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"]},
            "n_ir_experiments": len(ir_rows),
            "n_aos_experiments": len(aos_rows),
            "n_pop_experiments": len(pop_zs_rows) + len(pop_rc_rows),
            "n_stat_tests": len(all_stats),
            "n_holm_sig_05": sum(1 for r in all_stats if r.get("sig_holm_05")),
            "next_stages_started": False,
        }
        (doc_dir / "stage_11_12b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12B complete in {elapsed:.1f}s | workbook={wb_out.name} ({n_sheets} sheets) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
