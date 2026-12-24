#!/usr/bin/env python3
"""Stage 11.12C: Satellite-Pretrained ViT-L and ViT-S Complementary Thermal Ensemble.

Controlled zero-retraining ensemble study combining:
  - Model A (frozen winner): DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, ImageNet norm)
  - Model B (satellite ViT-L): DINOv3 ViT-L/16 SAT-493M + Dino U-Net (11.2, SAT norm)
  - Model C (matched control): DINOv3 ViT-L/16 Web + Dino U-Net (11.3, ImageNet norm)

Across three strictly non-TEST benchmarks:
  - ForestPersonsIR val600 (cal100-only tuning; test1376 locked)
  - Real AOS Zenodo 4024677 (40 non-TEST vps, 6-fold LOSO, Order 1 & Order 2; TEST locked)
  - Authorized POP dev200 (zero-shot a64 + cal200 F13/F14 -> dev200 F15/F16; protected_test900 locked)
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
from collections import Counter, defaultdict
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
from forestpersons.stage11_12c_vitl_sat_vits_ensemble import (
    assert_stage11_12c_split_allowed,
    blend_prob_maps_fp32,
    compute_effective_latency,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    fuse_selective_activation_frame,
    fuse_thermal_pair_frame,
    select_atomic_threshold_at_iou,
    sha256_file,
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


def _load_pop_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        sw = [int(x) for x in z["source_widths"].tolist()]
        sh = [int(x) for x in z["source_heights"].tolist()]
        return {
            "probs": z["probs"].astype(np.float32),
            "keys": [str(k) for k in z["keys"].tolist()],
            "sizes": list(zip(sw, sh)),
            "ms_per_image": float(z["ms_per_image"]),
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


def _load_pop_split(art_root: Path, cfg_ds: Mapping[str, Any], split_name: str) -> dict[str, Any]:
    assert_stage11_12c_split_allowed(split_name)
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
        assert_stage11_12c_split_allowed(split_name, fl)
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


def _tune_pair_fusion(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_dv: Mapping[str, Sequence[Mapping[str, Any]]],
    cal_dl: Mapping[str, Sequence[Mapping[str, Any]]],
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
                    cal_dv.get(iid, []),
                    cal_dl.get(iid, []),
                    method=method,
                    w_vits=float(prm.get("w_vits", 0.60)),
                    iou_match=iou_match,
                    center_tol_px=None,
                    rescue_floor=float(prm.get("rescue_floor", 0.99)),
                    protect_thr=float(prm.get("protect_thr", 0.995)),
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


def _tune_prob_blend(
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_pv: Mapping[str, np.ndarray],
    cal_pl: Mapping[str, np.ndarray],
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
        blended = {k: blend_prob_maps_fp32(cal_pv[k], cal_pl[k], mode=mode, w_vits=w) for k in cal_ids}
        dets = extract_dets_from_prob_dict(blended, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        preds_ev = {k: _dicts_to_preds(k, dets[k]) for k in cal_ids}
        sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, preds_ev, fp_budget=fp_budget, iou_thr=iou_thr)
        key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_w = float(w)
            best_t = float(sel["threshold"])
    return best_w, best_t


def _run_single_frame_ensemble_suite(
    dataset_label: str,
    *,
    cal_ids: Sequence[str],
    cal_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    cal_pv: Mapping[str, np.ndarray],
    cal_ps: Mapping[str, np.ndarray],
    cal_pw: Mapping[str, np.ndarray],
    cal_sizes: Mapping[str, tuple[int, int]],
    eval_ids: Sequence[str],
    eval_gt: Mapping[str, Sequence[EvaluationGroundTruth]],
    eval_pv: Mapping[str, np.ndarray],
    eval_ps: Mapping[str, np.ndarray],
    eval_pw: Mapping[str, np.ndarray],
    eval_sizes: Mapping[str, tuple[int, int]],
    eval_groups: Mapping[str, str],
    cfg: Mapping[str, Any],
    ms_vits: float,
    ms_sat: float,
    ms_web: float,
    use_fixed_a64_thr: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fg = cfg["fusion_grids"]
    fp_b = float(fg["fp_budget"])
    wbf_iou = float(fg["wbf_iou"])
    empty_pt = float(fg["empty_prob_trigger"])

    cal_dv = extract_dets_from_prob_dict(cal_pv, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_ds = extract_dets_from_prob_dict(cal_ps, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    cal_dw = extract_dets_from_prob_dict(cal_pw, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dv = extract_dets_from_prob_dict(eval_pv, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_ds = extract_dets_from_prob_dict(eval_ps, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
    ev_dw = extract_dets_from_prob_dict(eval_pw, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")

    rows: list[dict[str, Any]] = []
    ev_map: dict[str, dict[str, Any]] = {}
    decomp_rows: list[dict[str, Any]] = []
    sel_eff_rows: list[dict[str, Any]] = []

    def _sel_thr(c_preds: Mapping[str, Sequence[EvaluationPrediction]]) -> float:
        if use_fixed_a64_thr:
            return 0.99
        return float(select_atomic_threshold_at_iou(cal_ids, cal_gt, c_preds, fp_budget=fp_b, iou_thr=0.50)["threshold"])

    # Exp 1: Single-model baselines (all matched a64!)
    v_ev_p = {k: _dicts_to_preds(k, ev_dv[k]) for k in eval_ids}
    s_ev_p = {k: _dicts_to_preds(k, ev_ds[k]) for k in eval_ids}
    w_ev_p = {k: _dicts_to_preds(k, ev_dw[k]) for k in eval_ids}
    v_thr = 0.99 if use_fixed_a64_thr else _sel_thr({k: _dicts_to_preds(k, cal_dv[k]) for k in cal_ids})
    s_thr = 0.99 if use_fixed_a64_thr else _sel_thr({k: _dicts_to_preds(k, cal_ds[k]) for k in cal_ids})
    w_thr = 0.99 if use_fixed_a64_thr else _sel_thr({k: _dicts_to_preds(k, cal_dw[k]) for k in cal_ids})

    e1_v = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, group_by_id=eval_groups)
    base_op = e1_v["op_preds"]
    e1_v = evaluate_single_frame_suite(eval_ids, eval_gt, v_ev_p, conf_threshold=v_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)
    e1_s = evaluate_single_frame_suite(eval_ids, eval_gt, s_ev_p, conf_threshold=s_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)
    e1_w = evaluate_single_frame_suite(eval_ids, eval_gt, w_ev_p, conf_threshold=w_thr, primary_iou=0.50, fp_budget=fp_b, baseline_op_preds=base_op, group_by_id=eval_groups)

    def _rec(eid: str, lbl: str, exp_grp: str, pair_type: str, ev: dict[str, Any], cfg_note: str) -> None:
        ev_map[eid] = ev
        rows.append({
            "dataset": dataset_label, "exp_id": eid, "short_label": lbl, "exp_group": exp_grp, "pair_type": pair_type,
            "conf_thr": ev["conf_threshold"], "R25": ev["R25"], "R50": ev["R50"], "R75": ev["R75"],
            "P50": ev["P50"], "F1_50": ev["F1_50"], "FP50_img": ev["FP50_img"], "FP25_img": ev["FP25_img"],
            "fp_budget_ok": ev["fp_budget_ok"], "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
            "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
            "ctr_err_px": ev["ctr_err_px"], "mean_matched_iou": ev["mean_matched_iou"], "params": cfg_note,
        })
        decomp_rows.append({"dataset": dataset_label, "exp_id": eid, "short_label": lbl, "pair_type": pair_type, **ev["decomp"]})

    _rec("E1_vits_only", "E1: ViT-S Web (Frozen, a64)", "E1_baseline", "single_vits", e1_v, "single")
    _rec("E1_vitl_sat_only", "E1: ViT-L SAT-493M (a64)", "E1_baseline", "single_sat", e1_s, "single_sat_norm")
    _rec("E1_vitl_web_only", "E1: ViT-L Web Ctrl (a64)", "E1_baseline", "single_web_ctrl", e1_w, "single_in_norm")

    # Exp 2 & 3: Detection NMS union (SAT vs Web control)
    for eid, lbl, pt, cal_d2, ev_d2 in [
        ("E2_union_vits_sat", "E2: Union ViT-S + SAT", "vits_sat", cal_ds, ev_ds),
        ("E3_union_vits_web", "E3: Union ViT-S + Web (Ctrl)", "vits_web_ctrl", cal_dw, ev_dw),
    ]:
        cp = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(cal_dv[k], cal_d2[k], method="nms_union", nms_iou=0.50)) for k in cal_ids}
        ep = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_d2[k], method="nms_union", nms_iou=0.50)) for k in eval_ids}
        _rec(eid, lbl, "E2_E3_union", pt, evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=_sel_thr(cp), baseline_op_preds=base_op, group_by_id=eval_groups), "nms=0.50")

    # Exp 4: Alignment-tolerant WBF (IoU=0.40 -> match iou=wbf_iou, cal-tuned weight)
    w_grid = [{"w_vits": w} for w in fg["wbf_weights_vits"]]
    for eid, lbl, pt, cal_d2, ev_d2 in [
        ("E4a_wbf_vits_sat", "E4a: WBF ViT-S + SAT", "vits_sat", cal_ds, ev_ds),
        ("E4b_wbf_vits_web", "E4b: WBF ViT-S + Web (Ctrl)", "vits_web_ctrl", cal_dw, ev_dw),
    ]:
        bp, bt = _tune_pair_fusion(cal_ids, cal_gt, cal_dv, cal_d2, method="wbf", grid=w_grid, fp_budget=fp_b, iou_match=wbf_iou)
        ep = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_d2[k], method="wbf", w_vits=bp["w_vits"], iou_match=wbf_iou, center_tol_px=None)) for k in eval_ids}
        _rec(eid, f"{lbl} (w={bp['w_vits']:.2f})", "E4_wbf", pt, evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=(0.99 if use_fixed_a64_thr else bt), baseline_op_preds=base_op, group_by_id=eval_groups), f"w={bp['w_vits']:.2f},iou={wbf_iou}")

    # Exp 5: Selective ViT-L rescue (ViT-S primary preserved 100%)
    r_grid = [{"rescue_floor": rf, "loc_w_vits": 0.55} for rf in fg["rescue_floors"]]
    for eid, lbl, pt, cal_d2, ev_d2 in [
        ("E5a_rescue_sat", "E5a: Rescue ViT-S + SAT", "vits_sat", cal_ds, ev_ds),
        ("E5b_rescue_web", "E5b: Rescue ViT-S + Web (Ctrl)", "vits_web_ctrl", cal_dw, ev_dw),
    ]:
        bp, bt = _tune_pair_fusion(cal_ids, cal_gt, cal_dv, cal_d2, method="vits_primary_rescue", grid=r_grid, fp_budget=fp_b, iou_match=0.30)
        ep = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_d2[k], method="vits_primary_rescue", rescue_floor=bp["rescue_floor"], loc_w_vits=0.55, iou_match=0.30, center_tol_px=None)) for k in eval_ids}
        _rec(eid, lbl, "E5_rescue", pt, evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=(0.99 if use_fixed_a64_thr else bt), baseline_op_preds=base_op, group_by_id=eval_groups), f"floor={bp['rescue_floor']}")

    # Exp 6: Localization refinement (ViT-S confidences unchanged)
    l_grid = [{"loc_w_vits": lw} for lw in fg["loc_weights_vits"]]
    for eid, lbl, pt, cal_d2, ev_d2 in [
        ("E6a_loc_refine_sat", "E6a: LocRef ViT-S + SAT", "vits_sat", cal_ds, ev_ds),
        ("E6b_loc_refine_web", "E6b: LocRef ViT-S + Web (Ctrl)", "vits_web_ctrl", cal_dw, ev_dw),
    ]:
        bp, _ = _tune_pair_fusion(cal_ids, cal_gt, cal_dv, cal_d2, method="loc_refine", grid=l_grid, fp_budget=fp_b, iou_match=0.30)
        ep = {k: _dicts_to_preds(k, fuse_thermal_pair_frame(ev_dv[k], ev_d2[k], method="loc_refine", loc_w_vits=bp["loc_w_vits"], iou_match=0.30, center_tol_px=None)) for k in eval_ids}
        _rec(eid, f"{lbl} (w={bp['loc_w_vits']:.2f})", "E6_loc_refine", pt, evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=v_thr, baseline_op_preds=base_op, group_by_id=eval_groups), f"loc_w={bp['loc_w_vits']:.2f}")

    # Exp 7: Confidence-weighted & equal/max FP32 probability-map fusion
    bw_s, _ = _tune_prob_blend(cal_ids, cal_gt, cal_pv, cal_ps, cal_sizes, mode="weighted", weights=fg["prob_weights_vits"], fp_budget=fp_b)
    bw_w, _ = _tune_prob_blend(cal_ids, cal_gt, cal_pv, cal_pw, cal_sizes, mode="weighted", weights=fg["prob_weights_vits"], fp_budget=fp_b)
    for eid, lbl, pt, cal_p2, ev_p2, pmode, pw in [
        ("E7a_prob_weighted_sat", f"E7a: Prob SAT (w={bw_s:.2f})", "vits_sat", cal_ps, eval_ps, "weighted", bw_s),
        ("E7b_prob_equal50_sat", "E7b: Prob SAT (50/50)", "vits_sat", cal_ps, eval_ps, "weighted", 0.50),
        ("E7c_prob_max_sat", "E7c: Prob SAT (Max)", "vits_sat", cal_ps, eval_ps, "max", 0.50),
        ("E7d_prob_equal50_web", "E7d: Prob Web Ctrl (50/50)", "vits_web_ctrl", cal_pw, eval_pw, "weighted", 0.50),
        ("E7e_prob_weighted_web", f"E7e: Prob Web Ctrl (w={bw_w:.2f})", "vits_web_ctrl", cal_pw, eval_pw, "weighted", bw_w),
    ]:
        cb = {k: blend_prob_maps_fp32(cal_pv[k], cal_p2[k], mode=pmode, w_vits=pw) for k in cal_ids}
        eb = {k: blend_prob_maps_fp32(eval_pv[k], ev_p2[k], mode=pmode, w_vits=pw) for k in eval_ids}
        cd = extract_dets_from_prob_dict(cb, cal_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        ed = extract_dets_from_prob_dict(eb, eval_sizes, mask_threshold=0.30, min_area=64, score_agg="p90")
        cp = {k: _dicts_to_preds(k, cd[k]) for k in cal_ids}
        ep = {k: _dicts_to_preds(k, ed[k]) for k in eval_ids}
        _rec(eid, lbl, "E7_prob_map", pt, evaluate_single_frame_suite(eval_ids, eval_gt, ep, conf_threshold=_sel_thr(cp), baseline_op_preds=base_op, group_by_id=eval_groups), f"mode={pmode},w={pw:.2f}")

    # Exp 10: Selective activation of ViT-L ONLY on uncertain ViT-S frames
    for eid, lbl, pt, cal_p2, ev_p2, cal_d2, ev_d2, ms_l in [
        ("E10a_sel_act_sat", "E10a: SelAct ViT-S -> SAT", "vits_sat", cal_ps, eval_ps, cal_ds, ev_ds, ms_sat),
        ("E10b_sel_act_web", "E10b: SelAct ViT-S -> Web (Ctrl)", "vits_web_ctrl", cal_pw, eval_pw, cal_dw, ev_dw, ms_web),
    ]:
        # Choose protect_thr on cal (prefer high recall, low FP, genuine selectivity < 95%)
        best_pt = float(fg["protect_thrs"][1])  # 0.995 default
        best_key = None
        for pt_thr in fg["protect_thrs"]:
            cp_sel: dict[str, list[EvaluationPrediction]] = {}
            c_act = 0
            for k in cal_ids:
                dets, act, _ = fuse_selective_activation_frame(
                    cal_pv[k], cal_p2[k], cal_dv[k], cal_d2[k],
                    mode="vits_primary_rescue", w_vits=0.50, orig_size=cal_sizes[k],
                    protect_thr=float(pt_thr), rescue_floor=0.99, empty_prob_trigger=empty_pt,
                )
                c_act += int(act)
                cp_sel[k] = _dicts_to_preds(k, dets)
            sel = select_atomic_threshold_at_iou(cal_ids, cal_gt, cp_sel, fp_budget=fp_b, iou_thr=0.50)
            ar = c_act / max(len(cal_ids), 1)
            key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), -round(ar, 4))
            if best_key is None or key > best_key:
                best_key = key
                best_pt = float(pt_thr)

        ep_sel: dict[str, list[EvaluationPrediction]] = {}
        reasons = Counter()
        n_act = 0
        for k in eval_ids:
            dets, act, rsn = fuse_selective_activation_frame(
                eval_pv[k], ev_p2[k], ev_dv[k], ev_d2[k],
                mode="vits_primary_rescue", w_vits=0.50, orig_size=eval_sizes[k],
                protect_thr=best_pt, rescue_floor=0.99, empty_prob_trigger=empty_pt,
            )
            n_act += int(act)
            reasons[rsn] += 1
            ep_sel[k] = _dicts_to_preds(k, dets)
        ar = n_act / max(len(eval_ids), 1)
        lat = compute_effective_latency(ms_vits, ms_l, ar)
        c_sel_d = {
            k: _dicts_to_preds(
                k,
                fuse_selective_activation_frame(
                    cal_pv[k], cal_p2[k], cal_dv[k], cal_d2[k],
                    mode="vits_primary_rescue", w_vits=0.50, orig_size=cal_sizes[k],
                    protect_thr=best_pt, rescue_floor=0.99, empty_prob_trigger=empty_pt,
                )[0],
            )
            for k in cal_ids
        }
        ev = evaluate_single_frame_suite(eval_ids, eval_gt, ep_sel, conf_threshold=_sel_thr(c_sel_d), baseline_op_preds=base_op, group_by_id=eval_groups)
        _rec(eid, f"{lbl} ({ar*100:.1f}%)", "E10_selective_act", pt, ev, f"protect={best_pt},act={ar:.4f}")
        sel_eff_rows.append({
            "dataset": dataset_label, "exp_id": eid, "pair_type": pt, "protect_thr": best_pt,
            "n_total_frames": len(eval_ids), "n_activated": n_act,
            "activation_pct": round(ar * 100.0, 2),
            "skip_high_conf": reasons["vits_high_conf_skip"],
            "act_borderline": reasons["borderline_det"],
            "act_empty_sig": reasons["empty_with_signal"],
            "act_empty_nosig": reasons["empty_no_signal"],
            **lat,
            "R50": ev["R50"], "FP50_img": ev["FP50_img"], "AP75": ev["AP75"],
        })

    return rows, ev_map, decomp_rows, sel_eff_rows


def _generate_8_figures(
    fig_dir: Path,
    *,
    ir_rows: Sequence[Mapping[str, Any]],
    aos_rows: Sequence[Mapping[str, Any]],
    pop_zs_rows: Sequence[Mapping[str, Any]],
    pop_rc_rows: Sequence[Mapping[str, Any]],
    align_rows: Sequence[Mapping[str, Any]],
    sel_eff_rows: Sequence[Mapping[str, Any]],
    ir_vis_rows: Sequence[Mapping[str, Any]],
    aos_scene_rows: Sequence[Mapping[str, Any]],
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

    def _pcolor(pt: str) -> str:
        return {"single_vits": "#2563EB", "single_sat": "#7C3AED", "single_web_ctrl": "#64748B", "vits_sat": "#059669", "vits_web_ctrl": "#94A3B8"}.get(pt, "#334155")

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: Architecture Diagram
    fig, ax = plt.subplots(figsize=(14.0, 5.8), dpi=160)
    ax.set_xlim(0, 14); ax.set_ylim(0, 5.8); ax.axis("off")
    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.14", fc=fc, ec=ec, lw=2.0))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.6, color="#334155")
    def _arr(x1: float, y1: float, x2: float, y2: float, col: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.7, color=col))

    _box(0.3, 2.5, 2.0, 1.5, "Thermal Input", "256×320 LWIR\nIR / AOS / POP\n(TEST Locked)", "#FEF3C7", "#D97706")
    _box(2.9, 3.85, 2.8, 1.15, "ViT-S/16 Web (Frozen)", "ImageNet norm · 2fede9b9...\n22.9–33.6 ms/img · 1.21 GiB", "#DBEAFE", "#2563EB")
    _box(2.9, 2.35, 2.8, 1.15, "ViT-L SAT-493M (11.2)", "SAT norm · c64d1454...\n108.6 ms/img · 2.25 GiB", "#EDE9FE", "#7C3AED")
    _box(2.9, 0.85, 2.8, 1.15, "ViT-L Web Ctrl (11.3)", "ImageNet norm · 306ebcc7...\nMatched Scale Control", "#F1F5F9", "#64748B")
    _box(6.4, 3.1, 2.7, 1.5, "Ensemble Suite (E2–E7)", "NMS Union · WBF (0.40)\nRescue · LocRef · FP32 Prob\n(Unmatched ViT-S Preserved)", "#D1FAE5", "#059669")
    _box(6.4, 1.25, 2.7, 1.35, "Order 1 (E8) / Order 2 (E9)\n& Exp 10 Selective Gate", "Fuse→MV vs MV→Fuse\nUncertain ViT-S → ViT-L only", "#E0E7FF", "#4F46E5")
    _box(9.8, 2.25, 3.7, 1.75, "Matched Evaluation & Holm Audit", "Common 0.425 FP/img Budget\nExact SAT−Web Paired Contrasts\nB=5,000 Bootstrap + Sign-Flip (n=6)\n111-Sheet Workbook + W&B", "#F8FAFC", "#334155")

    _arr(2.35, 3.6, 2.85, 4.35, "#2563EB"); _arr(2.35, 3.2, 2.85, 2.95, "#7C3AED"); _arr(2.35, 2.85, 2.85, 1.45, "#64748B")
    _arr(5.75, 4.35, 6.35, 4.05, "#2563EB"); _arr(5.75, 2.95, 6.35, 3.65, "#7C3AED"); _arr(5.75, 1.45, 6.35, 1.85, "#64748B")
    _arr(5.75, 3.9, 6.35, 2.25, "#4F46E5"); _arr(9.15, 3.75, 9.75, 3.35, "#059669"); _arr(9.15, 2.0, 9.75, 2.85, "#4F46E5")

    ax.text(7.0, 5.45, "Stage 11.12C — Satellite-Pretrained ViT-L + ViT-S Complementary Thermal Ensemble", ha="center", fontsize=13, fontweight="bold", color="#0F172A")
    ax.text(7.0, 5.15, "Official Model-Specific Normalization Preserved · Mandatory ViT-L Web Control Isolates SAT-493M Pretraining from Capacity", ha="center", fontsize=8.8, color="#475569")
    fn = "01_architecture_diagram_stage11_12c.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: IR val600 (R50, AP75, FP50)
    lbls = [r["short_label"] for r in ir_rows]
    y = np.arange(len(lbls))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.6), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    axes[0].barh(y - 0.25, [r["R50"] for r in ir_rows], 0.24, label="Recall50", color="#2563EB")
    axes[0].barh(y, [r["AP75"] for r in ir_rows], 0.24, label="AP75 (Strict Loc)", color="#059669")
    axes[0].barh(y + 0.25, [r["F1_50"] for r in ir_rows], 0.24, label="F1@50", color="#7C3AED")
    axes[0].set_yticks(y); axes[0].set_yticklabels(lbls, fontsize=8.2); axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600: Recall50, AP75 & F1@50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.4)
    axes[1].barh(y, [r["FP50_img"] for r in ir_rows], 0.56, color=[_pcolor(r["pair_type"]) for r in ir_rows], label="Actual FP50/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.6, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("IR val600: Operating-Point FP50/image", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.4)
    fig.suptitle("Stage 11.12C — ForestPersonsIR val600 (Matched a64, SAT-493M vs Web Control)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "02_ir_val600_sat_vs_web_ensemble.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: AOS 40-vp (R25 micro/macro, AP50, FP25 & Empty FP)
    albls = [r["short_label"] for r in aos_rows]
    ay = np.arange(len(albls))
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 8.6), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    axes[0].barh(ay - 0.25, [r["LOSO_R25_micro"] for r in aos_rows], 0.24, label="LOSO R25 micro (a64)", color="#1D4ED8")
    axes[0].barh(ay, [r["LOSO_R25_macro"] for r in aos_rows], 0.24, label="LOSO R25 macro (ref)", color="#60A5FA")
    axes[0].barh(ay + 0.25, [r["AP50"] for r in aos_rows], 0.24, label="Strict AP50", color="#059669")
    axes[0].axvline(0.9844, color="#1D4ED8", ls=":", lw=1.2)
    axes[0].set_yticks(ay); axes[0].set_yticklabels(albls, fontsize=8.0); axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("AOS 40-vp: Recall25 & Strict AP50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8.3)
    axes[1].barh(ay - 0.16, [r["LOSO_FP25"] for r in aos_rows], 0.30, label="LOSO FP25/img", color="#EA580C")
    axes[1].barh(ay + 0.16, [r["empty_FP"] for r in aos_rows], 0.30, label="Empty-Forest FP/img", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.6, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("AOS 40-vp: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8.3)
    fig.suptitle("Stage 11.12C — Real AOS Zenodo 4024677 (Order 1 E8, Order 2 E9 & Exp 10 SelAct)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "03_aos_40vp_orders_sat_vs_web.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: POP dev200 ZS & cal200 Recal
    plbls = [r["short_label"] for r in pop_zs_rows]
    py = np.arange(len(plbls))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.6), sharey=True)
    axes[0].barh(py - 0.17, [r["R50"] for r in pop_zs_rows], 0.32, label="ZS a64 R50", color="#0EA5E9")
    axes[0].barh(py + 0.17, [r["R50"] for r in pop_rc_rows], 0.32, label="Recal F13/14 R50", color="#1D4ED8")
    axes[0].set_yticks(py); axes[0].set_yticklabels(plbls, fontsize=8.1); axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 0.45); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("POP dev200 (F15/F16): Recall50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.4)
    axes[1].barh(py - 0.17, [r["FP50_img"] for r in pop_zs_rows], 0.32, label="ZS a64 FP50/img", color="#F59E0B")
    axes[1].barh(py + 0.17, [r["FP50_img"] for r in pop_rc_rows], 0.32, label="Recal F13/14 FP50/img", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.6, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("POP dev200: Actual FP50/image", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.4)
    fig.suptitle("Stage 11.12C — Authorized POP dev200 Transfer (Zero-Shot a64 vs cal200 Recal)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fn = "04_pop_dev200_zeroshot_and_recal.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: IR Visibility Heatmap & AOS Per-Scene Heatmap
    vis_sub = [r for r in ir_vis_rows if r["breakdown_type"] == "visibility"][:12]
    vmat = np.array([[r.get("R20", 0.0), r.get("R40", 0.0), r.get("R70", 0.0), r.get("R100", 0.0)] for r in vis_sub], dtype=float)
    aos_pick = [
        "E1_vits_only", "E1_vitl_sat_only", "E1_vitl_web_only",
        "E8a_pv_prob_w_sat_mv", "E8b_pv_prob50_sat_mv", "E8b_ctrl_pv_prob50_web_mv",
        "E8d_pv_wbf_sat_mv", "E9c_mv_wbf_sat", "E9d_mv_rescue_sat",
        "E10a_aos_sel_act_sat", "E10b_aos_sel_act_web",
    ]
    lbl_map = {r["exp_id"]: r["short_label"] for r in aos_rows}
    smat = np.array([[next(x["R25"] for x in aos_scene_rows if x["exp_id"] == eid and x["scene"] == sc) for sc in POS_SCENES] for eid in aos_pick], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.9))
    im1 = axes[0].imshow(vmat, cmap="YlGnBu", vmin=0.65, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["R20", "R40", "R70", "R100"])
    axes[0].set_yticks(range(len(vis_sub))); axes[0].set_yticklabels([r["short_label"] for r in vis_sub], fontsize=8.0)
    for i in range(vmat.shape[0]):
        for j in range(vmat.shape[1]):
            axes[0].text(j, i, f"{vmat[i, j]:.3f}", ha="center", va="center", fontsize=7.0, color=("white" if vmat[i, j] > 0.87 else "#0F172A"))
    axes[0].set_title("IR val600 R50 by Visibility Stratum", fontweight="bold"); fig.colorbar(im1, ax=axes[0], fraction=0.035, pad=0.02)
    im2 = axes[1].imshow(smat, cmap="YlGnBu", vmin=0.50, vmax=1.0, aspect="auto")
    axes[1].set_xticks(range(len(POS_SCENES))); axes[1].set_xticklabels(POS_SCENES)
    axes[1].set_yticks(range(len(aos_pick))); axes[1].set_yticklabels([lbl_map[e] for e in aos_pick], fontsize=8.0)
    for i in range(smat.shape[0]):
        for j in range(smat.shape[1]):
            axes[1].text(j, i, f"{smat[i, j]:.2f}", ha="center", va="center", fontsize=7.2, color=("white" if smat[i, j] > 0.84 else "#0F172A"))
    axes[1].set_title("AOS 40-vp LOSO R25 by Scene (O1–O6)", fontweight="bold"); fig.colorbar(im2, ax=axes[1], fraction=0.035, pad=0.02)
    fig.suptitle("Stage 11.12C — IR Visibility & AOS Scene-Level Breakdown", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn = "05_ir_visibility_and_aos_scene_heatmaps.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: Pairwise Alignment (SAT vs Web) & Exp 10 Selective Activation Latency
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    splits = ["IR_val600", "AOS_1754", "POP_dev200"]
    x = np.arange(len(splits))
    for off, pl, col in [(-0.25, "ViT-S vs ViT-L SAT", "#7C3AED"), (0.0, "ViT-S vs ViT-L Web", "#64748B"), (0.25, "ViT-L SAT vs Web", "#059669")]:
        vals = [next(r["fg_dice"] for r in align_rows if r["split"] == sp and r["pair"] == pl) for sp in splits]
        axes[0].bar(x + off, vals, 0.24, label=pl, color=col)
    axes[0].set_xticks(x); axes[0].set_xticklabels(splits); axes[0].set_ylim(0, 1.05); axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Foreground Dice (P ≥ 0.30)"); axes[0].set_title("FP32 Prob-Map Foreground Agreement", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.0)

    sel_lbls = [f"{r['dataset'].split('_')[0]}\n{r['exp_id'].replace('_sel_act_', ' ')}" for r in sel_eff_rows]
    sx = np.arange(len(sel_lbls))
    axes[1].bar(sx - 0.19, [r["always_on_ms"] for r in sel_eff_rows], 0.36, label="Always-On ViT-S+L (ms)", color="#DC2626")
    axes[1].bar(sx + 0.19, [r["effective_ms"] for r in sel_eff_rows], 0.36, label="Exp 10 Selective (ms)", color="#2563EB")
    for i, r in enumerate(sel_eff_rows):
        axes[1].text(i + 0.19, r["effective_ms"] + 3, f"{r['activation_pct']:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#0F172A")
    axes[1].set_xticks(sx); axes[1].set_xticklabels(sel_lbls, fontsize=7.4); axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_ylabel("Effective Sequential Latency (ms/frame)"); axes[1].set_title("Exp 10 Selective Activation Compute Savings", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.2)
    fig.suptitle("Stage 11.12C — Cross-Backbone Complementarity & Selective Compute Pareto", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fn = "06_alignment_and_selective_activation_latency.png"
    fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 07: IR val600 Gallery (ViT-S | ViT-L SAT | ViT-L Web | Blend + Boxes)
    fig, axes = plt.subplots(len(ir_gal), 4, figsize=(14.4, 3.6 * len(ir_gal)))
    for ri, item in enumerate(ir_gal):
        axes[ri, 0].imshow(item["pv"], cmap="magma", vmin=0, vmax=1); axes[ri, 0].set_title(f"IR #{item['id']}: ViT-S", fontsize=8.8, fontweight="bold")
        axes[ri, 1].imshow(item["ps"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("ViT-L SAT-493M", fontsize=8.8, fontweight="bold")
        axes[ri, 2].imshow(item["pw"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("ViT-L Web Ctrl", fontsize=8.8, fontweight="bold")
        axes[ri, 3].imshow(item["img"], cmap="gray")
        _dbox(axes[ri, 3], item["gt"], "#22C55E", 1.8); _dbox(axes[ri, 3], item["v_b"], "#EF4444", 1.3); _dbox(axes[ri, 3], item["e_b"], "#FACC15", 1.6)
        axes[ri, 3].set_title(f"G=GT R=ViT-S({len(item['v_b'])}) Y=E7b({len(item['e_b'])})", fontsize=8.5, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12C — ForestPersonsIR val600: ViT-S vs SAT-493M vs Web Ctrl", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fn = "07_ir_val600_probmap_and_box_gallery.png"
    fig.savefig(fig_dir / fn, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 08: AOS Gallery (O1, O5, O6, F8)
    fig, axes = plt.subplots(len(aos_gal), 4, figsize=(14.4, 3.6 * len(aos_gal)))
    for ri, item in enumerate(aos_gal):
        axes[ri, 0].imshow(item["pv"], cmap="magma", vmin=0, vmax=1); axes[ri, 0].set_title(f"{item['scene']}: ViT-S", fontsize=8.8, fontweight="bold")
        axes[ri, 1].imshow(item["ps"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("ViT-L SAT-493M", fontsize=8.8, fontweight="bold")
        axes[ri, 2].imshow(item["pw"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("ViT-L Web Ctrl", fontsize=8.8, fontweight="bold")
        axes[ri, 3].imshow(item["img"], cmap="gray")
        _dbox(axes[ri, 3], item["gt"], "#22C55E", 1.5); _dbox(axes[ri, 3], item["v_b"], "#EF4444", 1.3); _dbox(axes[ri, 3], item["e_b"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT R=ViT-S({len(item['v_b'])}) Y=E8b({len(item['e_b'])})", fontsize=8.4, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12C — AOS Zenodo 4024677: ViT-S vs SAT-493M vs Web Ctrl Overlays", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_aos_probmap_and_ensemble_gallery.png"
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
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12c_vitl_sat_vits_ensemble.json")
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

    out_dir = art_root / "outputs/stage11_12c_vitl_sat_vits_ensemble"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12c"
    for d in (out_dir, cache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/9] Verifying 12 preserved workbooks, bibs (225/237), and 3 fixed checkpoints...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    ck = cfg["checkpoints"]
    vits_sha = sha256_file(art_root / ck["vits16_ckpt_rel"])
    sat_sha = sha256_file(art_root / ck["vitl_sat_ckpt_rel"])
    web_sha = sha256_file(art_root / ck["vitl_web_ckpt_rel"])
    assert vits_sha == ck["vits16_ckpt_sha256"], vits_sha
    assert sat_sha == ck["vitl_sat_ckpt_sha256"], sat_sha
    assert web_sha == ck["vitl_web_ckpt_sha256"], web_sha

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12c_vitl_sat_vits_ensemble",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12c",
            tags=("publication", "stage-11-12c", "vitl-sat493m", "vitl-web-ctrl", "vits16", "ensemble", "loso"),
        ),
        config={
            "stage": "11.12C",
            "device": str(device),
            "fp_budget": cfg["fusion_grids"]["fp_budget"],
            "bootstrap_resamples": cfg["statistics"]["bootstrap_resamples"],
            "seed": cfg["statistics"]["seed"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "vits16_norm": ck["vits16_norm"],
            "vitl_sat_norm": ck["vitl_sat_norm"],
            "vitl_web_norm": ck["vitl_web_norm"],
        },
        job_type="eval_ensemble",
    )

    try:
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
        from scripts.run_phase16c7_dino_unet_calibration import load_eval_gt_with_sequences
        from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec

        # 1. Load exact FP32 IR & AOS prob caches + reuse POP ViT-S + cache POP ViT-L SAT & Web
        print("[1/9] Loading exact FP32 prob maps for IR/AOS/POP-ViT-S; caching POP ViT-L SAT & Web...", flush=True)
        pc = cfg["prob_caches"]
        ir_cal_v = _load_ir_npz(art_root / pc["vits_ir_cal_rel"])
        ir_val_v = _load_ir_npz(art_root / pc["vits_ir_val_rel"])
        ir_cal_s = _load_ir_npz(art_root / pc["vitl_sat_ir_cal_rel"])
        ir_val_s = _load_ir_npz(art_root / pc["vitl_sat_ir_val_rel"])
        ir_cal_w = _load_ir_npz(art_root / pc["vitl_web_ir_cal_rel"])
        ir_val_w = _load_ir_npz(art_root / pc["vitl_web_ir_val_rel"])
        aos_v = _load_aos_npz_full(art_root / pc["vits_aos_rel"])
        aos_s = _load_aos_npz_full(art_root / pc["vitl_sat_aos_rel"])
        aos_w = _load_aos_npz_full(art_root / pc["vitl_web_aos_rel"])

        pop_cal = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_cal_split"])
        pop_dev = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_dev_split"])
        pop_cal_v_z = _load_pop_npz(art_root / pc["vits_pop_cal_rel"])
        pop_dev_v_z = _load_pop_npz(art_root / pc["vits_pop_dev_rel"])
        pop_cal_pv, ms_v_pc = pop_cal_v_z["probs"], pop_cal_v_z["ms_per_image"]
        pop_dev_pv, ms_v_pd = pop_dev_v_z["probs"], pop_dev_v_z["ms_per_image"]

        def _build_vitl(spec_key: str, ckpt_rel: str) -> Any:
            m, _ = build_dino_unet_from_spec(spec_key, local_files_only=args.local_files_only, verify_cache=False)
            pl = torch.load(art_root / ckpt_rel, map_location="cpu", weights_only=False)
            m.load_trainable_state_dict(pl["trainable_state"] if isinstance(pl, dict) and "trainable_state" in pl else pl)
            return m

        pop_cal_ps, ms_s_pc = _infer_pop_probs_cached("vitl_sat", lambda: _build_vitl("vitl16_sat493m", ck["vitl_sat_ckpt_rel"]), pop_cal["imgs"], pop_cal["keys"], pop_cal["sizes"], device, cache_dir / "vitl_sat_pop_cal200_fp32.npz", batch_size=8)
        pop_dev_ps, ms_s_pd = _infer_pop_probs_cached("vitl_sat", lambda: _build_vitl("vitl16_sat493m", ck["vitl_sat_ckpt_rel"]), pop_dev["imgs"], pop_dev["keys"], pop_dev["sizes"], device, cache_dir / "vitl_sat_pop_dev200_fp32.npz", batch_size=8)
        pop_cal_pw, ms_w_pc = _infer_pop_probs_cached("vitl_web", lambda: _build_vitl("vitl16_lvd1689m", ck["vitl_web_ckpt_rel"]), pop_cal["imgs"], pop_cal["keys"], pop_cal["sizes"], device, cache_dir / "vitl_web_pop_cal200_fp32.npz", batch_size=8)
        pop_dev_pw, ms_w_pd = _infer_pop_probs_cached("vitl_web", lambda: _build_vitl("vitl16_lvd1689m", ck["vitl_web_ckpt_rel"]), pop_dev["imgs"], pop_dev["keys"], pop_dev["sizes"], device, cache_dir / "vitl_web_pop_dev200_fp32.npz", batch_size=8)

        # 2. Strict spatial alignment & pairwise complementarity audit (all 3 pairs x 5 splits)
        print("[2/9] Verifying exact FP32 spatial alignment across 3 model pairs × 5 splits...", flush=True)
        align_rows: list[dict[str, Any]] = []
        for sp, pa, ka, sa, pb, kb, sb, pc_, kc, sc in [
            ("IR_cal100", ir_cal_v["probs"], ir_cal_v["keys"], ir_cal_v["sizes"], ir_cal_s["probs"], ir_cal_s["keys"], ir_cal_s["sizes"], ir_cal_w["probs"], ir_cal_w["keys"], ir_cal_w["sizes"]),
            ("IR_val600", ir_val_v["probs"], ir_val_v["keys"], ir_val_v["sizes"], ir_val_s["probs"], ir_val_s["keys"], ir_val_s["sizes"], ir_val_w["probs"], ir_val_w["keys"], ir_val_w["sizes"]),
            ("AOS_1754", aos_v["probs"], aos_v["keys"], None, aos_s["probs"], aos_s["keys"], None, aos_w["probs"], aos_w["keys"], None),
            ("POP_cal200", pop_cal_pv, pop_cal["keys"], pop_cal["sizes"], pop_cal_ps, pop_cal["keys"], pop_cal["sizes"], pop_cal_pw, pop_cal["keys"], pop_cal["sizes"]),
            ("POP_dev200", pop_dev_pv, pop_dev["keys"], pop_dev["sizes"], pop_dev_ps, pop_dev["keys"], pop_dev["sizes"], pop_dev_pw, pop_dev["keys"], pop_dev["sizes"]),
        ]:
            align_rows.append(verify_pair_alignment_record("ViT-S vs ViT-L SAT", sp, pa, ka, pb, kb, sizes_a=sa, sizes_b=sb))
            align_rows.append(verify_pair_alignment_record("ViT-S vs ViT-L Web", sp, pa, ka, pc_, kc, sizes_a=sa, sizes_b=sc))
            align_rows.append(verify_pair_alignment_record("ViT-L SAT vs Web", sp, pb, kb, pc_, kc, sizes_a=sb, sizes_b=sc))
        for ar in align_rows:
            if ar["split"] in ("IR_val600", "AOS_1754", "POP_dev200"):
                print(f"  [ALIGN OK] {ar['split']:10s} | {ar['pair']:18s} | r={ar['pixel_pearson_r']:.4f} fg_dice={ar['fg_dice']:.4f}", flush=True)

        # 3. ForestPersonsIR val600 (NOTE: split names are "calibration" and "val")
        print("[3/9] Running Experiments 1-7 & 10 SelAct on ForestPersonsIR val600...", flush=True)
        ir_root = art_root / cfg["datasets"]["ir_dataset_rel"]
        cal_iids, cal_gt_i, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_iids, val_gt_i, _, val_seq_i = load_eval_gt_with_sequences(ir_root, "val")
        ir_cal_ids = [str(x) for x in cal_iids]
        ir_val_ids = [str(x) for x in val_iids]
        ir_cal_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in cal_gt_i.items()}
        ir_val_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in val_gt_i.items()}
        ir_val_seq = {str(k): str(v) for k, v in val_seq_i.items()}

        ir_cal_pv_d = {k: ir_cal_v["probs"][i] for i, k in enumerate(ir_cal_v["keys"])}
        ir_cal_ps_d = {k: ir_cal_s["probs"][i] for i, k in enumerate(ir_cal_s["keys"])}
        ir_cal_pw_d = {k: ir_cal_w["probs"][i] for i, k in enumerate(ir_cal_w["keys"])}
        ir_val_pv_d = {k: ir_val_v["probs"][i] for i, k in enumerate(ir_val_v["keys"])}
        ir_val_ps_d = {k: ir_val_s["probs"][i] for i, k in enumerate(ir_val_s["keys"])}
        ir_val_pw_d = {k: ir_val_w["probs"][i] for i, k in enumerate(ir_val_w["keys"])}
        ir_cal_sz = dict(zip(ir_cal_v["keys"], ir_cal_v["sizes"]))
        ir_val_sz = dict(zip(ir_val_v["keys"], ir_val_v["sizes"]))

        ir_rows, ir_ev_map, ir_decomp, ir_sel_eff = _run_single_frame_ensemble_suite(
            "ForestPersonsIR_val600",
            cal_ids=ir_cal_ids, cal_gt=ir_cal_gt, cal_pv=ir_cal_pv_d, cal_ps=ir_cal_ps_d, cal_pw=ir_cal_pw_d, cal_sizes=ir_cal_sz,
            eval_ids=ir_val_ids, eval_gt=ir_val_gt, eval_pv=ir_val_pv_d, eval_ps=ir_val_ps_d, eval_pw=ir_val_pw_d, eval_sizes=ir_val_sz,
            eval_groups=ir_val_seq, cfg=cfg, ms_vits=23.64, ms_sat=108.60, ms_web=109.00, use_fixed_a64_thr=True,
        )
        assert abs(ir_ev_map["E1_vits_only"]["R50"] - 0.9550) < 0.002, ir_ev_map["E1_vits_only"]
        assert abs(ir_ev_map["E1_vits_only"]["AP75"] - 0.7938) < 0.005, ir_ev_map["E1_vits_only"]
        assert abs(ir_ev_map["E1_vitl_sat_only"]["R50"] - 0.9733) < 0.002, ir_ev_map["E1_vitl_sat_only"]
        assert abs(ir_ev_map["E1_vitl_sat_only"]["AP75"] - 0.8195) < 0.005, ir_ev_map["E1_vitl_sat_only"]
        assert abs(ir_ev_map["E1_vitl_web_only"]["R50"] - 0.9300) < 0.002, ir_ev_map["E1_vitl_web_only"]
        assert abs(ir_ev_map["E1_vitl_web_only"]["AP75"] - 0.7776) < 0.005, ir_ev_map["E1_vitl_web_only"]
        print(f"  [IR VERIFIED] ViT-S={ir_ev_map['E1_vits_only']['R50']:.4f}/{ir_ev_map['E1_vits_only']['AP75']:.4f} | SAT={ir_ev_map['E1_vitl_sat_only']['R50']:.4f}/{ir_ev_map['E1_vitl_sat_only']['AP75']:.4f} | Web={ir_ev_map['E1_vitl_web_only']['R50']:.4f}/{ir_ev_map['E1_vitl_web_only']['AP75']:.4f}", flush=True)

        ir_vis_rows: list[dict[str, Any]] = []
        for r in ir_rows:
            eid = r["exp_id"]
            ev = ir_ev_map[eid]
            ir_vis_rows.append({"exp_id": eid, "short_label": r["short_label"], "breakdown_type": "visibility", **ev["vis_recalls"]})
            for sk, sv in ev["group_stats"].items():
                ir_vis_rows.append({"exp_id": eid, "short_label": r["short_label"], "breakdown_type": f"seq_{sk}", "R_seq": sv["R"], "FP_img": sv["FP_img"], "n_img": sv["n_img"], "n_gt": sv["n_gt"]})

        # 4. Authorized POP dev200 (ZS a64 & cal200 recalibrated)
        print("[4/9] Running Experiments 1-7 & 10 SelAct on POP dev200 (ZS a64 & cal200 recal)...", flush=True)
        pop_cal_pv_d = {k: pop_cal_pv[i] for i, k in enumerate(pop_cal["keys"])}
        pop_cal_ps_d = {k: pop_cal_ps[i] for i, k in enumerate(pop_cal["keys"])}
        pop_cal_pw_d = {k: pop_cal_pw[i] for i, k in enumerate(pop_cal["keys"])}
        pop_dev_pv_d = {k: pop_dev_pv[i] for i, k in enumerate(pop_dev["keys"])}
        pop_dev_ps_d = {k: pop_dev_ps[i] for i, k in enumerate(pop_dev["keys"])}
        pop_dev_pw_d = {k: pop_dev_pw[i] for i, k in enumerate(pop_dev["keys"])}
        pop_cal_sz = dict(zip(pop_cal["keys"], pop_cal["sizes"]))
        pop_dev_sz = dict(zip(pop_dev["keys"], pop_dev["sizes"]))

        pop_zs_rows, pop_zs_map, pop_zs_decomp, pop_zs_sel = _run_single_frame_ensemble_suite(
            "POP_dev200_ZS_a64",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_pv=pop_cal_pv_d, cal_ps=pop_cal_ps_d, cal_pw=pop_cal_pw_d, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_pv=pop_dev_pv_d, eval_ps=pop_dev_ps_d, eval_pw=pop_dev_pw_d, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, ms_vits=ms_v_pd, ms_sat=ms_s_pd, ms_web=ms_w_pd, use_fixed_a64_thr=True,
        )
        assert abs(pop_zs_map["E1_vits_only"]["R50"] - 0.1587) < 0.005, pop_zs_map["E1_vits_only"]
        assert abs(pop_zs_map["E1_vitl_sat_only"]["R50"] - 0.1568) < 0.005, pop_zs_map["E1_vitl_sat_only"]
        assert abs(pop_zs_map["E1_vitl_web_only"]["R50"] - 0.1365) < 0.005, pop_zs_map["E1_vitl_web_only"]
        print(f"  [POP VERIFIED] ViT-S={pop_zs_map['E1_vits_only']['R50']:.4f}/{pop_zs_map['E1_vits_only']['FP50_img']:.3f} | SAT={pop_zs_map['E1_vitl_sat_only']['R50']:.4f}/{pop_zs_map['E1_vitl_sat_only']['FP50_img']:.3f} | Web={pop_zs_map['E1_vitl_web_only']['R50']:.4f}/{pop_zs_map['E1_vitl_web_only']['FP50_img']:.3f}", flush=True)

        pop_rc_rows, pop_rc_map, pop_rc_decomp, _ = _run_single_frame_ensemble_suite(
            "POP_dev200_Recal_cal200",
            cal_ids=pop_cal["keys"], cal_gt=pop_cal["gt_by_id"], cal_pv=pop_cal_pv_d, cal_ps=pop_cal_ps_d, cal_pw=pop_cal_pw_d, cal_sizes=pop_cal_sz,
            eval_ids=pop_dev["keys"], eval_gt=pop_dev["gt_by_id"], eval_pv=pop_dev_pv_d, eval_ps=pop_dev_ps_d, eval_pw=pop_dev_pw_d, eval_sizes=pop_dev_sz,
            eval_groups=pop_dev["flight_by_id"], cfg=cfg, ms_vits=ms_v_pd, ms_sat=ms_s_pd, ms_web=ms_w_pd, use_fixed_a64_thr=False,
        )

        # 5. Real AOS Zenodo 4024677 (40 non-TEST vps, 6-fold LOSO, Orders E8 & E9 + Exp 10 SelAct!)
        print("[5/9] Running Experiments 1-10 on AOS Zenodo 4024677 (40 non-TEST vps, 6-fold LOSO)...", flush=True)
        vp_list, th_frame_u8, K = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12c_split_allowed(str(v["split"]), str(v["scene"]))

        src_pv_map: dict[str, np.ndarray] = {}
        src_ps_map: dict[str, np.ndarray] = {}
        src_pw_map: dict[str, np.ndarray] = {}
        for i, k in enumerate(aos_v["keys"]):
            if k.startswith("src::"):
                fk = k[len("src::"):]
                src_pv_map[fk] = aos_v["probs"][i]
                src_ps_map[fk] = aos_s["probs"][i]
                src_pw_map[fk] = aos_w["probs"][i]
        aos_src_sz = {fk: (512, 512) for fk in src_pv_map}
        src_dv = extract_dets_from_prob_dict(src_pv_map, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_ds = extract_dets_from_prob_dict(src_ps_map, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
        src_dw = extract_dets_from_prob_dict(src_pw_map, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")

        mv_v = _build_mv_from_src_dets(vp_list, K, src_dv, conf_floor=0.50, rescue_thr=0.995)
        mv_s = _build_mv_from_src_dets(vp_list, K, src_ds, conf_floor=0.50, rescue_thr=0.995)
        mv_w = _build_mv_from_src_dets(vp_list, K, src_dw, conf_floor=0.50, rescue_thr=0.995)
        mv_vd = {k: _preds_to_dicts(v) for k, v in mv_v.items()}
        mv_sd = {k: _preds_to_dicts(v) for k, v in mv_s.items()}
        mv_wd = {k: _preds_to_dicts(v) for k, v in mv_w.items()}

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

        def _reg_aos(eid: str, lbl: str, order: str, pair_type: str, preds_map: Mapping[str, Sequence[EvaluationPrediction]]) -> dict[str, Any]:
            ev = evaluate_40vp_dual_loso(vp_list, preds_map, baseline_op_preds=ev_A["op_preds"], fp_budget=0.425)
            aos_ev_map[eid] = ev
            aos_rows.append({
                "exp_id": eid, "short_label": lbl, "order": order, "pair_type": pair_type,
                "LOSO_R25_micro": ev["LOSO_R25_micro"], "LOSO_R25_macro": ev["LOSO_R25_macro"],
                "LOSO_R50": ev["LOSO_R50"], "LOSO_P25_micro": ev["LOSO_P25_micro"], "LOSO_F1_25": ev["LOSO_F1_25"],
                "LOSO_FP25": ev["LOSO_FP25"], "fp_budget_ok": ev["fp_budget_ok"],
                "empty_FP": ev["empty_FP"], "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"],
                "FROC25_0425": ev["FROC25_0425"], "FROC50_0425": ev["FROC50_0425"],
                "AP": ev["AP"], "AP25": ev["AP25"], "AP50": ev["AP50"], "AP75": ev["AP75"],
                "mean_matched_iou25": ev["mean_matched_iou25"], "ctr_err_px": ev["ctr_err_px"],
            })
            aos_decomp.append({"system_id": eid, "short_label": lbl, "pair_type": pair_type, **ev["decomp"]})
            for sc in POS_SCENES:
                aos_scene_rows.append({"exp_id": eid, "short_label": lbl, "scene": sc, **ev["per_scene"][sc]})
            return ev

        # Exp 1: Single-model baselines (all a64)
        _reg_aos("E1_vits_only", "E1: ViT-S MR-25 (Frozen)", "single_mv", "single_vits", mv_v)
        _reg_aos("E1_vitl_sat_only", "E1: ViT-L SAT MR-25 (a64)", "single_mv", "single_sat", mv_s)
        _reg_aos("E1_vitl_web_only", "E1: ViT-L Web MR-25 Ctrl", "single_mv", "single_web_ctrl", mv_w)

        # Exp 8 (Order 1: Per-view fusion -> Canonical MR-25)
        for eid, lbl, pt, src_p2, pmode, pw in [
            ("E8a_pv_prob_w_sat_mv", "E8a [F→MV]: Prob SAT (0.65/0.35)", "vits_sat", src_ps_map, "weighted", 0.65),
            ("E8a_ctrl_pv_prob_w_web_mv", "E8aC [F→MV]: Prob Web (0.65/0.35)", "vits_web_ctrl", src_pw_map, "weighted", 0.65),
            ("E8b_pv_prob50_sat_mv", "E8b [F→MV]: Prob SAT (50/50)", "vits_sat", src_ps_map, "weighted", 0.50),
            ("E8b_ctrl_pv_prob50_web_mv", "E8bC [F→MV]: Prob Web (50/50)", "vits_web_ctrl", src_pw_map, "weighted", 0.50),
            ("E8c_pv_prob_max_sat_mv", "E8c [F→MV]: Prob SAT (Max)", "vits_sat", src_ps_map, "max", 0.50),
        ]:
            pmaps = {fk: blend_prob_maps_fp32(src_pv_map[fk], src_p2[fk], mode=pmode, w_vits=pw) for fk in src_pv_map}
            dets = extract_dets_from_prob_dict(pmaps, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", pt, _build_mv_from_src_dets(vp_list, K, dets, conf_floor=0.50, rescue_thr=0.995))

        for eid, lbl, pt, src_d2, meth, kw, cf in [
            ("E8d_pv_wbf_sat_mv", "E8d [F→MV]: PV-WBF SAT", "vits_sat", src_ds, "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}, 0.40),
            ("E8d_ctrl_pv_wbf_web_mv", "E8dC [F→MV]: PV-WBF Web", "vits_web_ctrl", src_dw, "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}, 0.40),
            ("E8e_pv_rescue_sat_mv", "E8e [F→MV]: PV-Rescue SAT", "vits_sat", src_ds, "vits_primary_rescue", {"rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
            ("E8f_pv_loc_refine_sat_mv", "E8f [F→MV]: PV-LocRef SAT", "vits_sat", src_ds, "loc_refine", {"loc_w_vits": 0.55, "iou_match": 0.25, "center_tol_px": 18.0}, 0.50),
        ]:
            dets = {fk: fuse_thermal_pair_frame(src_dv[fk], src_d2[fk], method=meth, **kw) for fk in src_dv}
            _reg_aos(eid, lbl, "Order1_Fuse_then_MV", pt, _build_mv_from_src_dets(vp_list, K, dets, conf_floor=cf, rescue_thr=0.995))

        # Exp 9 (Order 2: Independent MR-25 -> Post-MV fusion)
        for eid, lbl, pt, mv_d2, meth, kw in [
            ("E9a_mv_union_sat", "E9a [MV→F]: Union SAT", "vits_sat", mv_sd, "nms_union", {"nms_iou": 0.50}),
            ("E9b_mv_union_web", "E9b [MV→F]: Union Web (Ctrl)", "vits_web_ctrl", mv_wd, "nms_union", {"nms_iou": 0.50}),
            ("E9c_mv_wbf_sat", "E9c [MV→F]: WBF SAT (0.60)", "vits_sat", mv_sd, "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E9c_ctrl_mv_wbf_web", "E9cC [MV→F]: WBF Web (0.60)", "vits_web_ctrl", mv_wd, "wbf", {"w_vits": 0.60, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E9d_mv_rescue_sat", "E9d [MV→F]: Rescue SAT", "vits_sat", mv_sd, "vits_primary_rescue", {"rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E9d_ctrl_mv_rescue_web", "E9dC [MV→F]: Rescue Web", "vits_web_ctrl", mv_wd, "vits_primary_rescue", {"rescue_floor": 0.99, "iou_match": 0.25, "center_tol_px": 18.0}),
            ("E9e_mv_loc_refine_sat", "E9e [MV→F]: LocRef SAT", "vits_sat", mv_sd, "loc_refine", {"loc_w_vits": 0.55, "iou_match": 0.25, "center_tol_px": 18.0}),
        ]:
            pm = {str(v["vp_id"]): _dicts_to_preds(str(v["vp_id"]), fuse_thermal_pair_frame(mv_vd[str(v["vp_id"])], mv_d2[str(v["vp_id"])], method=meth, **kw)) for v in vp_list}
            _reg_aos(eid, lbl, "Order2_MV_then_Fuse", pt, pm)

        # Exp 10: Per-view selective activation -> Canonical MR-25
        aos_sel_eff: list[dict[str, Any]] = []
        for eid, lbl, pt, src_p2, src_d2, ms_l in [
            ("E10a_aos_sel_act_sat", "E10a: SelAct SAT→MV", "vits_sat", src_ps_map, src_ds, float(aos_s["ms_per_image"])),
            ("E10b_aos_sel_act_web", "E10b: SelAct Web→MV (Ctrl)", "vits_web_ctrl", src_pw_map, src_dw, float(aos_w["ms_per_image"])),
        ]:
            dets_sel: dict[str, list[dict[str, Any]]] = {}
            reasons = Counter()
            n_act = 0
            for fk in src_dv:
                d_out, act, rsn = fuse_selective_activation_frame(
                    src_pv_map[fk], src_p2[fk], src_dv[fk], src_d2[fk],
                    mode="vits_primary_rescue", protect_thr=0.995, rescue_floor=0.99,
                    empty_prob_trigger=float(cfg["fusion_grids"]["empty_prob_trigger"]),
                    orig_size=(512, 512),
                )
                dets_sel[fk] = d_out
                n_act += int(act)
                reasons[rsn] += 1
            ar = n_act / max(len(src_dv), 1)
            lat = compute_effective_latency(float(aos_v["ms_per_image"]), ms_l, ar)
            ev_s = _reg_aos(eid, f"{lbl} ({ar*100:.0f}%)", "Order1_SelAct_MV", pt, _build_mv_from_src_dets(vp_list, K, dets_sel, conf_floor=0.50, rescue_thr=0.995))
            aos_sel_eff.append({
                "dataset": "AOS_40vp_src_views", "exp_id": eid, "pair_type": pt, "protect_thr": 0.995,
                "n_total_frames": len(src_dv), "n_activated": n_act,
                "activation_pct": round(ar * 100.0, 2),
                "skip_high_conf": reasons["vits_high_conf_skip"],
                "act_borderline": reasons["borderline_det"],
                "act_empty_sig": reasons["empty_with_signal"],
                "act_empty_nosig": reasons["empty_no_signal"],
                **lat,
                "R50": ev_s["LOSO_R25_micro"], "FP50_img": ev_s["LOSO_FP25"], "AP75": ev_s["AP50"],
            })

        all_sel_eff = ir_sel_eff + pop_zs_sel + aos_sel_eff

        # 6. Paired statistics (B=5,000 + exact sign-flip + Holm-Bonferroni)
        print("[6/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        n_boot = int(cfg["statistics"]["bootstrap_resamples"])
        seed = int(cfg["statistics"]["seed"])
        ir_stats = compute_image_level_holm_contrasts(
            ir_ev_map,
            [
                ("IR_val600_vs_ViTS", "SAT - ViT-S", "E1_vitl_sat_only", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "Web - ViT-S", "E1_vitl_web_only", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "E4a WBF SAT - ViT-S", "E4a_wbf_vits_sat", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "E5a Rescue SAT - ViT-S", "E5a_rescue_sat", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "E7b Prob50 SAT - ViT-S", "E7b_prob_equal50_sat", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "E7c ProbMax SAT - ViT-S", "E7c_prob_max_sat", "E1_vits_only"),
                ("IR_val600_vs_ViTS", "E10a SelAct SAT - ViT-S", "E10a_sel_act_sat", "E1_vits_only"),
                ("IR_SAT_vs_Web_Ctrl", "E1 SAT - Web", "E1_vitl_sat_only", "E1_vitl_web_only"),
                ("IR_SAT_vs_Web_Ctrl", "E2-E3 Union SAT-Web", "E2_union_vits_sat", "E3_union_vits_web"),
                ("IR_SAT_vs_Web_Ctrl", "E4a-E4b WBF SAT-Web", "E4a_wbf_vits_sat", "E4b_wbf_vits_web"),
                ("IR_SAT_vs_Web_Ctrl", "E5a-E5b Rescue SAT-Web", "E5a_rescue_sat", "E5b_rescue_web"),
                ("IR_SAT_vs_Web_Ctrl", "E7b-E7d Prob50 SAT-Web", "E7b_prob_equal50_sat", "E7d_prob_equal50_web"),
                ("IR_SAT_vs_Web_Ctrl", "E10a-E10b SelAct SAT-Web", "E10a_sel_act_sat", "E10b_sel_act_web"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        pop_stats = compute_image_level_holm_contrasts(
            pop_zs_map,
            [
                ("POP_ZS_vs_ViTS", "SAT - ViT-S", "E1_vitl_sat_only", "E1_vits_only"),
                ("POP_ZS_vs_ViTS", "Web - ViT-S", "E1_vitl_web_only", "E1_vits_only"),
                ("POP_ZS_vs_ViTS", "E7b Prob50 SAT - ViT-S", "E7b_prob_equal50_sat", "E1_vits_only"),
                ("POP_ZS_vs_ViTS", "E7d Prob50 Web - ViT-S", "E7d_prob_equal50_web", "E1_vits_only"),
                ("POP_SAT_vs_Web_Ctrl", "E7b-E7d Prob50 SAT-Web", "E7b_prob_equal50_sat", "E7d_prob_equal50_web"),
                ("POP_SAT_vs_Web_Ctrl", "E4a-E4b WBF SAT-Web", "E4a_wbf_vits_sat", "E4b_wbf_vits_web"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        aos_stats = compute_stage11_12a_holm_contrasts(
            aos_ev_map,
            [
                ("AOS_vs_ViTS", "SAT - ViT-S", "E1_vitl_sat_only", "E1_vits_only"),
                ("AOS_vs_ViTS", "Web - ViT-S", "E1_vitl_web_only", "E1_vits_only"),
                ("AOS_vs_ViTS", "E8b Prob50 SAT - ViT-S", "E8b_pv_prob50_sat_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E8d PV-WBF SAT - ViT-S", "E8d_pv_wbf_sat_mv", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9c MV-WBF SAT - ViT-S", "E9c_mv_wbf_sat", "E1_vits_only"),
                ("AOS_vs_ViTS", "E9d MV-Rescue SAT - ViT-S", "E9d_mv_rescue_sat", "E1_vits_only"),
                ("AOS_vs_ViTS", "E10a SelAct SAT - ViT-S", "E10a_aos_sel_act_sat", "E1_vits_only"),
                ("AOS_SAT_vs_Web_Ctrl", "E8b SAT-Web Prob50", "E8b_pv_prob50_sat_mv", "E8b_ctrl_pv_prob50_web_mv"),
                ("AOS_SAT_vs_Web_Ctrl", "E8d SAT-Web PV-WBF", "E8d_pv_wbf_sat_mv", "E8d_ctrl_pv_wbf_web_mv"),
                ("AOS_SAT_vs_Web_Ctrl", "E9a-E9b SAT-Web Union", "E9a_mv_union_sat", "E9b_mv_union_web"),
                ("AOS_SAT_vs_Web_Ctrl", "E9c SAT-Web MV-WBF", "E9c_mv_wbf_sat", "E9c_ctrl_mv_wbf_web"),
                ("AOS_SAT_vs_Web_Ctrl", "E10a-E10b SelAct SAT-Web", "E10a_aos_sel_act_sat", "E10b_aos_sel_act_web"),
                ("AOS_order", "E8d PV-WBF - E9c MV-WBF", "E8d_pv_wbf_sat_mv", "E9c_mv_wbf_sat"),
            ],
            n_resamples=n_boot, seed=seed,
        )
        all_stats = ir_stats + pop_stats + aos_stats

        # 7. Export CSVs, 8 PNGs, and 111-sheet cumulative workbook
        print("[7/9] Exporting 9 CSVs, 8 PNG figures, and 111-sheet cumulative workbook...", flush=True)
        _write_csv(doc_dir / "checkpoint_and_alignment_audit.csv", align_rows)
        _write_csv(doc_dir / "ir_val600_experiments_1_to_10.csv", ir_rows)
        _write_csv(doc_dir / "ir_val600_visibility_and_sequence.csv", ir_vis_rows)
        _write_csv(doc_dir / "aos_40vp_experiments_1_to_10.csv", aos_rows)
        _write_csv(doc_dir / "aos_40vp_per_scene_and_order.csv", aos_scene_rows)
        _write_csv(doc_dir / "pop_dev200_experiments_1_to_10.csv", pop_zs_rows + pop_rc_rows)
        _write_csv(doc_dir / "fp_suppression_and_loc_decomposition.csv", ir_decomp + aos_decomp + pop_zs_decomp)
        _write_csv(doc_dir / "selective_activation_efficiency.csv", all_sel_eff)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", all_stats)

        ir_gal = []
        for idx in (5, 120, 340):
            k = ir_val_v["keys"][idx]
            fn = ir_val_v["file_names"][idx]
            with Image.open(ir_root / "images" / fn) as im:
                g_im = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            ir_gal.append({
                "id": k, "img": g_im, "pv": ir_val_pv_d[k], "ps": ir_val_ps_d[k], "pw": ir_val_pw_d[k],
                "gt": [g.box for g in ir_val_gt[k]],
                "v_b": [d["box"] for d in ir_ev_map["E1_vits_only"]["op_preds"][k]],
                "e_b": [d["box"] for d in ir_ev_map["E7b_prob_equal50_sat"]["op_preds"][k]],
            })
        aos_gal = []
        for sc in ("O1", "O5", "O6", "F8"):
            v = next(x for x in vp_list if x["scene"] == sc)
            fk = str(v["ref_fkey"])
            vid = str(v["vp_id"])
            aos_gal.append({
                "scene": sc, "img": th_frame_u8[fk], "pv": src_pv_map[fk], "ps": src_ps_map[fk], "pw": src_pw_map[fk],
                "gt": [g.box for g in v["gts"]],
                "v_b": [d["box"] for d in aos_ev_map["E1_vits_only"]["op_preds"][vid]],
                "e_b": [d["box"] for d in aos_ev_map["E8b_pv_prob50_sat_mv"]["op_preds"][vid]],
            })

        fig_names = _generate_8_figures(
            fig_dir,
            ir_rows=ir_rows, aos_rows=aos_rows, pop_zs_rows=pop_zs_rows, pop_rc_rows=pop_rc_rows,
            align_rows=align_rows, sel_eff_rows=all_sel_eff, ir_vis_rows=ir_vis_rows,
            aos_scene_rows=aos_scene_rows, ir_gal=ir_gal, aos_gal=aos_gal,
        )

        wb_in = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12B.xlsx"
        wb_out = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12C.xlsx"
        n_sheets, wb_sha = _build_cumulative_workbook(
            wb_in, wb_out,
            [
                ("S11_12C_Align_Audit", align_rows),
                ("S11_12C_IR_val600", ir_rows),
                ("S11_12C_IR_VisSeq", ir_vis_rows),
                ("S11_12C_AOS_40vp", aos_rows),
                ("S11_12C_AOS_PerScene", aos_scene_rows),
                ("S11_12C_POP_dev200", pop_zs_rows + pop_rc_rows),
                ("S11_12C_SelAct_Eff", all_sel_eff),
                ("S11_12C_FP_Decomp", ir_decomp + aos_decomp + pop_zs_decomp),
                ("S11_12C_Bootstrap_Holm", all_stats),
            ],
        )
        assert _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"]) == wb_shas

        print("\n=== STAGE 11.12C HEADLINE: IR val600 ===")
        for r in ir_rows:
            print(f"  {r['short_label']:36s} | R50={r['R50']:.4f} AP50={r['AP50']:.4f} AP75={r['AP75']:.4f} F1={r['F1_50']:.4f} FP50={r['FP50_img']:.4f}")
        print("\n=== STAGE 11.12C HEADLINE: AOS 40-vp ===")
        for r in aos_rows:
            print(f"  {r['short_label']:36s} | R25m={r['LOSO_R25_micro']:.4f} R25M={r['LOSO_R25_macro']:.4f} AP50={r['AP50']:.4f} FROC25={r['FROC25_0425']:.4f} FP25={r['LOSO_FP25']:.4f} emp={r['empty_FP']:.4f}")
        print("\n=== STAGE 11.12C SELECTIVE ACTIVATION ===")
        for r in all_sel_eff:
            print(f"  {r['dataset']:22s} | {r['exp_id']:22s} | act={r['activation_pct']:5.1f}% | eff={r['effective_ms']:6.1f} vs {r['always_on_ms']:6.1f} ms ({r['speedup_vs_always_on']:.2f}x)")

        # 8. Log online W&B aggregate metrics, tables, and native bar charts
        print("[8/9] Logging online W&B aggregate metrics, tables, and native charts...", flush=True)
        wb_run_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_run_id is not None:
            agg = {
                "stage11_12c/ir_vits_R50": ir_ev_map["E1_vits_only"]["R50"],
                "stage11_12c/ir_sat_R50": ir_ev_map["E1_vitl_sat_only"]["R50"],
                "stage11_12c/ir_web_R50": ir_ev_map["E1_vitl_web_only"]["R50"],
                "stage11_12c/ir_E7b_prob50_sat_R50": ir_ev_map["E7b_prob_equal50_sat"]["R50"],
                "stage11_12c/ir_E7b_prob50_sat_AP75": ir_ev_map["E7b_prob_equal50_sat"]["AP75"],
                "stage11_12c/ir_E7b_prob50_sat_FP50": ir_ev_map["E7b_prob_equal50_sat"]["FP50_img"],
                "stage11_12c/aos_vits_R25_micro": ev_A["LOSO_R25_micro"],
                "stage11_12c/aos_vits_R25_macro": ev_A["LOSO_R25_macro"],
                "stage11_12c/aos_E8b_prob50_sat_R25_micro": aos_ev_map["E8b_pv_prob50_sat_mv"]["LOSO_R25_micro"],
                "stage11_12c/aos_E8b_prob50_sat_AP50": aos_ev_map["E8b_pv_prob50_sat_mv"]["AP50"],
                "stage11_12c/aos_E8b_prob50_sat_FP25": aos_ev_map["E8b_pv_prob50_sat_mv"]["LOSO_FP25"],
                "stage11_12c/pop_ms_sat_img": round(ms_s_pd, 2),
                "stage11_12c/pop_ms_web_img": round(ms_w_pd, 2),
                "stage11_12c/n_stat_tests": len(all_stats),
                "stage11_12c/n_holm_sig_05": sum(1 for r in all_stats if r.get("sig_holm_05")),
                "stage11_12c/workbook_sheets": n_sheets,
                "stage11_12c/elapsed_seconds": round(time.perf_counter() - t0, 2),
                "stage11_12c/rss_mib": _rss_mib(),
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            tracker.log_table("stage11_12c_ir_val600", columns=list(ir_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in ir_rows[0].keys()] for r in ir_rows])
            tracker.log_table("stage11_12c_aos_40vp", columns=list(aos_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in aos_rows[0].keys()] for r in aos_rows])
            tracker.log_table("stage11_12c_pop_dev200", columns=list(pop_zs_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in pop_zs_rows[0].keys()] for r in pop_zs_rows + pop_rc_rows])
            tracker.log_table("stage11_12c_selective_activation", columns=list(all_sel_eff[0].keys()), rows=[[None if r[k] == "" else r[k] for k in all_sel_eff[0].keys()] for r in all_sel_eff])
            tracker.log_table("stage11_12c_paired_bootstrap_holm", columns=list(all_stats[0].keys()), rows=[[None if r[k] == "" else r[k] for k in all_stats[0].keys()] for r in all_stats])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    t_ir = tracker._wandb.Table(columns=["Exp", "R50", "AP75", "FP50"], data=[[r["short_label"], r["R50"], r["AP75"], r["FP50_img"]] for r in ir_rows])
                    t_ao = tracker._wandb.Table(columns=["Exp", "R25_micro", "AP50", "FP25"], data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"], r["LOSO_FP25"]] for r in aos_rows])
                    tracker._run.log({
                        "stage11_12c/bar_IR_AP75": tracker._wandb.plot.bar(t_ir, "Exp", "AP75", title="Stage 11.12C: IR val600 AP75 (SAT vs Web)"),
                        "stage11_12c/bar_AOS_R25_micro": tracker._wandb.plot.bar(t_ao, "Exp", "R25_micro", title="Stage 11.12C: AOS LOSO R25 (micro)"),
                    })
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12C",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "device": str(device),
            "elapsed_seconds": elapsed,
            "rss_mib": _rss_mib(),
            "frozen_winner": cfg["frozen_winner"],
            "frozen_winner_changed": False,
            "protected_test_accessed": False,
            "airesq_zip_reopened": False,
            "checkpoints_sha256": {"vits16_16c7": vits_sha, "vitl16_sat_11_2": sat_sha, "vitl16_web_11_3": web_sha},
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
        (doc_dir / "stage_11_12c_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12C complete in {elapsed:.1f}s | workbook={wb_out.name} ({n_sheets} sheets) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
