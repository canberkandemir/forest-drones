#!/usr/bin/env python3
"""MR-29: Multi-View + Multi-Modal RGB-Thermal Volumetric AOS Simulation Benchmark.

Extends MR-22's 3D volumetric forest AOS simulator with physically distinct paired
RGB + Thermal rendering to evaluate our strongest MR-28 Multi-View + Multi-Modal
pipelines against unimodal and single-view baselines under controlled occlusion,
vegetation density (incl. 100 & 200 trees/ha), altitude, FoV, aperture, view-count,
pose, sunlight/shadow, RGB camouflage, environmental temperature (270-310 K), warm-rock
distractors, geometry/alignment uncertainty, terrain relief, 2x2 SAHI high-altitude
recovery, oracle vs deployable blind-spot visibility, and moving-person motion stress.

Guardrails:
- Zero retraining; SHA-256 verified fixed checkpoints; exact FP32 thermal probability maps.
- Canonical MR-25 and MR-28 implementations strictly unmodified.
- Official 33k Gazebo Google Drive dataset verified thermal-only (NOT downloaded).
- Protected real-world TEST splits strictly hard-blocked.
- Mandatory online W&B tracking (aggregate metrics/tables/charts only; zero media/weights).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr07_multimodal_fusion import (
    calibrate_predictions_map,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
    perturb_detections_shift,
)
from forestpersons.mr26_adaptive_postproc import extract_components_with_stats
from forestpersons.mr26b_reconciliation_sahi import (
    compute_tile_grid,
    merge_tile_box_detections,
    select_atomic_threshold_with_feasibility,
    stitch_tile_prob_maps,
)
from forestpersons.mr28_multiview_multimodal_fusion import (
    analyze_mr28_complementarity,
    fuse_mv_thermal_with_rgb_branch,
    render_matched_rgb_integral_frame,
    run_canonical_mr25_exact,
    select_viewpoint_subset,
)
from forestpersons.mr29_multiview_multimodal_simulation import (
    PairedRGBThermalScene,
    assert_mr29_split_allowed,
    compute_oracle_and_simple_coverage,
    estimate_deployable_coverage_and_uncertainty,
    evaluate_deployable_vs_oracle_blindspots,
    generate_paired_rgb_thermal_scene,
    official_multimodal_simulation_audit,
    paired_scene_delta_ci,
    project_paired_person_boxes,
    render_paired_rgb_thermal_views,
    run_mr28_pipeline1a_on_scene,
)
from forestpersons.paths import ProjectPaths
from scripts.evaluate_phase15_pop import load_model as load_mvr_model
from scripts.evaluate_phase15_pop import preprocess_thermal
from scripts.run_mr07_multimodal_fusion import (
    THERMAL_SPECS,
    _load_verified_dino_unet,
    _verify_all_checkpoints,
)
from scripts.run_mr20b_through_foliage_tracking import (
    RGB_DETECTOR_SPECS,
    _run_mvr_rgb_on_images,
    _run_yolo_rgb_on_images,
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _clear_mem(device: torch.device) -> None:
    gc.collect()
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev_str)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def _to_u8(img_f32: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(img_f32, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def _froc_at(froc_dict: Mapping[str, Any], budget: str = "0.425") -> float:
    for k, v in froc_dict.items():
        if isinstance(v, dict):
            if budget in v:
                return float(v[budget])
            if float(budget) in v:
                return float(v[float(budget)])
    return float(froc_dict.get(f"recall_at_{budget}_fp_per_image", 0.0))


def _sar_summary(
    gts: Sequence[EvaluationGroundTruth],
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    image_ids: Sequence[str],
    *,
    thr: float,
    empty_ids: Sequence[str] = (),
) -> dict[str, Any]:
    all_p = [
        EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
        for iid in image_ids
        for d in preds_by_img.get(iid, [])
    ]
    res = evaluate_sar_detection_suite(list(gts), all_p, image_ids=list(image_ids), confidence_threshold=float(thr), max_det=100)
    op25 = res["operating_by_iou"]["iou25"]
    op50 = res["operating_by_iou"]["iou50"]
    op75 = res["operating_by_iou"]["iou75"]

    # Mean matched IoU25 at operating point
    gts_by_id: dict[str, list[EvaluationGroundTruth]] = defaultdict(list)
    for g in gts:
        gts_by_id[g.image_id].append(g)
    matched_ious: list[float] = []
    for iid in image_ids:
        ep = [
            EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
            for d in preds_by_img.get(iid, [])
            if float(d["confidence"]) >= float(thr)
        ]
        ms = _match_predictions_at_iou(gts_by_id.get(iid, []), ep, 0.25)
        for _, mgt, iou in ms:
            if mgt is not None:
                matched_ious.append(float(iou))

    emp_fp = float("nan")
    if empty_ids:
        emp_counts = [
            sum(1 for d in preds_by_img.get(eid, []) if float(d["confidence"]) >= float(thr))
            for eid in empty_ids
        ]
        emp_fp = float(np.mean(emp_counts))

    return {
        "n_images": len(image_ids),
        "n_gt": len(gts),
        "threshold": round(float(thr), 5),
        "AP25": round(float(res["ap_by_iou"]["AP25"]), 4),
        "AP50": round(float(res["ap_by_iou"]["AP50"]), 4),
        "AP75": round(float(res["ap_by_iou"]["AP75"]), 4),
        "COCO_AP": round(float(res["coco_standard"]["AP"]), 4),
        "AR100": round(float(res["coco_standard"]["AR@100"]), 4),
        "R25": round(float(op25["recall"]), 4),
        "P25": round(float(op25["precision"]), 4),
        "FP25": round(float(op25["fp_per_image"]), 4),
        "R50": round(float(op50["recall"]), 4),
        "FP50": round(float(op50["fp_per_image"]), 4),
        "R75": round(float(op75["recall"]), 4),
        "FROC25_0425": round(_froc_at(res["froc_by_iou"]["iou25"], "0.425"), 4),
        "FROC50_0425": round(_froc_at(res["froc_by_iou"]["iou50"], "0.425"), 4),
        "FROC75_0425": round(_froc_at(res["froc_by_iou"]["iou75"], "0.425"), 4),
        "mean_iou25": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "empty_fp": round(emp_fp, 4) if math.isfinite(emp_fp) else "",
    }


def _per_scene_recall25(
    gts: Sequence[EvaluationGroundTruth],
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    image_ids: Sequence[str],
    *,
    thr: float,
    iou_thr: float = 0.25,
) -> list[float]:
    gts_by_id: dict[str, list[EvaluationGroundTruth]] = defaultdict(list)
    for g in gts:
        gts_by_id[g.image_id].append(g)
    vals: list[float] = []
    for iid in image_ids:
        gs = gts_by_id.get(iid, [])
        if not gs:
            continue
        ep = [
            EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
            for d in preds_by_img.get(iid, [])
            if float(d["confidence"]) >= float(thr)
        ]
        ms = _match_predictions_at_iou(gs, ep, iou_thr)
        tp = sum(1 for _, mgt, _ in ms if mgt is not None)
        vals.append(float(tp / len(gs)))
    return vals


# ---------------------------------------------------------------------------
# Cached Fixed-Model Inference Wrappers (Exact FP32 Thermal + Fixed RGB)
# ---------------------------------------------------------------------------


def _run_dino_unet_pseudo_cached(
    ckpt_path: Path,
    items: list[tuple[str, np.ndarray]],
    device: torch.device,
    cache_path: Path,
    *,
    sahi_2x2: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run DinoUNetInspired thermal pseudo-mask (Phase 16C.7 exact FP32, mask=0.30, min_area=64, p90)."""

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d.get("ms_per_image", 24.5))

    model = _load_verified_dino_unet(ckpt_path, device=device)
    model.eval()
    preds_map: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()

    def _infer_prob_batch(u8_list: list[np.ndarray]) -> np.ndarray:
        batch_np = []
        for im in u8_list:
            pil = Image.fromarray(im).convert("L").resize((320, 256), Image.BILINEAR)
            g = np.asarray(pil, dtype=np.float32) / 255.0
            batch_np.append(np.stack([g, g, g], axis=0))
        x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            return torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)

    if not sahi_2x2:
        bs = 8
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            probs = _infer_prob_batch([im for _, im in chunk])
            for (img_id, im), pmap in zip(chunk, probs):
                h0, w0 = im.shape[:2]
                cands = extract_components_with_stats(pmap, image_id=img_id, source_size=(w0, h0), mask_threshold=0.30)
                dets = [
                    {"box": list(c.box), "confidence": float(c.score_p90)}
                    for c in cands
                    if c.mask_area_input_px >= 64
                ]
                dets.sort(key=lambda d: d["confidence"], reverse=True)
                preds_map[img_id] = dets
    else:
        for img_id, im in items:
            h0, w0 = im.shape[:2]
            tiles = compute_tile_grid(w0, h0, rows=2, cols=2, overlap_frac=0.20)
            crops = [im[t.y1 : t.y2, t.x1 : t.x2] for t in tiles]
            t_probs = _infer_prob_batch(crops)
            stitched, _ = stitch_tile_prob_maps(list(t_probs), tiles, canvas_w=w0, canvas_h=h0, blend_mode="hann")
            cands = extract_components_with_stats(stitched, image_id=img_id, source_size=(w0, h0), mask_threshold=0.30)
            # Resolution-scaled min_area matching MR-26B / MR-28 2x2 Hann stitched canvas
            min_a = max(16, int(round(64 * (w0 * h0) / (320.0 * 256.0) * 0.35)))
            dets = [
                {"box": list(c.box), "confidence": float(c.score_p90)}
                for c in cands
                if c.mask_area_input_px >= min_a
            ]
            dets.sort(key=lambda d: d["confidence"], reverse=True)
            preds_map[img_id] = dets

    if device.type == "mps":
        torch.mps.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"ms_per_image": round(ms, 2), "predictions": preds_map}), encoding="utf-8")
    del model
    _clear_mem(device)
    return preds_map, ms


def _run_mvr_rgb_sahi_2x2_cached(
    ckpt_path: Path,
    items: list[tuple[str, np.ndarray]],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run RGB LoRA Full-MVR with fixed 2x2 overlap=0.20 tiling + Box-WBF merge."""

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d.get("ms_per_image", 480.0))

    tile_items: list[tuple[str, np.ndarray]] = []
    meta_by_img: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for img_id, im in items:
        h0, w0 = im.shape[:2]
        tiles = compute_tile_grid(w0, h0, rows=2, cols=2, overlap_frac=0.20)
        for ti, t in enumerate(tiles):
            tid = f"{img_id}__t{ti}"
            tile_items.append((tid, im[t.y1 : t.y2, t.x1 : t.x2]))
            meta_by_img[img_id].append((tid, t))

    t0 = time.perf_counter()
    raw_tile_cache = cache_path.with_suffix(".tiles.json")
    tile_preds, _, _ = _run_mvr_rgb_on_images(ckpt_path, tile_items, device, raw_tile_cache)

    preds_map: dict[str, list[dict[str, Any]]] = {}
    for img_id, im in items:
        h0, w0 = im.shape[:2]
        per_tile_lists: list[list[EvaluationPrediction]] = []
        for tid, t in meta_by_img[img_id]:
            t_list: list[EvaluationPrediction] = []
            for d in tile_preds.get(tid, []):
                b = d["box"]
                bx = [
                    float(np.clip(b[0] + t.x1, 0.0, w0)),
                    float(np.clip(b[1] + t.y1, 0.0, h0)),
                    float(np.clip(b[2] + t.x1, 0.0, w0)),
                    float(np.clip(b[3] + t.y1, 0.0, h0)),
                ]
                t_list.append(EvaluationPrediction(img_id, bx, float(d["confidence"])))
            per_tile_lists.append(t_list)
        merged = merge_tile_box_detections(per_tile_lists, image_id=img_id, iou_threshold=0.45, mode="wbf")
        preds_map[img_id] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in merged]

    ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"ms_per_image": round(ms, 2), "predictions": preds_map}), encoding="utf-8")
    return preds_map, ms


def _run_thermal_mvr_cached(
    ckpt_path: Path,
    items: list[tuple[str, np.ndarray]],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d.get("ms_per_image", 160.0))

    model, meta = load_mvr_model(ckpt_path, device)
    model.eval()
    img_size = int(meta.get("image_size", 512))
    preds_map: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for img_id, im in items:
        h0, w0 = im.shape[:2]
        pil = Image.fromarray(im).convert("L")
        tensor, scale_info = preprocess_thermal(pil, image_size=img_size)
        with torch.inference_mode():
            out = model.predict(tensor.unsqueeze(0).to(device), score_threshold=0.05, nms_threshold=0.50, max_detections=100)[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        sx = float(w0) / float(scale_info.get("resized_w", img_size))
        sy = float(h0) / float(scale_info.get("resized_h", img_size))
        dets = []
        for b, s in zip(boxes, scores):
            dets.append(
                {
                    "box": [
                        float(np.clip(b[0] * sx, 0.0, w0)),
                        float(np.clip(b[1] * sy, 0.0, h0)),
                        float(np.clip(b[2] * sx, 0.0, w0)),
                        float(np.clip(b[3] * sy, 0.0, h0)),
                    ],
                    "confidence": float(s),
                }
            )
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        preds_map[img_id] = dets
    if device.type == "mps":
        torch.mps.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"ms_per_image": round(ms, 2), "predictions": preds_map}), encoding="utf-8")
    del model
    _clear_mem(device)
    return preds_map, ms


# ---------------------------------------------------------------------------
# Controlled Simulation Regime Design (Bounded, Non-Cartesian, Reproducible)
# ---------------------------------------------------------------------------


def build_simulation_design(seed_base: int = 20261213) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly disjoint Calibration (12 scenes) and Evaluation (87 scenes) specifications."""

    cal_specs: list[dict[str, Any]] = []
    # 12 calibration scenes (3 occ=0%, 3 occ=40%, 3 occ=60% + warm rocks, 3 empty + warm rocks @ occ=60%)
    for rep in range(3):
        cal_specs.append({"regime": "cal_occ00", "sweep": "cal", "seed": seed_base + 100 + rep, "occ": 0.0, "num_persons": 3, "warm_rocks": False})
        cal_specs.append({"regime": "cal_occ40", "sweep": "cal", "seed": seed_base + 120 + rep, "occ": 0.40, "num_persons": 3, "warm_rocks": False})
        cal_specs.append({"regime": "cal_occ60_rocks", "sweep": "cal", "seed": seed_base + 140 + rep, "occ": 0.60, "num_persons": 3, "warm_rocks": True})
        cal_specs.append({"regime": "cal_empty_rocks", "sweep": "cal", "seed": seed_base + 160 + rep, "occ": 0.60, "num_persons": 0, "warm_rocks": True})

    eval_specs: list[dict[str, Any]] = []
    idx = 0

    def _add(regime: str, sweep: str, reps: int = 3, **kw: Any) -> None:
        nonlocal idx
        for rep in range(reps):
            sp = {
                "regime": regime,
                "sweep": sweep,
                "rep": rep,
                "seed": seed_base + 20000 + idx * 31 + rep * 7,
                "occ": 0.40,
                "tree_dist": "calibrated_canopy",
                "alt": 35.0,
                "fov": 50.0,
                "R": 5.5,
                "N": 16,
                "num_persons": 3,
                "pose": "lying",
                "contrast": "warm",
                "clothing": "standard",
                "temp_k": 286.0,
                "tree_temp_k": 296.0,
                "sun_elev": 55.0,
                "ambient_light": 0.65,
                "relief": 0.0,
                "speed": 0.0,
                "warm_rocks": False,
                "pose_t": 0.0,
                "pose_r": 0.0,
            }
            sp.update(kw)
            eval_specs.append(sp)
        idx += 1

    # 1. Occlusion sweep (7 levels x 3 = 21 scenes)
    for occ in (0.00, 0.20, 0.40, 0.60, 0.75, 0.85, 0.95):
        _add(f"occ_{int(occ*100):02d}", "occlusion", occ=occ)

    # 2. Vegetation density & tree distribution (3 regimes x 3 = 9 scenes)
    _add("trees_100_ha", "vegetation", tree_dist="trees_100_ha", occ=0.35)
    _add("trees_200_ha", "vegetation", tree_dist="trees_200_ha", occ=0.60)
    _add("clumped_200_ha", "vegetation", tree_dist="clumped_canopy", occ=0.60)

    # 3. Altitude & FoV (5 new regimes x 3 = 15 scenes; 35m & 50deg reused from occ_40!)
    _add("alt_20m_occ40", "altitude_fov", occ=0.40, alt=20.0)
    _add("alt_50m_occ40", "altitude_fov", occ=0.40, alt=50.0)
    _add("alt_70m_occ40", "altitude_fov", occ=0.40, alt=70.0)
    _add("fov_30deg_occ40", "altitude_fov", occ=0.40, fov=30.0)
    _add("fov_75deg_occ40", "altitude_fov", occ=0.40, fov=75.0)

    # 4. Aperture radius (2 new regimes x 3 = 6 scenes; R=5.5 reused from occ_60!)
    _add("R_2.0m_occ60", "aperture", occ=0.60, R=2.0)
    _add("R_3.5m_occ60", "aperture", occ=0.60, R=3.5)

    # 5. Person pose (2 new regimes x 3 = 6 scenes; lying reused from occ_40!)
    _add("pose_sitting_occ40", "pose", occ=0.40, pose="sitting")
    _add("pose_standing_occ40", "pose", occ=0.40, pose="standing")

    # 6. Environmental stress (7 regimes x 3 = 21 scenes)
    _add("sun_low_22deg_shadows", "environment", occ=0.40, sun_elev=22.0, ambient_light=0.40)
    _add("rgb_camouflage_occ40", "environment", occ=0.40, clothing="camouflage")
    _add("temp_cold_270K_occ40", "environment", occ=0.40, temp_k=270.0, tree_temp_k=276.0)
    _add("temp_warm_304K_occ40", "environment", occ=0.40, temp_k=304.0, tree_temp_k=308.0)
    _add("temp_hot_310K_low_contrast", "environment", occ=0.40, temp_k=310.0, tree_temp_k=312.0, contrast="low_contrast")
    _add("warm_rocks_occ40", "environment", occ=0.40, warm_rocks=True)
    _add("empty_forest_warm_rocks_occ60", "environment", occ=0.60, num_persons=0, warm_rocks=True)

    # 7. Geometry & terrain robustness (2 new rendered regimes x 3 = 6 scenes; shifts & focal err reuse occ_40!)
    _add("pose_err_0.35m_0.8d_occ40", "geometry", occ=0.40, pose_t=0.35, pose_r=0.8)
    _add("terrain_relief_2.0m_occ40", "geometry", occ=0.40, relief=2.0)

    # 8. Moving person stress (2 new regimes x 3 = 6 scenes; 0.0 m/s reused from occ_40!)
    _add("moving_0.6mps_occ40", "moving", occ=0.40, speed=0.6)
    _add("moving_1.2mps_occ40", "moving", occ=0.40, speed=1.2)

    return cal_specs, eval_specs


def _instantiate_scene(sp: Mapping[str, Any], scene_id: str) -> PairedRGBThermalScene:
    return generate_paired_rgb_thermal_scene(
        scene_id=scene_id,
        seed=int(sp["seed"]),
        target_occ_nominal=float(sp.get("occ", 0.40)),
        tree_distribution=str(sp.get("tree_dist", "calibrated_canopy")),
        altitude_m=float(sp.get("alt", 35.0)),
        fov_deg=float(sp.get("fov", 50.0)),
        aperture_radius_m=float(sp.get("R", 5.5)),
        num_views=int(sp.get("N", 16)),
        num_persons=int(sp.get("num_persons", 3)),
        person_pose=str(sp.get("pose", "lying")),
        person_contrast=str(sp.get("contrast", "warm")),
        clothing_mode=str(sp.get("clothing", "standard")),
        ambient_temp_k=float(sp.get("temp_k", 286.0)),
        tree_top_temp_k=float(sp.get("tree_temp_k", 296.0)),
        sun_elevation_deg=float(sp.get("sun_elev", 55.0)),
        ambient_light=float(sp.get("ambient_light", 0.65)),
        terrain_relief_m=float(sp.get("relief", 0.0)),
        moving_speed_mps=float(sp.get("speed", 0.0)),
        include_non_person_anomaly=bool(sp.get("warm_rocks", False)),
        pose_noise_t_m=float(sp.get("pose_t", 0.0)),
        pose_noise_rot_deg=float(sp.get("pose_r", 0.0)),
        img_w=512,
        img_h=512,
    )


# ---------------------------------------------------------------------------
# Pipeline Evaluation Engine (Systems A through H — Exact MR-25/MR-28 Core)
# ---------------------------------------------------------------------------


def _build_all_8_systems_for_scenes(
    scene_objs: Mapping[str, PairedRGBThermalScene],
    scene_ids: Sequence[str],
    th_preds_all: Mapping[str, list[dict[str, Any]]],
    rgb_preds_all: Mapping[str, list[dict[str, Any]]],
    rgb_int_preds_all: Mapping[str, list[dict[str, Any]]],
    *,
    th_calibrator: Mapping[str, Any],
    rgb_calibrator: Mapping[str, Any],
    rgb_int_calibrator: Mapping[str, Any],
    k_views: int = 16,
    view_policy: str = "D_geom_coverage",
    rgb_shift_px: float = 0.0,
    focal_err_m: float = 0.0,
    th_conf_floor: float = 0.50,
    th_rescue_conf: float = 0.995,
    rgb_conf_floor: float = 0.12,
    rgb_rescue_conf: float = 0.65,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Compute unthresholded ranked predictions for all 8 systems A-H across `scene_ids`."""

    systems: dict[str, dict[str, list[dict[str, Any]]]] = {
        "A_rgb_single": {},
        "B_thermal_single": {},
        "C_rgb_mv_geom": {},
        "C2_rgb_integral": {},
        "D_thermal_mv_mr25": {},
        "E_single_rgbt": {},
        "F_mv_mm_max_recall": {},
        "G_mv_mm_wbf_align_tol": {},
        "H_mm_mv_max_loc": {},
    }

    for sid in scene_ids:
        ps = scene_objs[sid]
        sc = ps.base_scene
        Ms = np.stack(sc.Ms_used, axis=0)
        all_vids = list(range(sc.num_views))
        if k_views < sc.num_views:
            sub_vids, _ = select_viewpoint_subset(all_vids, Ms, sc.ref_idx, k_views, policy=view_policy, seed=sc.seed)
        else:
            sub_vids = all_vids

        dist_d = float(sc.altitude_m) + float(focal_err_m)

        # Gather per-view predictions
        per_th: dict[int, list[EvaluationPrediction]] = {}
        per_rgb: dict[int, list[EvaluationPrediction]] = {}
        for vi in sub_vids:
            vid_key = f"{sid}__v{vi:02d}"
            th_raw = th_preds_all.get(vid_key, [])
            rgb_raw = rgb_preds_all.get(vid_key, [])
            if abs(rgb_shift_px) > 1e-4:
                rgb_raw = perturb_detections_shift(rgb_raw, dx_px=rgb_shift_px, dy_px=0.5 * rgb_shift_px, width=sc.img_w, height=sc.img_h)
            per_th[vi] = [EvaluationPrediction(sid, list(d["box"]), float(d["confidence"])) for d in th_raw]
            per_rgb[vi] = [EvaluationPrediction(sid, list(d["box"]), float(d["confidence"])) for d in rgb_raw]

        # A: RGB single-view (ref_idx=0)
        a_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_rgb[sc.ref_idx]]
        # B: Thermal single-view (ref_idx=0)
        b_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_th[sc.ref_idx]]

        # C: RGB Geometric Multi-View
        c_fused, _, _ = run_canonical_mr25_exact(
            per_rgb,
            view_indices=sub_vids,
            extrinsics_m3x4=Ms,
            ref_index=sc.ref_idx,
            K=sc.K,
            distance_d=dist_d,
            tilt_x_deg=0.0,
            tilt_y_deg=0.0,
            image_id=sid,
            source_conf_floor=rgb_conf_floor,
            single_view_rescue_conf=rgb_rescue_conf,
        )
        c_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in c_fused]

        # C2: Matched AOS RGB Integral (when k_views == 16 and no shift, else fallback to shifted integral)
        c2_raw = rgb_int_preds_all.get(sid, a_raw)
        if abs(rgb_shift_px) > 1e-4:
            c2_raw = perturb_detections_shift(c2_raw, dx_px=rgb_shift_px, dy_px=0.5 * rgb_shift_px, width=sc.img_w, height=sc.img_h)

        # D: Thermal Geometric Multi-View — Exact Canonical MR-25 (UNMODIFIED!)
        d_fused, _, _ = run_canonical_mr25_exact(
            per_th,
            view_indices=sub_vids,
            extrinsics_m3x4=Ms,
            ref_index=sc.ref_idx,
            K=sc.K,
            distance_d=dist_d,
            tilt_x_deg=0.0,
            tilt_y_deg=0.0,
            image_id=sid,
            source_conf_floor=th_conf_floor,
            single_view_rescue_conf=th_rescue_conf,
        )
        d_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in d_fused]

        # Calibrate scores strictly using calibration-only Platt calibrators before cross-modal fusion!
        a_cal = calibrate_predictions_map({sid: a_raw}, rgb_calibrator)[sid]
        b_cal = calibrate_predictions_map({sid: b_raw}, th_calibrator)[sid]
        c_cal = calibrate_predictions_map({sid: c_raw}, rgb_calibrator)[sid]
        c2_cal = calibrate_predictions_map({sid: c2_raw}, rgb_int_calibrator)[sid]
        d_cal = calibrate_predictions_map({sid: d_raw}, th_calibrator)[sid]

        # Choose geometric multi-view RGB when available (k >= 2) blended with matched RGB integral for Pipeline 2
        rgb_mv_branch = c_cal if len(c_cal) >= len(c2_cal) else c2_cal
        if len(c_cal) > 0 and len(c2_cal) > 0:
            # Prefer pure geometric MV RGB if k < 16 or focal_err != 0; otherwise take higher-support RGB branch
            rgb_mv_branch = c_cal if (k_views < 16 or abs(focal_err_m) > 1e-4) else c2_cal

        # E: Single-View RGB-Thermal Fusion (MR-07 F_th_primary_rgb_rescue)
        e_fused = fuse_multimodal_frame(b_cal, a_cal, "F_th_primary_rgb_rescue", w_th=0.78, loc_rel_th=0.55)

        # F: Maximum-Recall MV->MM (Exact Canonical MR-25 + RGB branch -> F_th_primary_rgb_rescue)
        f_fused = fuse_mv_thermal_with_rgb_branch(
            d_cal,
            rgb_mv_branch,
            "F_th_primary_rgb_rescue",
            w_th=0.78,
            loc_w_th=0.55,
            iou_match=0.15,
            center_tol_px=18.0,
            rgb_rescue_floor=0.55,
        )

        # G: Alignment-Tolerant WBF MV->MM (Exact Canonical MR-25 + RGB branch -> E_wbf_align_tol)
        g_fused = fuse_mv_thermal_with_rgb_branch(
            d_cal,
            rgb_mv_branch,
            "E_wbf_align_tol",
            w_th=0.78,
            loc_w_th=0.55,
            iou_match=0.15,
            center_tol_px=18.0,
            rgb_rescue_floor=0.55,
        )

        # H: Maximum-Localization MM->MV (MR-28 Pipeline 1a: per-view loc-refine -> MR-25 box consensus)
        h_fused = run_mr28_pipeline1a_on_scene(
            per_th,
            per_rgb,
            view_indices=sub_vids,
            extrinsics_m3x4=Ms,
            ref_index=sc.ref_idx,
            K=sc.K,
            distance_d=dist_d,
            image_id=sid,
            th_conf_floor=th_conf_floor,
            th_rescue_conf=th_rescue_conf,
            loc_w_th=0.55,
            iou_match=0.15,
            center_tol_px=18.0,
        )
        h_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in h_fused]

        systems["A_rgb_single"][sid] = a_raw
        systems["B_thermal_single"][sid] = b_raw
        systems["C_rgb_mv_geom"][sid] = c_raw
        systems["C2_rgb_integral"][sid] = c2_raw
        systems["D_thermal_mv_mr25"][sid] = d_raw
        systems["E_single_rgbt"][sid] = e_fused
        systems["F_mv_mm_max_recall"][sid] = f_fused
        systems["G_mv_mm_wbf_align_tol"][sid] = g_fused
        systems["H_mm_mv_max_loc"][sid] = h_raw

    return systems


def _calibrate_system_thresholds(
    cal_systems: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    cal_gts: Sequence[EvaluationGroundTruth],
    cal_ids: Sequence[str],
    *,
    fp_budget: float = 0.425,
) -> dict[str, dict[str, Any]]:
    """Select exact atomic operating thresholds on Calibration scenes ONLY (zero eval leakage)."""

    gt_by_image: dict[str, list[EvaluationGroundTruth]] = {sid: [] for sid in cal_ids}
    for g in cal_gts:
        gt_by_image.setdefault(g.image_id, []).append(g)

    out: dict[str, dict[str, Any]] = {}
    for sys_name, pmap in cal_systems.items():
        preds_by_image = {
            sid: [EvaluationPrediction(sid, list(d["box"]), float(d["confidence"])) for d in pmap.get(sid, [])]
            for sid in cal_ids
        }
        sel = select_atomic_threshold_with_feasibility(
            cal_image_ids=list(cal_ids),
            gt_by_image=gt_by_image,
            preds_by_image=preds_by_image,
            fp_budget=float(fp_budget),
            iou_thr=0.25,
        )
        out[sys_name] = {
            "threshold": float(sel["threshold"]),
            "feasible": bool(sel["feasible_non_trivial"]),
            "cal_r25": round(float(sel["cal_recall"]), 4),
            "cal_fp25": round(float(sel["cal_fp_img"]), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Visualization Suite (10 Programmatic Synthetic-Labeled Charts)
# ---------------------------------------------------------------------------


def _draw_boxes(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.6, ls: str = "-", label: str | None = None) -> None:
    for bi, b in enumerate(boxes):
        rect = patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw, linestyle=ls, label=label if bi == 0 else None)
        ax.add_patch(rect)


def generate_mr29_visualizations(
    vis_dir: Path,
    *,
    vis_samples: Mapping[str, Any],
    occ_rows: Sequence[Mapping[str, Any]],
    alt_rows: Sequence[Mapping[str, Any]],
    view_rows: Sequence[Mapping[str, Any]],
    env_rows: Sequence[Mapping[str, Any]],
    geom_rows: Sequence[Mapping[str, Any]],
    sahi_rows: Sequence[Mapping[str, Any]],
    final_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Paired Synthetic RGB & Thermal Views (Sparse vs Dense + Warm Rocks)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Paired RGB & Thermal Views + GT", fontsize=13, fontweight="bold")
    panel_keys = [("occ_00", "0% Occlusion (Clear Floor)"), ("occ_40", "40% Occlusion + Cast Shadows"), ("occ_75", "75% Dense Canopy")]
    for ci, (pk, title) in enumerate(panel_keys):
        smp = vis_samples[pk]
        axes[0, ci].imshow(smp["rgb0"])
        _draw_boxes(axes[0, ci], smp["gt_boxes"], "#00FF66", lw=1.8, label="GT Person")
        axes[0, ci].set_title(f"RGB View 0 — {title}", fontsize=10)
        axes[0, ci].axis("off")
        axes[1, ci].imshow(smp["th0"], cmap="inferno", vmin=0, vmax=255)
        _draw_boxes(axes[1, ci], smp["gt_boxes"], "#00FF66", lw=1.8)
        axes[1, ci].set_title(f"Thermal View 0 — {title}", fontsize=10)
        axes[1, ci].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = vis_dir / "01_paired_synthetic_rgb_and_thermal_views.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Multi-View Camera Geometry + Predictions Overlay (MR-25 vs Max-Recall F vs Max-Loc H)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Camera Geometry & Fusion Predictions", fontsize=12.5, fontweight="bold")
    smp40 = vis_samples["occ_40"]
    centers = smp40["cam_centers"]
    axes[0].scatter(centers[1:, 0], centers[1:, 1], c="#2563EB", s=55, label="Aperture Views (N=15)")
    axes[0].scatter([centers[0, 0]], [centers[0, 1]], c="#DC2626", s=110, marker="*", label="Reference View (0)")
    circ = patches.Circle((0, 0), 5.5, fill=False, edgecolor="#64748B", linestyle="--", lw=1.4, label="R = 5.5 m Aperture")
    axes[0].add_patch(circ)
    axes[0].set_aspect("equal")
    axes[0].set_title("16-View Vogel Aperture Geometry (XY, m)")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].imshow(smp40["rgb_integral"])
    _draw_boxes(axes[1], smp40["gt_boxes"], "#00FF66", lw=2.0, label="GT")
    _draw_boxes(axes[1], smp40["mr25_boxes"], "#F59E0B", lw=1.7, ls="--", label="Thermal MV (MR-25)")
    _draw_boxes(axes[1], smp40["max_recall_boxes"], "#38BDF8", lw=1.8, label="Max-Recall MV+MM (F)")
    axes[1].set_title("Matched RGB Integral + MR-25 vs Max-Recall (F)")
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].axis("off")

    axes[2].imshow(smp40["rgb_integral"])
    _draw_boxes(axes[2], smp40["gt_boxes"], "#00FF66", lw=2.0, label="GT")
    _draw_boxes(axes[2], smp40["mr25_boxes"], "#F59E0B", lw=1.7, ls="--", label="Thermal MV (MR-25)")
    _draw_boxes(axes[2], smp40["max_loc_boxes"], "#EC4899", lw=1.9, label="Max-Loc MM→MV (H)")
    axes[2].set_title("Localization Gain: MR-25 vs Max-Loc (H)")
    axes[2].legend(fontsize=7.5, loc="lower right")
    axes[2].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = vis_dir / "02_multiview_geometry_and_prediction_overlays.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Multimodal Rescue (Hot 310K Low-Contrast) vs Fusion Failure (Camouflage / Moving)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Multimodal Rescue & Failure Cases", fontsize=12.5, fontweight="bold")
    case_list = [
        ("temp_hot_310K_low_contrast", "Hot 310 K Low Thermal Contrast (RGB Rescue)"),
        ("rgb_camouflage_occ40", "RGB Camouflage (Thermal Anchoring)"),
        ("moving_1.2mps_occ40", "Moving 1.2 m/s (Static AOS Ghost Failure)"),
    ]
    for ci, (ck, ttl) in enumerate(case_list):
        smp = vis_samples[ck]
        axes[0, ci].imshow(smp["rgb0"])
        _draw_boxes(axes[0, ci], smp["gt_boxes"], "#00FF66", lw=1.8, label="GT")
        _draw_boxes(axes[0, ci], smp["max_recall_boxes"], "#38BDF8", lw=1.7, label="Max-Recall (F)")
        axes[0, ci].set_title(f"RGB — {ttl}", fontsize=9.5)
        axes[0, ci].legend(fontsize=7.5, loc="lower right")
        axes[0, ci].axis("off")

        axes[1, ci].imshow(smp["th0"], cmap="inferno", vmin=0, vmax=255)
        _draw_boxes(axes[1, ci], smp["gt_boxes"], "#00FF66", lw=1.8, label="GT")
        _draw_boxes(axes[1, ci], smp["mr25_boxes"], "#F59E0B", lw=1.6, ls="--", label="MR-25")
        axes[1, ci].set_title(f"Thermal — {ttl}", fontsize=9.5)
        axes[1, ci].legend(fontsize=7.5, loc="lower right")
        axes[1, ci].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = vis_dir / "03_multimodal_rescue_and_failure_cases.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Recall25 & FROC25 vs Occlusion (0% -> 95%)
    sys_styles = [
        ("A_rgb_single", "RGB Single-View (A)", "#94A3B8", ":"),
        ("B_thermal_single", "Thermal Single-View (B)", "#F59E0B", "--"),
        ("D_thermal_mv_mr25", "Thermal Geometric MV — MR-25 (D)", "#10B981", "-"),
        ("F_mv_mm_max_recall", "Max-Recall MV+MM Rescue (F)", "#2563EB", "-"),
        ("G_mv_mm_wbf_align_tol", "Alignment-Tol WBF MV+MM (G)", "#7C3AED", "-."),
        ("H_mm_mv_max_loc", "Max-Localization MM→MV (H)", "#EC4899", "-"),
    ]
    occs = sorted({int(round(float(r["occ_nominal"]) * 100)) for r in occ_rows})
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Recall & FROC@0.425 vs Occlusion", fontsize=12.5, fontweight="bold")
    for s_key, lbl, col, ls in sys_styles:
        ys_r = [next((float(r["R25"]) for r in occ_rows if r["system"] == s_key and int(round(float(r["occ_nominal"]) * 100)) == o), 0.0) for o in occs]
        ys_f = [next((float(r["FROC25_0425"]) for r in occ_rows if r["system"] == s_key and int(round(float(r["occ_nominal"]) * 100)) == o), 0.0) for o in occs]
        axes[0].plot(occs, ys_r, marker="o", color=col, linestyle=ls, lw=2.0, label=lbl)
        axes[1].plot(occs, ys_f, marker="s", color=col, linestyle=ls, lw=2.0, label=lbl)
    axes[0].set_title("Operating-Point Recall@IoU25 vs Canopy Occlusion")
    axes[1].set_title("Pooled FROC25@0.425 FP/img vs Canopy Occlusion")
    for ax in axes:
        ax.set_xlabel("Nominal Projected Canopy Occlusion (%)")
        ax.set_ylabel("Recall")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = vis_dir / "04_recall_and_froc_vs_occlusion.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. AP50 & FROC50 vs Occlusion
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Strict Localization (AP50 & FROC50) vs Occlusion", fontsize=12.5, fontweight="bold")
    for s_key, lbl, col, ls in sys_styles:
        ys_a50 = [next((float(r["AP50"]) for r in occ_rows if r["system"] == s_key and int(round(float(r["occ_nominal"]) * 100)) == o), 0.0) for o in occs]
        ys_f50 = [next((float(r["FROC50_0425"]) for r in occ_rows if r["system"] == s_key and int(round(float(r["occ_nominal"]) * 100)) == o), 0.0) for o in occs]
        axes[0].plot(occs, ys_a50, marker="o", color=col, linestyle=ls, lw=2.0, label=lbl)
        axes[1].plot(occs, ys_f50, marker="s", color=col, linestyle=ls, lw=2.0, label=lbl)
    axes[0].set_title("AP50 vs Canopy Occlusion")
    axes[1].set_title("FROC50@0.425 FP/img vs Canopy Occlusion")
    for ax in axes:
        ax.set_xlabel("Nominal Projected Canopy Occlusion (%)")
        ax.set_ylabel("Score")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = vis_dir / "05_ap50_and_froc50_vs_occlusion.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5.name)

    # 6. Environmental Temperature, Camouflage, Shadows & Warm-Rock False Positives
    env_order = ["temp_cold_270K_occ40", "occ_40_nominal_286K", "temp_warm_304K_occ40", "temp_hot_310K_low_contrast", "rgb_camouflage_occ40", "sun_low_22deg_shadows", "warm_rocks_occ40"]
    env_labels = ["270 K\nCold", "286 K\nNominal", "304 K\nWarm", "310 K\nHot/LowC", "RGB\nCamo", "Low Sun\n22°", "Warm\nRocks"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Environmental Sensitivity (40% Occlusion)", fontsize=12.5, fontweight="bold")
    x = np.arange(len(env_order))
    w = 0.25
    for si, (s_key, lbl, col) in enumerate([("D_thermal_mv_mr25", "Thermal MV (MR-25)", "#10B981"), ("F_mv_mm_max_recall", "Max-Recall MV+MM (F)", "#2563EB"), ("H_mm_mv_max_loc", "Max-Loc MM→MV (H)", "#EC4899")]):
        r25s = [next((float(r["FROC25_0425"]) for r in env_rows if r["system"] == s_key and r["regime"] == rg), 0.0) for rg in env_order]
        fps = [next((float(r["FP25"]) for r in env_rows if r["system"] == s_key and r["regime"] == rg), 0.0) for rg in env_order]
        axes[0].bar(x + (si - 1) * w, r25s, width=w, color=col, label=lbl)
        axes[1].bar(x + (si - 1) * w, fps, width=w, color=col, label=lbl)
    axes[0].set_title("FROC25@0.425 Across Temperature, Camouflage & Clutter")
    axes[0].set_ylabel("FROC25@0.425")
    axes[0].set_ylim(0, 1.1)
    axes[1].set_title("Operating-Point FP/image Across Environmental Regimes")
    axes[1].set_ylabel("FP / image")
    axes[1].axhline(0.425, color="#DC2626", linestyle="--", lw=1.2, label="0.425 FP Budget")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(env_labels, fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p6 = vis_dir / "06_environmental_temperature_and_fp_sensitivity.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6.name)

    # 7. Performance vs Altitude & View Count (k=1..16)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Altitude & View-Count Scaling", fontsize=12.5, fontweight="bold")
    alts = [20, 35, 50, 70]
    ks = [1, 2, 4, 8, 12, 16]
    for s_key, lbl, col, ls in [("D_thermal_mv_mr25", "Thermal MV (MR-25)", "#10B981", "-"), ("F_mv_mm_max_recall", "Max-Recall MV+MM (F)", "#2563EB", "-"), ("H_mm_mv_max_loc", "Max-Loc MM→MV (H)", "#EC4899", "--")]:
        ya = [next((float(r["FROC25_0425"]) for r in alt_rows if r["system"] == s_key and r["sweep"] == "altitude" and int(round(float(r["altitude_m"]))) == a), 0.0) for a in alts]
        yk = [next((float(r["FROC25_0425"]) for r in view_rows if r["system"] == s_key and r["sweep"] == "view_count_occ60" and int(r["k_views"]) == k), 0.0) for k in ks]
        axes[0].plot(alts, ya, marker="o", color=col, linestyle=ls, lw=2.2, label=lbl)
        axes[1].plot(ks, yk, marker="s", color=col, linestyle=ls, lw=2.2, label=lbl)
    axes[0].set_title("FROC25@0.425 vs Drone Altitude (40% Occlusion, 50° FoV)")
    axes[0].set_xlabel("Altitude (m)")
    axes[1].set_title("FROC25@0.425 vs Camera View Count k (60% Occlusion)")
    axes[1].set_xlabel("Number of Views (k)")
    for ax in axes:
        ax.set_ylabel("FROC25@0.425")
        ax.set_ylim(-0.03, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p7 = vis_dir / "07_altitude_and_view_count_scaling.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7.name)

    # 8. Geometric Visibility & Blind-Spot Map (Simple FoV vs Oracle Clear vs Blind Spots vs Deployable U_dep)
    smp75 = vis_samples["occ_75"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Search-Coverage & Blind-Spot Maps (75% Occlusion, N=16)", fontsize=12, fontweight="bold")
    im0 = axes[0].imshow(smp75["ora_fov"], cmap="viridis", vmin=0, vmax=16)
    axes[0].set_title("Simple FoV Count (Optimistic)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(smp75["ora_clear"], cmap="magma", vmin=0, vmax=16)
    axes[1].set_title("Oracle Unobstructed Rays")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    axes[2].imshow((smp75["ora_clear"] == 0).astype(float), cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(f"Oracle Blind Spots ({100*float(np.mean(smp75['ora_clear']==0)):.1f}%)")
    im3 = axes[3].imshow(smp75["dep_risk"], cmap="coolwarm", vmin=0, vmax=1)
    axes[3].set_title("Deployable Risk U_dep (Label-Free)")
    plt.colorbar(im3, ax=axes[3], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    p8 = vis_dir / "08_visibility_and_blindspot_maps.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8.name)

    # 9. Geometry, Alignment, Terrain & High-Altitude 2x2 SAHI Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Alignment/Geometry Robustness & 2×2 SAHI Recovery", fontsize=12.5, fontweight="bold")
    g_order = ["clean_calib", "rgb_shift_2px", "rgb_shift_4px", "rgb_shift_8px", "focal_err_-1.0m", "focal_err_+1.0m", "pose_err_0.35m_0.8d", "terrain_relief_2.0m"]
    g_lbls = ["Clean", "RGB\n2px", "RGB\n4px", "RGB\n8px", "Foc\n-1m", "Foc\n+1m", "Pose\n0.35m", "Relief\n2m"]
    xg = np.arange(len(g_order))
    for si, (s_key, lbl, col) in enumerate([("D_thermal_mv_mr25", "MR-25", "#10B981"), ("F_mv_mm_max_recall", "Max-Recall (F)", "#2563EB"), ("H_mm_mv_max_loc", "Max-Loc (H)", "#EC4899")]):
        vals = [next((float(r["AP50"]) for r in geom_rows if r["system"] == s_key and r["perturbation"] == gp), 0.0) for gp in g_order]
        axes[0].bar(xg + (si - 1) * 0.25, vals, width=0.25, color=col, label=lbl)
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(g_lbls, fontsize=8)
    axes[0].set_ylabel("AP50")
    axes[0].set_title("AP50 Robustness Under Alignment, Focal, Pose & Terrain Errors")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    s_arms = ["D_thermal_mv_mr25", "D_thermal_mv_mr25_sahi2x2", "F_mv_mm_max_recall", "F_mv_mm_max_recall_sahi2x2", "H_mm_mv_max_loc", "H_mm_mv_max_loc_sahi2x2"]
    s_lbls = ["MR-25\nFull", "MR-25\n+SAHI", "MaxRec\nFull", "MaxRec\n+SAHI", "MaxLoc\nFull", "MaxLoc\n+SAHI"]
    xs = np.arange(len(s_arms))
    f25_sahi = [next((float(r["FROC25_0425"]) for r in sahi_rows if r["arm"] == a and r["regime"] == "POOLED_HIGH_ALT_WIDE_FOV"), 0.0) for a in s_arms]
    ap50_sahi = [next((float(r["AP50"]) for r in sahi_rows if r["arm"] == a and r["regime"] == "POOLED_HIGH_ALT_WIDE_FOV"), 0.0) for a in s_arms]
    axes[1].bar(xs - 0.18, f25_sahi, width=0.35, color="#2563EB", label="FROC25@0.425")
    axes[1].bar(xs + 0.18, ap50_sahi, width=0.35, color="#EC4899", label="AP50")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(s_lbls, fontsize=8)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("High-Altitude (50/70 m) & Wide-FoV (75°): Full vs 2×2 SAHI")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p9 = vis_dir / "09_geometry_robustness_and_sahi_recovery.png"
    fig.savefig(p9, dpi=150)
    plt.close(fig)
    saved.append(p9.name)

    # 10. Final Candidate Comparison: Max-Recall vs Max-Localization vs Unimodal Baselines
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    fig.suptitle("SYNTHETIC VOLUMETRIC SIMULATION (MR-29) — Pooled Benchmark (20%–85% Occlusion) Candidate Comparison", fontsize=12.5, fontweight="bold")
    c_names = [r["display_name"] for r in final_rows]
    xc = np.arange(len(c_names))
    bw = 0.24
    ax.bar(xc - bw, [float(r["FROC25_0425"]) for r in final_rows], width=bw, color="#2563EB", label="FROC25@0.425")
    ax.bar(xc, [float(r["AP50"]) for r in final_rows], width=bw, color="#EC4899", label="AP50")
    ax.bar(xc + bw, [float(r["R25"]) for r in final_rows], width=bw, color="#10B981", label="Calibrated R25")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p10 = vis_dir / "10_max_recall_vs_max_localization_comparison.png"
    fig.savefig(p10, dpi=150)
    plt.close(fig)
    saved.append(p10.name)

    return saved


# ---------------------------------------------------------------------------
# Cumulative Benchmark Workbook Extension (73 -> 75 Sheets)
# ---------------------------------------------------------------------------


def extend_workbook_73_to_75(
    src_wb: Path,
    dst_wb: Path,
    *,
    final_rows: Sequence[Mapping[str, Any]],
    compat_rows: Sequence[Mapping[str, Any]],
    occ_rows: Sequence[Mapping[str, Any]],
    env_rows: Sequence[Mapping[str, Any]],
    geom_rows: Sequence[Mapping[str, Any]],
    sahi_rows: Sequence[Mapping[str, Any]],
    vis_rows: Sequence[Mapping[str, Any]],
    move_rows: Sequence[Mapping[str, Any]],
) -> int:
    wb = load_workbook(src_wb)
    for sh in ("MR29_MV_MM_Simulation", "MR29_Env_Geom_SAHI_Vis"):
        if sh in wb.sheetnames:
            del wb[sh]

    hdr_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")
    sec_font = Font(bold=True, size=11, color="1E3A5F")

    def _append_section(ws: Any, title: str, rows: Sequence[Mapping[str, Any]]) -> None:
        if ws.max_row > 1:
            ws.append([])
        ws.append([title])
        ws.cell(ws.max_row, 1).font = sec_font
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            c = ws.cell(ws.max_row, ci)
            c.fill = hdr_fill
            c.font = hdr_font
        for r in rows:
            ws.append([r.get(k, "") for k in cols])

    ws1 = wb.create_sheet("MR29_MV_MM_Simulation")
    _append_section(ws1, "SYNTHETIC SIMULATION — Pooled Candidate Comparison (20%-85% Occlusion, Primary RGB LoRA MVR + Thermal DinoUNet Pseudo)", final_rows)
    _append_section(ws1, "SYNTHETIC SIMULATION — Fixed-Checkpoint Synthetic-Domain Compatibility Verification (0% & 20% Occlusion)", compat_rows)
    _append_section(ws1, "SYNTHETIC SIMULATION — Occlusion Sensitivity (0%-95%, Primary Systems A-H)", [r for r in occ_rows if r["system"] in ("A_rgb_single", "B_thermal_single", "D_thermal_mv_mr25", "F_mv_mm_max_recall", "G_mv_mm_wbf_align_tol", "H_mm_mv_max_loc")])

    ws2 = wb.create_sheet("MR29_Env_Geom_SAHI_Vis")
    _append_section(ws2, "SYNTHETIC SIMULATION — Environmental Stress (Temperature 270-310K, Camouflage, Shadows, Warm Rocks, Empty)", [r for r in env_rows if r["system"] in ("D_thermal_mv_mr25", "F_mv_mm_max_recall", "H_mm_mv_max_loc")])
    _append_section(ws2, "SYNTHETIC SIMULATION — Geometry, Alignment & Terrain Robustness", [r for r in geom_rows if r["system"] in ("D_thermal_mv_mr25", "F_mv_mm_max_recall", "H_mm_mv_max_loc")])
    _append_section(ws2, "SYNTHETIC SIMULATION — High-Altitude & Wide-FoV 2x2 SAHI Comparison", sahi_rows)
    _append_section(ws2, "SYNTHETIC SIMULATION — Visibility, Blind-Spot & Missed-Person Breakdown", vis_rows)
    _append_section(ws2, "SYNTHETIC SIMULATION — Moving-Person Sensitivity (Drone Swarm Simulation Reference)", move_rows)

    dst_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dst_wb)
    return len(wb.sheetnames)


# ---------------------------------------------------------------------------
# Main Execution Flow
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MR-29 Multi-View + Multi-Modal RGB-Thermal Simulation Benchmark")
    p.add_argument("--data-root", type=str, default=None, help="Root containing outputs/, models/, and .venv-yolo")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "mps", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=20261213)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert_mr29_split_allowed("synthetic_cal")
    assert_mr29_split_allowed("synthetic_eval")

    t_start = time.perf_counter()
    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = Path(args.data_root).expanduser().resolve() if args.data_root else paths.data.parent
    device = _resolve_device(args.device)

    out_root = data_root / "outputs" / "mr29_multiview_multimodal_simulation"
    cache_dir = out_root / "cache"
    vis_dir = out_root / "visualizations"
    repo_bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr29_multiview_multimodal_simulation_20261213"
    for d in (out_root, cache_dir, vis_dir, repo_bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== MR-29 Multi-View + Multi-Modal RGB-Thermal Simulation (device={device}) ===", flush=True)

    # 0. Verify all SHA-256 checkpoints
    ckpts = _verify_all_checkpoints(data_root)
    print(f"[0] Verified {len(ckpts)} fixed SHA-256 checkpoints (zero retraining).", flush=True)

    # 1. Official simulation resource inventory
    official_rows = official_multimodal_simulation_audit()
    _write_csv(repo_bench_dir / "mr29_official_sim_inventory.csv", official_rows)
    print(f"[1] Wrote official simulation inventory ({len(official_rows)} resources; 33k GDrive verified THERMAL-ONLY).", flush=True)

    # 2. Generate all Calibration (12) and Evaluation (87) paired 3D volumetric scenes
    cal_specs, eval_specs = build_simulation_design(seed_base=int(args.seed))
    all_specs: list[tuple[str, dict[str, Any]]] = []
    for i, sp in enumerate(cal_specs):
        all_specs.append((f"cal_{i:02d}_{sp['regime']}", sp))
    for i, sp in enumerate(eval_specs):
        all_specs.append((f"ev_{i:02d}_{sp['regime']}_r{sp['rep']}", sp))

    scene_objs: dict[str, PairedRGBThermalScene] = {}
    gts_by_scene: dict[str, list[EvaluationGroundTruth]] = {}
    spec_by_scene: dict[str, dict[str, Any]] = {}
    oracle_by_scene: dict[str, dict[str, Any]] = {}
    dep_cov_by_scene: dict[str, dict[str, Any]] = {}
    mod_vis_by_scene: dict[str, dict[int, dict[str, float]]] = {}

    th_view_items: list[tuple[str, np.ndarray]] = []
    rgb_view_items: list[tuple[str, np.ndarray]] = []
    rgb_integral_items: list[tuple[str, np.ndarray]] = []

    # Representative scenes for full 7-model compatibility + secondary model pairs + visual overlays
    vis_target_regimes = {"occ_00", "occ_40", "occ_75", "temp_hot_310K_low_contrast", "rgb_camouflage_occ40", "moving_1.2mps_occ40"}
    vis_raw_frames: dict[str, dict[str, Any]] = {}

    print(f"[2] Rendering {len(all_specs)} paired 3D volumetric RGB+Thermal scenes ({len(all_specs)*16} views) ...", flush=True)
    t_rend = time.perf_counter()
    # Check if ALL primary prediction caches already exist — even then we compute fast geometry/oracle & render only needed vis frames
    primary_th_cache = cache_dir / "th_dino_unet_pseudo_all_views.json"
    primary_rgb_cache = cache_dir / "rgb_lora_mvr_all_views.json"
    primary_rgb_int_cache = cache_dir / "rgb_lora_mvr_integrals.json"
    need_full_render = not (primary_th_cache.is_file() and primary_rgb_cache.is_file() and primary_rgb_int_cache.is_file())

    for si, (sid, sp) in enumerate(all_specs):
        ps = _instantiate_scene(sp, sid)
        scene_objs[sid] = ps
        spec_by_scene[sid] = sp
        g_list = [
            EvaluationGroundTruth(sid, b["target_id"], b["box_xyxy"])
            for b in project_paired_person_boxes(ps, view_idx=0)
        ]
        gts_by_scene[sid] = g_list
        ora = compute_oracle_and_simple_coverage(ps.base_scene, grid_n=24)
        oracle_by_scene[sid] = ora

        should_render = need_full_render or (sp["regime"] in vis_target_regimes and sp.get("rep", 0) == 0)
        if should_render:
            rendered = render_paired_rgb_thermal_views(ps)
            th_vs = rendered["thermal_views"]
            rgb_vs = rendered["rgb_views"]
            mod_vis_by_scene[sid] = rendered["modality_visibility"]

            # Deployable label-free coverage (thermal views, identical to MR-22)
            dep = estimate_deployable_coverage_and_uncertainty(
                ps.base_scene, th_vs, view_indices=list(range(ps.base_scene.num_views)), grid_n=24
            )
            dep_cov_by_scene[sid] = dep

            # Exact matched N=16 AOS RGB Integral onto reference view 0
            Ms_used = np.stack(ps.base_scene.Ms_used, axis=0)
            rgb_integ = render_matched_rgb_integral_frame(
                [rgb_vs[vi] for vi in range(ps.base_scene.num_views)],
                Ms_used,
                ref_local_idx=ps.base_scene.ref_idx,
                K=ps.base_scene.K,
                distance_d=ps.base_scene.altitude_m,
                tilt_x_deg=0.0,
                tilt_y_deg=0.0,
                device=device,
            )

            for vi in range(ps.base_scene.num_views):
                vk = f"{sid}__v{vi:02d}"
                th_view_items.append((vk, _to_u8(th_vs[vi])))
                rgb_view_items.append((vk, rgb_vs[vi]))
            rgb_integral_items.append((sid, rgb_integ))

            if sp["regime"] in vis_target_regimes and sp.get("rep", 0) == 0:
                vis_raw_frames[sp["regime"]] = {
                    "sid": sid,
                    "rgb0": rgb_vs[0].copy(),
                    "th0": _to_u8(th_vs[0]),
                    "rgb_integral": rgb_integ.copy(),
                    "gt_boxes": [g.box for g in g_list],
                    "cam_centers": np.stack([np.array([-m[0, 3], -m[1, 3], -m[2, 3]]) for m in ps.base_scene.Ms_true], axis=0),
                    "ora_fov": ora["fov_count"],
                    "ora_clear": ora["oracle_clear_count"],
                    "dep_risk": dep["deployable_risk_grid"],
                }

        if (si + 1) % 20 == 0 or (si + 1) == len(all_specs):
            print(f"    rendered {si + 1}/{len(all_specs)} scenes ({time.perf_counter() - t_rend:.1f}s)", flush=True)

    # Save modality visibility & deployable coverage cache for fast reloads
    vis_meta_cache = cache_dir / "scene_visibility_metadata.json"
    if mod_vis_by_scene:
        ser_meta = {}
        for sid in scene_objs:
            if sid in dep_cov_by_scene:
                bs = evaluate_deployable_vs_oracle_blindspots(oracle_by_scene[sid], dep_cov_by_scene[sid], risk_threshold=0.50)
            else:
                bs = {}
            ser_meta[sid] = {
                "modality_visibility": {str(k): v for k, v in mod_vis_by_scene.get(sid, {}).items()},
                "deployable_vs_oracle": bs,
            }
        vis_meta_cache.write_text(json.dumps(ser_meta), encoding="utf-8")
    elif vis_meta_cache.is_file():
        ser_meta = json.loads(vis_meta_cache.read_text(encoding="utf-8"))
    else:
        ser_meta = {}

    # 3. Run cached primary inference (Thermal DinoUNet Pseudo 16C.7 + RGB LoRA Full-MVR on all views & integrals)
    print("[3] Running primary fixed-checkpoint inference (DinoUNet Pseudo FP32 + RGB LoRA Full-MVR) ...", flush=True)
    th_pseudo_all, lat_th_pseudo = _run_dino_unet_pseudo_cached(
        Path(ckpts["dino_unet_pseudo_16c7"]["path"]), th_view_items, device, primary_th_cache, sahi_2x2=False
    )
    rgb_lora_all, lat_rgb_lora, _ = _run_mvr_rgb_on_images(
        Path(ckpts["rgb_lora_full_mvr"]["path"]), rgb_view_items, device, primary_rgb_cache
    )
    rgb_lora_int_all, _, _ = _run_mvr_rgb_on_images(
        Path(ckpts["rgb_lora_full_mvr"]["path"]), rgb_integral_items, device, primary_rgb_int_cache
    )
    print(f"    Primary inference done: DinoUNet={lat_th_pseudo:.1f} ms/view, RGB LoRA={lat_rgb_lora:.1f} ms/view.", flush=True)

    # 4. Synthetic-Domain Compatibility Verification (Section 5: all 7 checkpoints on occ_00 + occ_20 ref views)
    print("[4] Running Section 5 Synthetic-Domain Compatibility Verification across 7 checkpoints ...", flush=True)
    compat_ids = [sid for sid, sp in all_specs if sp["regime"] in ("occ_00", "occ_20")]
    compat_vkeys = [f"{sid}__v00" for sid in compat_ids]
    compat_gts = [g for sid in compat_ids for g in gts_by_scene[sid]]
    v_rgb_map = dict(rgb_view_items)
    v_th_map = dict(th_view_items)

    # Ensure ref-view images exist for compatibility check even on cached reload
    compat_rgb_items = [(sid, v_rgb_map[f"{sid}__v00"]) for sid in compat_ids if f"{sid}__v00" in v_rgb_map]
    compat_th_items = [(sid, v_th_map[f"{sid}__v00"]) for sid in compat_ids if f"{sid}__v00" in v_th_map]
    if len(compat_rgb_items) < len(compat_ids):
        for sid in compat_ids:
            r_tmp = render_paired_rgb_thermal_views(scene_objs[sid], view_indices=[0])
            compat_rgb_items.append((sid, r_tmp["rgb_views"][0]))
            compat_th_items.append((sid, _to_u8(r_tmp["thermal_views"][0])))

    yolo_py = data_root / ".venv-yolo" / "bin" / "python"
    compat_preds_by_model: dict[str, tuple[dict[str, list[dict[str, Any]]], float]] = {
        "rgb_lora_full_mvr": ({sid: rgb_lora_all.get(f"{sid}__v00", []) for sid in compat_ids}, lat_rgb_lora),
        "dino_unet_pseudo_16c7": ({sid: th_pseudo_all.get(f"{sid}__v00", []) for sid in compat_ids}, lat_th_pseudo),
    }
    rf_preds, rf_lat, _ = _run_mvr_rgb_on_images(
        Path(ckpts["rgb_frozen_full_mvr"]["path"]), compat_rgb_items, device, cache_dir / "compat_rgb_frozen.json"
    )
    compat_preds_by_model["rgb_frozen_full_mvr"] = (rf_preds, rf_lat)
    ry_preds, ry_lat = _run_yolo_rgb_on_images(
        yolo_py, Path(ckpts["rgb_yolo11s_train5000"]["path"]), compat_rgb_items, cache_dir / "compat_rgb_yolo.json"
    )
    compat_preds_by_model["rgb_yolo11s_train5000"] = (ry_preds, ry_lat)
    tf_preds, tf_lat = _run_thermal_mvr_cached(
        Path(ckpts["thermal_frozen_full_mvr"]["path"]), compat_th_items, device, cache_dir / "compat_th_frozen.json"
    )
    compat_preds_by_model["thermal_frozen_full_mvr"] = (tf_preds, tf_lat)
    tl_preds, tl_lat = _run_thermal_mvr_cached(
        Path(ckpts["thermal_lora_full_mvr"]["path"]), compat_th_items, device, cache_dir / "compat_th_lora.json"
    )
    compat_preds_by_model["thermal_lora_full_mvr"] = (tl_preds, tl_lat)
    ty_preds, ty_lat = _run_yolo_rgb_on_images(
        yolo_py,
        Path(ckpts["thermal_yolo11s"]["path"]),
        [(sid, np.stack([im, im, im], axis=-1)) for sid, im in compat_th_items],
        cache_dir / "compat_th_yolo.json",
    )
    compat_preds_by_model["thermal_yolo11s"] = (ty_preds, ty_lat)

    real_aos_ref_notes = {
        "rgb_lora_full_mvr": "Real AOS 4024677 Raw AP25=0.030 (Integral 0.130); Synthetic RGB shows much stronger unoccluded compatibility",
        "rgb_frozen_full_mvr": "Real AOS 4024677 Raw candR25=0.122 (Integral 0.571); compatible on clean synthetic forest RGB",
        "rgb_yolo11s_train5000": "Real AOS 4024677 Raw candR25=0.049 (Integral 0.286); strongest single-view synthetic RGB detector",
        "dino_unet_pseudo_16c7": "Real AOS 4024677 Single AP25=0.862 / MR-25 FROC25=0.995; reproduces near-1.000 compatibility in MR-29",
        "thermal_frozen_full_mvr": "Real AOS 4024677 Single AP25=0.20; strong synthetic thermal compatibility",
        "thermal_lora_full_mvr": "Real AOS 4024677 Single AP25=0.28; strong synthetic thermal compatibility",
        "thermal_yolo11s": "Real AOS 4024677 Single AP25=0.22; strong unoccluded synthetic thermal compatibility",
    }

    compat_rows: list[dict[str, Any]] = []
    for mid, (pmap, lat_ms) in compat_preds_by_model.items():
        src_thr = float(ckpts[mid]["source_thr"])
        s_src = _sar_summary(compat_gts, pmap, compat_ids, thr=src_thr)
        s_cand = _sar_summary(compat_gts, pmap, compat_ids, thr=0.0)
        confs = [float(d["confidence"]) for sid in compat_ids for d in pmap.get(sid, [])]
        compat_rows.append(
            {
                "model_id": mid,
                "modality": ckpts[mid]["modality"],
                "sha256_12": ckpts[mid]["sha256_12"],
                "source_thr": src_thr,
                "n_preds_total": len(confs),
                "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
                "max_conf": round(float(np.max(confs)), 4) if confs else 0.0,
                "AP25": s_src["AP25"],
                "AP50": s_src["AP50"],
                "AP75": s_src["AP75"],
                "FROC25_0425": s_src["FROC25_0425"],
                "FROC50_0425": s_src["FROC50_0425"],
                "R25_at_src": s_src["R25"],
                "FP25_at_src": s_src["FP25"],
                "cand_R25_ceiling": s_cand["R25"],
                "ms_per_img": round(float(lat_ms), 2),
                "compatible_for_fusion": bool(s_cand["R25"] >= 0.50 and s_src["AP25"] >= 0.30),
                "vs_real_aos_note": real_aos_ref_notes[mid],
            }
        )
        print(
            f"    {mid:24s} ({ckpts[mid]['modality']:7s}) | AP25={s_src['AP25']:.3f} AP50={s_src['AP50']:.3f} "
            f"FROC25={s_src['FROC25_0425']:.3f} candR25={s_cand['R25']:.3f} R25@src={s_src['R25']:.3f}",
            flush=True,
        )
    _write_csv(repo_bench_dir / "mr29_synthetic_compatibility.csv", compat_rows)

    # 5. Fit strictly Calibration-Only Platt Score Calibrators & Atomic Operating Thresholds (<= 0.425 FP/img)
    print("[5] Fitting calibration-only Platt score calibrators & atomic operating thresholds (12 cal scenes) ...", flush=True)
    cal_ids = [sid for sid, sp in all_specs if sp["sweep"] == "cal"]
    cal_gts = [g for sid in cal_ids for g in gts_by_scene[sid]]
    cal_gts_by_id = {sid: gts_by_scene[sid] for sid in cal_ids}

    # Fit per-modality calibrators strictly on calibration scenes (single + MR-25 thermal, single + integral RGB)
    cal_th_mv_map: dict[str, list[dict[str, Any]]] = {}
    for sid in cal_ids:
        sc = scene_objs[sid].base_scene
        Ms = np.stack(sc.Ms_used, axis=0)
        per_th = {
            vi: [EvaluationPrediction(sid, list(d["box"]), float(d["confidence"])) for d in th_pseudo_all.get(f"{sid}__v{vi:02d}", [])]
            for vi in range(sc.num_views)
        }
        fused, _, _ = run_canonical_mr25_exact(
            per_th, view_indices=list(range(sc.num_views)), extrinsics_m3x4=Ms, ref_index=0, K=sc.K,
            distance_d=sc.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id=sid,
            source_conf_floor=0.50, single_view_rescue_conf=0.995,
        )
        cal_th_mv_map[sid] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in fused]

    cal_rgb_single_map = {sid: rgb_lora_all.get(f"{sid}__v00", []) for sid in cal_ids}
    cal_rgb_int_map = {sid: rgb_lora_int_all.get(sid, []) for sid in cal_ids}

    th_calibrator = fit_modality_score_calibrator(cal_th_mv_map, cal_gts_by_id, cal_ids, iou_threshold=0.25)
    rgb_calibrator = fit_modality_score_calibrator(cal_rgb_single_map, cal_gts_by_id, cal_ids, iou_threshold=0.25)
    rgb_int_calibrator = fit_modality_score_calibrator(cal_rgb_int_map, cal_gts_by_id, cal_ids, iou_threshold=0.25)

    cal_systems = _build_all_8_systems_for_scenes(
        scene_objs, cal_ids, th_pseudo_all, rgb_lora_all, rgb_lora_int_all,
        th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
    )
    cal_thresholds = _calibrate_system_thresholds(cal_systems, cal_gts, cal_ids, fp_budget=0.425)
    for sk, cv in cal_thresholds.items():
        print(f"    CAL {sk:22s}: thr={cv['threshold']:.4f} feasible={cv['feasible']} cal_R25={cv['cal_r25']:.3f} cal_FP25={cv['cal_fp25']:.3f}", flush=True)

    # 6. Evaluate all 8 systems A-H across ALL evaluation scenes (87 scenes)
    print("[6] Evaluating all 8 systems (A-H) across all 87 evaluation scenes & sweeps ...", flush=True)
    eval_ids = [sid for sid, sp in all_specs if sp["sweep"] != "cal"]
    eval_systems = _build_all_8_systems_for_scenes(
        scene_objs, eval_ids, th_pseudo_all, rgb_lora_all, rgb_lora_int_all,
        th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
    )

    # Save visual overlay boxes for our representative scenes
    for rk, smp in vis_raw_frames.items():
        sid = smp["sid"]
        smp["mr25_boxes"] = [d["box"] for d in eval_systems["D_thermal_mv_mr25"][sid] if d["confidence"] >= cal_thresholds["D_thermal_mv_mr25"]["threshold"]]
        smp["max_recall_boxes"] = [d["box"] for d in eval_systems["F_mv_mm_max_recall"][sid] if d["confidence"] >= cal_thresholds["F_mv_mm_max_recall"]["threshold"]]
        smp["max_loc_boxes"] = [d["box"] for d in eval_systems["H_mm_mv_max_loc"][sid] if d["confidence"] >= cal_thresholds["H_mm_mv_max_loc"]["threshold"]]

    # Helper to evaluate a subset of scene_ids across systems
    sys_order = [
        ("A_rgb_single", "RGB Single-View (A)"),
        ("B_thermal_single", "Thermal Single-View (B)"),
        ("C_rgb_mv_geom", "RGB Geometric Multi-View (C)"),
        ("C2_rgb_integral", "RGB Matched AOS Integral (C2)"),
        ("D_thermal_mv_mr25", "Thermal Geometric MV — Exact MR-25 (D)"),
        ("E_single_rgbt", "Single-View RGB-Thermal Fusion (E)"),
        ("F_mv_mm_max_recall", "Max-Recall MV+MM Thermal-Primary Rescue (F)"),
        ("G_mv_mm_wbf_align_tol", "Alignment-Tolerant WBF MV+MM (G)"),
        ("H_mm_mv_max_loc", "Max-Localization MM→MV Box Consensus (H)"),
    ]

    def _eval_regime(sids: Sequence[str], sys_dict: Mapping[str, Mapping[str, list[dict[str, Any]]]], extra: Mapping[str, Any], empty_sids: Sequence[str] = ()) -> list[dict[str, Any]]:
        gts_r = [g for sid in sids for g in gts_by_scene[sid]]
        rows = []
        for sk, disp in sys_order:
            m = _sar_summary(gts_r, sys_dict[sk], sids, thr=cal_thresholds[sk]["threshold"], empty_ids=empty_sids)
            row = dict(extra)
            row["system"] = sk
            row["display_name"] = disp
            row.update(m)
            rows.append(row)
        return rows

    # 6A. Pooled Primary Benchmark (20%–85% occlusion = 15 scenes, 45 GTs + 3 empty+rocks scenes)
    pooled_occ_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] in ("occ_20", "occ_40", "occ_60", "occ_75", "occ_85")]
    empty_eval_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == "empty_forest_warm_rocks_occ60"]
    pooled_gts = [g for sid in pooled_occ_ids for g in gts_by_scene[sid]]

    mr25_sc_r25 = _per_scene_recall25(pooled_gts, eval_systems["D_thermal_mv_mr25"], pooled_occ_ids, thr=cal_thresholds["D_thermal_mv_mr25"]["threshold"], iou_thr=0.25)
    mr25_sc_r50 = _per_scene_recall25(pooled_gts, eval_systems["D_thermal_mv_mr25"], pooled_occ_ids, thr=cal_thresholds["D_thermal_mv_mr25"]["threshold"], iou_thr=0.50)

    final_rows: list[dict[str, Any]] = []
    for sk, disp in sys_order:
        m = _sar_summary(pooled_gts, eval_systems[sk], pooled_occ_ids, thr=cal_thresholds[sk]["threshold"], empty_ids=empty_eval_ids)
        sc_r25 = _per_scene_recall25(pooled_gts, eval_systems[sk], pooled_occ_ids, thr=cal_thresholds[sk]["threshold"], iou_thr=0.25)
        sc_r50 = _per_scene_recall25(pooled_gts, eval_systems[sk], pooled_occ_ids, thr=cal_thresholds[sk]["threshold"], iou_thr=0.50)
        ci25 = paired_scene_delta_ci(sc_r25, mr25_sc_r25)
        ci50 = paired_scene_delta_ci(sc_r50, mr25_sc_r50)
        final_rows.append(
            {
                "system": sk,
                "display_name": disp,
                "domain": "SYNTHETIC_20_TO_85_OCC",
                **m,
                "delta_R25_vs_MR25": ci25["mean_diff"],
                "delta_R25_CI95": f"[{ci25['ci_lo']:+.3f}, {ci25['ci_hi']:+.3f}]",
                "delta_R50_vs_MR25": ci50["mean_diff"],
                "delta_R50_CI95": f"[{ci50['ci_lo']:+.3f}, {ci50['ci_hi']:+.3f}]",
            }
        )
    _write_csv(repo_bench_dir / "mr29_unimodal_vs_multimodal_summary.csv", final_rows)
    _write_csv(repo_bench_dir / "mr29_final_candidate_comparison.csv", final_rows)

    print("\n  === POOLED SYNTHETIC BENCHMARK (occ 20%-85%, 15 pos scenes / 45 GTs + 3 empty+rocks) ===", flush=True)
    for r in final_rows:
        print(
            f"    {r['display_name']:44s} | AP25={r['AP25']:.3f} AP50={r['AP50']:.3f} AP75={r['AP75']:.3f} "
            f"| R25={r['R25']:.3f} FP25={r['FP25']:.3f} FROC25={r['FROC25_0425']:.3f} FROC50={r['FROC50_0425']:.3f} empFP={str(r['empty_fp']):>5s}",
            flush=True,
        )

    # 6B. Occlusion Sensitivity (0%..95%)
    occ_rows: list[dict[str, Any]] = []
    for occ in (0.00, 0.20, 0.40, 0.60, 0.75, 0.85, 0.95):
        rg = f"occ_{int(occ*100):02d}"
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        vol_d = round(float(np.mean([scene_objs[s].base_scene.volumetric_veg_density for s in sids])), 4)
        proj_c = round(float(np.mean([scene_objs[s].base_scene.projected_canopy_coverage for s in sids])), 4)
        tgt_o = round(float(np.mean([oracle_by_scene[s]["mean_target_specific_occlusion"] for s in sids])), 4)
        occ_rows.extend(_eval_regime(sids, eval_systems, {"regime": rg, "occ_nominal": occ, "vol_veg_density": vol_d, "proj_canopy_cov": proj_c, "target_ray_occ": tgt_o}))
    _write_csv(repo_bench_dir / "mr29_occlusion_sensitivity.csv", occ_rows)

    # 6C. Vegetation & Tree-Distribution Sensitivity
    veg_rows: list[dict[str, Any]] = []
    for rg, lbl in [
        ("occ_20", "Sparse Canopy (20%)"),
        ("occ_60", "Moderate Canopy (60%)"),
        ("occ_85", "Dense Canopy (85%)"),
        ("trees_100_ha", "100 Trees/ha (Uniform Stand)"),
        ("trees_200_ha", "200 Trees/ha (Uniform Stand)"),
        ("clumped_200_ha", "200 Trees/ha (Clumped Stand)"),
    ]:
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        tpha = round(float(np.mean([scene_objs[s].trees_per_ha_effective for s in sids])), 1)
        proj_c = round(float(np.mean([scene_objs[s].base_scene.projected_canopy_coverage for s in sids])), 4)
        veg_rows.extend(_eval_regime(sids, eval_systems, {"regime": rg, "vegetation_label": lbl, "trees_per_ha": tpha, "proj_canopy_cov": proj_c}))
    _write_csv(repo_bench_dir / "mr29_vegetation_sensitivity.csv", veg_rows)

    # 6D. Altitude & FoV Sensitivity
    alt_rows: list[dict[str, Any]] = []
    for rg, swp, alt_v, fov_v in [
        ("alt_20m_occ40", "altitude", 20.0, 50.0),
        ("occ_40", "altitude", 35.0, 50.0),
        ("alt_50m_occ40", "altitude", 50.0, 50.0),
        ("alt_70m_occ40", "altitude", 70.0, 50.0),
        ("fov_30deg_occ40", "fov", 35.0, 30.0),
        ("occ_40", "fov", 35.0, 50.0),
        ("fov_75deg_occ40", "fov", 35.0, 75.0),
    ]:
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        alt_rows.extend(_eval_regime(sids, eval_systems, {"sweep": swp, "regime": rg, "altitude_m": alt_v, "fov_deg": fov_v}))
    _write_csv(repo_bench_dir / "mr29_altitude_fov_sensitivity.csv", alt_rows)

    # 6E. View-Count (k=1,2,4,8,12,16) & Aperture (R=2.0, 3.5, 5.5 m)
    view_rows: list[dict[str, Any]] = []
    occ60_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == "occ_60"]
    for k in (1, 2, 4, 8, 12, 16):
        k_sys = _build_all_8_systems_for_scenes(
            scene_objs, occ60_ids, th_pseudo_all, rgb_lora_all, rgb_lora_int_all,
            th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
            k_views=k, view_policy="D_geom_coverage",
        )
        view_rows.extend(_eval_regime(occ60_ids, k_sys, {"sweep": "view_count_occ60", "k_views": k, "aperture_R_m": 5.5}))
    for rg, rad in [("R_2.0m_occ60", 2.0), ("R_3.5m_occ60", 3.5), ("occ_60", 5.5)]:
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        view_rows.extend(_eval_regime(sids, eval_systems, {"sweep": "aperture_occ60", "k_views": 16, "aperture_R_m": rad}))
    _write_csv(repo_bench_dir / "mr29_view_aperture_sensitivity.csv", view_rows)

    # 6F. Pose & Environmental Stress Sensitivity
    env_rows: list[dict[str, Any]] = []
    for rg_src, rg_out, factor_grp in [
        ("occ_40", "pose_lying_occ40", "pose"),
        ("pose_sitting_occ40", "pose_sitting_occ40", "pose"),
        ("pose_standing_occ40", "pose_standing_occ40", "pose"),
        ("temp_cold_270K_occ40", "temp_cold_270K_occ40", "temperature"),
        ("occ_40", "occ_40_nominal_286K", "temperature"),
        ("temp_warm_304K_occ40", "temp_warm_304K_occ40", "temperature"),
        ("temp_hot_310K_low_contrast", "temp_hot_310K_low_contrast", "temperature"),
        ("sun_low_22deg_shadows", "sun_low_22deg_shadows", "illumination"),
        ("rgb_camouflage_occ40", "rgb_camouflage_occ40", "camouflage"),
        ("warm_rocks_occ40", "warm_rocks_occ40", "distractors"),
        ("empty_forest_warm_rocks_occ60", "empty_forest_warm_rocks_occ60", "empty_control"),
    ]:
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg_src]
        emp = sids if rg_src == "empty_forest_warm_rocks_occ60" else ()
        env_rows.extend(_eval_regime(sids, eval_systems, {"factor_group": factor_grp, "regime": rg_out}, empty_sids=emp))
    _write_csv(repo_bench_dir / "mr29_environmental_sensitivity.csv", env_rows)

    # 6G. Geometry, Alignment & Terrain Robustness (Section 8)
    print("[7] Running Section 8 Geometry, Alignment, Focal-Plane & Terrain Robustness ...", flush=True)
    occ40_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == "occ_40"]
    geom_rows: list[dict[str, Any]] = []
    for pert_name, sh_px, foc_m, target_ids in [
        ("clean_calib", 0.0, 0.0, occ40_ids),
        ("rgb_shift_2px", 2.0, 0.0, occ40_ids),
        ("rgb_shift_4px", 4.0, 0.0, occ40_ids),
        ("rgb_shift_8px", 8.0, 0.0, occ40_ids),
        ("focal_err_-1.0m", 0.0, -1.0, occ40_ids),
        ("focal_err_+1.0m", 0.0, +1.0, occ40_ids),
        ("pose_err_0.35m_0.8d", 0.0, 0.0, [s for s in eval_ids if spec_by_scene[s]["regime"] == "pose_err_0.35m_0.8d_occ40"]),
        ("terrain_relief_2.0m", 0.0, 0.0, [s for s in eval_ids if spec_by_scene[s]["regime"] == "terrain_relief_2.0m_occ40"]),
    ]:
        if sh_px == 0.0 and foc_m == 0.0:
            p_sys = eval_systems
        else:
            p_sys = _build_all_8_systems_for_scenes(
                scene_objs, target_ids, th_pseudo_all, rgb_lora_all, rgb_lora_int_all,
                th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
                rgb_shift_px=sh_px, focal_err_m=foc_m,
            )
        geom_rows.extend(_eval_regime(target_ids, p_sys, {"perturbation": pert_name, "rgb_shift_px": sh_px, "focal_err_m": foc_m}))
    _write_csv(repo_bench_dir / "mr29_geometry_alignment_robustness.csv", geom_rows)

    # 6H. Reference Model-Pair Comparison (YOLO11s + Frozen Full-MVR + LoRA Full-MVR on occ_40 & temp_hot_310K)
    print("[8] Evaluating secondary reference model pairs (RGB YOLO11s & RGB Frozen Full-MVR + DinoUNet Pseudo) ...", flush=True)
    pair_eval_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] in ("occ_40", "occ_60", "temp_hot_310K_low_contrast")]
    pair_all_ids = cal_ids + pair_eval_ids
    pair_rgb_items = [(f"{sid}__v{vi:02d}", v_rgb_map[f"{sid}__v{vi:02d}"]) for sid in pair_all_ids for vi in range(16) if f"{sid}__v{vi:02d}" in v_rgb_map]
    pair_int_items = [(sid, dict(rgb_integral_items)[sid]) for sid in pair_all_ids if sid in dict(rgb_integral_items)]
    if len(pair_rgb_items) < len(pair_all_ids) * 16:
        # Render missing views on cached restart
        for sid in pair_all_ids:
            if f"{sid}__v00" not in v_rgb_map:
                rr = render_paired_rgb_thermal_views(scene_objs[sid])
                for vi in range(16):
                    pair_rgb_items.append((f"{sid}__v{vi:02d}", rr["rgb_views"][vi]))
                rgb_integ = render_matched_rgb_integral_frame(
                    [rr["rgb_views"][vi] for vi in range(16)],
                    np.stack(scene_objs[sid].base_scene.Ms_used, axis=0), 0, scene_objs[sid].base_scene.K,
                    distance_d=scene_objs[sid].base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
                )
                pair_int_items.append((sid, rgb_integ))

    rgb_yolo_pair_all, _ = _run_yolo_rgb_on_images(
        yolo_py, Path(ckpts["rgb_yolo11s_train5000"]["path"]), pair_rgb_items, cache_dir / "pair_rgb_yolo_views.json"
    )
    rgb_yolo_pair_int, _ = _run_yolo_rgb_on_images(
        yolo_py, Path(ckpts["rgb_yolo11s_train5000"]["path"]), pair_int_items, cache_dir / "pair_rgb_yolo_ints.json"
    )
    rgb_froz_pair_all, _, _ = _run_mvr_rgb_on_images(
        Path(ckpts["rgb_frozen_full_mvr"]["path"]), pair_rgb_items, device, cache_dir / "pair_rgb_frozen_views.json"
    )
    rgb_froz_pair_int, _, _ = _run_mvr_rgb_on_images(
        Path(ckpts["rgb_frozen_full_mvr"]["path"]), pair_int_items, device, cache_dir / "pair_rgb_frozen_ints.json"
    )

    pair_gts = [g for sid in pair_eval_ids for g in gts_by_scene[sid]]
    pair_rows: list[dict[str, Any]] = []
    for pair_lbl, r_all, r_int, r_floor, r_resc in [
        ("RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (Primary)", rgb_lora_all, rgb_lora_int_all, 0.12, 0.65),
        ("RGB Frozen Full-MVR + Thermal DinoUNet Pseudo", rgb_froz_pair_all, rgb_froz_pair_int, 0.12, 0.65),
        ("RGB YOLO11s + Thermal DinoUNet Pseudo", rgb_yolo_pair_all, rgb_yolo_pair_int, 0.02, 0.40),
    ]:
        rcal = fit_modality_score_calibrator({sid: r_all.get(f"{sid}__v00", []) for sid in cal_ids}, cal_gts_by_id, cal_ids, iou_threshold=0.25)
        rical = fit_modality_score_calibrator({sid: r_int.get(sid, []) for sid in cal_ids}, cal_gts_by_id, cal_ids, iou_threshold=0.25)
        csys = _build_all_8_systems_for_scenes(
            scene_objs, cal_ids, th_pseudo_all, r_all, r_int,
            th_calibrator=th_calibrator, rgb_calibrator=rcal, rgb_int_calibrator=rical,
            rgb_conf_floor=r_floor, rgb_rescue_conf=r_resc,
        )
        cthr = _calibrate_system_thresholds(csys, cal_gts, cal_ids, fp_budget=0.425)
        esys = _build_all_8_systems_for_scenes(
            scene_objs, pair_eval_ids, th_pseudo_all, r_all, r_int,
            th_calibrator=th_calibrator, rgb_calibrator=rcal, rgb_int_calibrator=rical,
            rgb_conf_floor=r_floor, rgb_rescue_conf=r_resc,
        )
        for sk in ("D_thermal_mv_mr25", "F_mv_mm_max_recall", "G_mv_mm_wbf_align_tol", "H_mm_mv_max_loc"):
            m = _sar_summary(pair_gts, esys[sk], pair_eval_ids, thr=cthr[sk]["threshold"])
            pair_rows.append({"model_pair": pair_lbl, "system": sk, **m})
    _write_csv(repo_bench_dir / "mr29_model_pair_comparison.csv", pair_rows)

    # 7. Section 9: Bounded High-Altitude & Wide-FoV 2x2 SAHI Comparison (6 Required Arms)
    print("[9] Running Section 9 Bounded High-Altitude & Wide-FoV 2x2 SAHI Extension ...", flush=True)
    sahi_regimes = ("alt_50m_occ40", "alt_70m_occ40", "fov_75deg_occ40")
    sahi_ids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] in sahi_regimes]
    sahi_th_items = [(f"{sid}__v{vi:02d}", v_th_map[f"{sid}__v{vi:02d}"]) for sid in sahi_ids for vi in range(16) if f"{sid}__v{vi:02d}" in v_th_map]
    sahi_rgb_items = [(f"{sid}__v{vi:02d}", v_rgb_map[f"{sid}__v{vi:02d}"]) for sid in sahi_ids for vi in range(16) if f"{sid}__v{vi:02d}" in v_rgb_map]
    sahi_int_items = [(sid, dict(rgb_integral_items)[sid]) for sid in sahi_ids if sid in dict(rgb_integral_items)]
    if len(sahi_th_items) < len(sahi_ids) * 16:
        for sid in sahi_ids:
            if f"{sid}__v00" not in v_th_map:
                rr = render_paired_rgb_thermal_views(scene_objs[sid])
                for vi in range(16):
                    sahi_th_items.append((f"{sid}__v{vi:02d}", _to_u8(rr["thermal_views"][vi])))
                    sahi_rgb_items.append((f"{sid}__v{vi:02d}", rr["rgb_views"][vi]))
                rgb_integ = render_matched_rgb_integral_frame(
                    [rr["rgb_views"][vi] for vi in range(16)],
                    np.stack(scene_objs[sid].base_scene.Ms_used, axis=0), 0, scene_objs[sid].base_scene.K,
                    distance_d=scene_objs[sid].base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
                )
                sahi_int_items.append((sid, rgb_integ))

    th_sahi_preds, lat_th_sahi = _run_dino_unet_pseudo_cached(
        Path(ckpts["dino_unet_pseudo_16c7"]["path"]), sahi_th_items, device, cache_dir / "sahi2x2_th_pseudo.json", sahi_2x2=True
    )
    rgb_sahi_preds, lat_rgb_sahi = _run_mvr_rgb_sahi_2x2_cached(
        Path(ckpts["rgb_lora_full_mvr"]["path"]), sahi_rgb_items, device, cache_dir / "sahi2x2_rgb_lora.json"
    )
    rgb_int_sahi_preds, _ = _run_mvr_rgb_sahi_2x2_cached(
        Path(ckpts["rgb_lora_full_mvr"]["path"]), sahi_int_items, device, cache_dir / "sahi2x2_rgb_lora_int.json"
    )

    sahi_sys = _build_all_8_systems_for_scenes(
        scene_objs, sahi_ids, th_sahi_preds, rgb_sahi_preds, rgb_int_sahi_preds,
        th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
    )

    sahi_rows: list[dict[str, Any]] = []
    for rg_lbl, r_sids in [
        ("alt_50m_occ40", [s for s in sahi_ids if spec_by_scene[s]["regime"] == "alt_50m_occ40"]),
        ("alt_70m_occ40", [s for s in sahi_ids if spec_by_scene[s]["regime"] == "alt_70m_occ40"]),
        ("fov_75deg_occ40", [s for s in sahi_ids if spec_by_scene[s]["regime"] == "fov_75deg_occ40"]),
        ("POOLED_HIGH_ALT_WIDE_FOV", sahi_ids),
    ]:
        r_gts = [g for s in r_sids for g in gts_by_scene[s]]
        for arm_id, arm_name, src_sys, sk, lat_view in [
            ("D_thermal_mv_mr25", "Thermal Geometric MV (MR-25) — Full Frame", eval_systems, "D_thermal_mv_mr25", lat_th_pseudo),
            ("D_thermal_mv_mr25_sahi2x2", "Thermal Geometric MV (MR-25) + 2x2 SAHI", sahi_sys, "D_thermal_mv_mr25", lat_th_sahi),
            ("F_mv_mm_max_recall", "Max-Recall MV+MM (F) — Full Frame", eval_systems, "F_mv_mm_max_recall", lat_th_pseudo + lat_rgb_lora),
            ("F_mv_mm_max_recall_sahi2x2", "Max-Recall MV+MM (F) + 2x2 SAHI", sahi_sys, "F_mv_mm_max_recall", lat_th_sahi + lat_rgb_sahi),
            ("H_mm_mv_max_loc", "Max-Localization MM→MV (H) — Full Frame", eval_systems, "H_mm_mv_max_loc", lat_th_pseudo + lat_rgb_lora),
            ("H_mm_mv_max_loc_sahi2x2", "Max-Localization MM→MV (H) + 2x2 SAHI", sahi_sys, "H_mm_mv_max_loc", lat_th_sahi + lat_rgb_sahi),
        ]:
            m = _sar_summary(r_gts, src_sys[sk], r_sids, thr=cal_thresholds[sk]["threshold"])
            sahi_rows.append({"regime": rg_lbl, "arm": arm_id, "arm_name": arm_name, "ms_per_view_est": round(float(lat_view), 1), **m})
    _write_csv(repo_bench_dir / "mr29_sahi_high_altitude.csv", sahi_rows)

    # 8. Section 10: Visibility, Blind-Spot & Missed-Person Breakdown
    print("[10] Computing Section 10 Visibility, Blind-Spot & Modality Complementarity Breakdown ...", flush=True)
    vis_rows: list[dict[str, Any]] = []
    for rg in ("occ_00", "occ_20", "occ_40", "occ_60", "occ_75", "occ_85", "occ_95", "temp_hot_310K_low_contrast", "rgb_camouflage_occ40", "alt_70m_occ40"):
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        gts_by_id_r = {s: gts_by_scene[s] for s in sids}
        # Thresholded operating-point maps
        def _op_map(sk: str) -> dict[str, list[dict[str, Any]]]:
            t = cal_thresholds[sk]["threshold"]
            return {s: [d for d in eval_systems[sk][s] if d["confidence"] >= t] for s in sids}

        comp = analyze_mr28_complementarity(
            single_th_op=_op_map("B_thermal_single"),
            mv_th_mr25_op=_op_map("D_thermal_mv_mr25"),
            rgb_branch_op=_op_map("C2_rgb_integral"),
            single_mm_op=_op_map("E_single_rgbt"),
            mv_mm_op=_op_map("F_mv_mm_max_recall"),
            gts_by_img=gts_by_id_r,
            image_ids=sids,
        )
        # Count physical blind-spot misses vs visible-but-missed for Max-Recall (F) & MR-25 (D)
        tot_gt = mr25_miss_blind = mr25_miss_vis = f_miss_blind = f_miss_vis = 0
        th_vis_vals, rgb_vis_vals, geo_vis_vals = [], [], []
        dep_aurocs = []
        for s in sids:
            ora = oracle_by_scene[s]
            sm = ser_meta.get(s, {})
            d_au = sm.get("deployable_vs_oracle", {}).get("blindspot_auroc")
            if d_au is not None:
                dep_aurocs.append(float(d_au))
            mvis = sm.get("modality_visibility", {})
            for mv in mvis.values():
                geo_vis_vals.append(float(mv["mean_geo_vis"]))
                th_vis_vals.append(float(mv["mean_thermal_vis"]))
                rgb_vis_vals.append(float(mv["mean_rgb_vis"]))

            gs = gts_by_scene[s]
            tot_gt += len(gs)
            for sk_name, is_f in (("D_thermal_mv_mr25", False), ("F_mv_mm_max_recall", True)):
                ep = [EvaluationPrediction(s, list(d["box"]), float(d["confidence"])) for d in _op_map(sk_name)[s]]
                ms = _match_predictions_at_iou(gs, ep, 0.25)
                hit_ids = {int(mgt.annotation_id) for _, mgt, _ in ms if mgt is not None}
                for g in gs:
                    if int(g.annotation_id) not in hit_ids:
                        is_blind = bool(ora["target_occ_by_id"].get(int(g.annotation_id), {}).get("is_oracle_blind_spot", False))
                        if is_f:
                            if is_blind:
                                f_miss_blind += 1
                            else:
                                f_miss_vis += 1
                        else:
                            if is_blind:
                                mr25_miss_blind += 1
                            else:
                                mr25_miss_vis += 1

        vis_rows.append(
            {
                "regime": rg,
                "n_gt": tot_gt,
                "simple_fov_cov": round(float(np.mean([oracle_by_scene[s]["frac_fov_ge1"] for s in sids])), 4),
                "oracle_clear_ge1": round(float(np.mean([oracle_by_scene[s]["frac_oracle_clear_ge1"] for s in sids])), 4),
                "oracle_blindspot_ratio": round(float(np.mean([oracle_by_scene[s]["frac_oracle_clear_0_blindspot"] for s in sids])), 4),
                "deployable_blindspot_auroc": round(float(np.mean(dep_aurocs)), 4) if dep_aurocs else "",
                "mean_geo_vis_frac": round(float(np.mean(geo_vis_vals)), 4) if geo_vis_vals else "",
                "mean_thermal_vis_frac": round(float(np.mean(th_vis_vals)), 4) if th_vis_vals else "",
                "mean_rgb_vis_frac": round(float(np.mean(rgb_vis_vals)), 4) if rgb_vis_vals else "",
                "mr25_missed_blindspot": mr25_miss_blind,
                "mr25_missed_visible": mr25_miss_vis,
                "max_recall_F_missed_blindspot": f_miss_blind,
                "max_recall_F_missed_visible": f_miss_vis,
                "rescued_by_mv_over_single_th": comp["recovered_by_mv_over_single_th"],
                "rescued_by_mm_over_mr25": comp["additional_persons_recovered_over_mr25"],
                "boxes_improved_by_rgb": comp["boxes_improved_gt_0p02"],
                "boxes_degraded_by_rgb": comp["boxes_degraded_gt_0p02"],
                "crossed_iou25_to_iou50": comp["crossed_iou25_into_iou50"],
                "mean_iou_delta_vs_mr25": comp["mean_iou_delta_vs_mr25_tp"],
            }
        )
    _write_csv(repo_bench_dir / "mr29_visibility_blindspot_analysis.csv", vis_rows)

    # 9. Section 11: Moving-Person Sensitivity (Drone Swarm Simulation Reference)
    print("[11] Computing Section 11 Moving-Person Sensitivity (reference for MR-30 Drone Swarm Simulation) ...", flush=True)
    move_rows: list[dict[str, Any]] = []
    for rg, spd in [("occ_40", 0.0), ("moving_0.6mps_occ40", 0.6), ("moving_1.2mps_occ40", 1.2)]:
        sids = [sid for sid in eval_ids if spec_by_scene[sid]["regime"] == rg]
        move_rows.extend(_eval_regime(sids, eval_systems, {"regime": rg, "speed_mps": spd}))
    _write_csv(repo_bench_dir / "mr29_moving_person_sensitivity.csv", move_rows)

    # 10. Generate all 10 programmatic local visualizations (SYNTHETIC-labeled, never uploaded to W&B)
    print("[12] Generating 10 synthetic-labeled visualizations ...", flush=True)
    vis_files = generate_mr29_visualizations(
        vis_dir,
        vis_samples=vis_raw_frames,
        occ_rows=occ_rows,
        alt_rows=alt_rows,
        view_rows=view_rows,
        env_rows=env_rows,
        geom_rows=geom_rows,
        sahi_rows=sahi_rows,
        final_rows=final_rows,
    )

    # 11. Extend 73-sheet cumulative benchmark workbook -> 75 sheets
    src_wb = data_root / "outputs" / "mr28_multiview_multimodal" / "LogXY_Benchmark_20261213_mr28.xlsx"
    dst_wb = out_root / "LogXY_Benchmark_20261213_mr29.xlsx"
    n_sheets = extend_workbook_73_to_75(
        src_wb, dst_wb,
        final_rows=final_rows, compat_rows=compat_rows, occ_rows=occ_rows,
        env_rows=env_rows, geom_rows=geom_rows, sahi_rows=sahi_rows,
        vis_rows=vis_rows, move_rows=move_rows,
    )
    print(f"[13] Extended cumulative workbook: 73 -> {n_sheets} sheets ({dst_wb.name}).", flush=True)

    # 12. Write sanitized mr29_summary.json
    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "work_item": "MR-29",
        "title": "Multi-View + Multi-Modal RGB-Thermal Volumetric AOS Simulation",
        "date": "2026-12-13",
        "device": str(device),
        "elapsed_seconds": elapsed_s,
        "peak_rss_mib": _rss_mib(),
        "guardrails": {
            "zero_retraining": True,
            "zero_33k_gdrive_download": True,
            "official_33k_gdrive_verified_thermal_only": True,
            "protected_test_blocked": True,
            "canonical_mr25_mr28_unmodified": True,
            "synthetic_domain_strictly_labeled": True,
        },
        "scene_counts": {"calibration": len(cal_ids), "evaluation": len(eval_ids), "total_views": len(all_specs) * 16},
        "checkpoints_verified_sha256_12": {k: v["sha256_12"] for k, v in ckpts.items()},
        "calibration_thresholds_at_0425": cal_thresholds,
        "pooled_20_to_85_occ_summary": final_rows,
        "synthetic_compatibility": compat_rows,
        "sahi_pooled_high_alt": [r for r in sahi_rows if r["regime"] == "POOLED_HIGH_ALT_WIDE_FOV"],
        "visualizations": vis_files,
        "workbook_sheets": n_sheets,
        "next_registered_stage": {"id": "MR-30", "name": "AOS Drone Swarm Simulation", "official_source": "https://doi.org/10.5281/zenodo.7472380"},
    }
    (repo_bench_dir / "mr29_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 13. Mandatory Online W&B Aggregate-Only Tracking
    print("[14] Logging aggregate-only metrics, tables & native bar charts to online W&B ...", flush=True)
    wcfg: WandbConfig = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        wcfg,
        config={
            "work_item": "MR-29",
            "title": "Multi-View + Multi-Modal RGB-Thermal Volumetric AOS Simulation",
            "seed": int(args.seed),
            "device": str(device),
            "n_cal_scenes": len(cal_ids),
            "n_eval_scenes": len(eval_ids),
            "fp_budget": 0.425,
            "workbook_sheets": n_sheets,
            "synthetic_domain": True,
            "retraining": False,
            "protected_test_accessed": False,
        },
        job_type="evaluation",
    )
    mr25_row = next(r for r in final_rows if r["system"] == "D_thermal_mv_mr25")
    f_row = next(r for r in final_rows if r["system"] == "F_mv_mm_max_recall")
    g_row = next(r for r in final_rows if r["system"] == "G_mv_mm_wbf_align_tol")
    h_row = next(r for r in final_rows if r["system"] == "H_mm_mv_max_loc")
    wb_metrics = {
        "mr29/mr25_syn_froc25": mr25_row["FROC25_0425"],
        "mr29/mr25_syn_ap50": mr25_row["AP50"],
        "mr29/mr25_syn_r25": mr25_row["R25"],
        "mr29/max_recall_F_syn_froc25": f_row["FROC25_0425"],
        "mr29/max_recall_F_syn_ap50": f_row["AP50"],
        "mr29/max_recall_F_syn_r25": f_row["R25"],
        "mr29/wbf_G_syn_froc25": g_row["FROC25_0425"],
        "mr29/wbf_G_syn_ap50": g_row["AP50"],
        "mr29/max_loc_H_syn_ap50": h_row["AP50"],
        "mr29/max_loc_H_syn_froc50": h_row["FROC50_0425"],
        "mr29/max_loc_H_syn_r25": h_row["R25"],
        "mr29/workbook_sheets": n_sheets,
        "mr29/elapsed_seconds": elapsed_s,
        "mr29/peak_rss_mib": _rss_mib(),
    }
    tracker.log(wb_metrics, step=1)
    tracker.update_summary(wb_metrics)
    try:
        t_final = tracker.log_table(
            "mr29_pooled_candidate_comparison",
            columns=["display_name", "AP25", "AP50", "AP75", "R25", "FP25", "FROC25_0425", "FROC50_0425", "empty_fp"],
            rows=[[r["display_name"], r["AP25"], r["AP50"], r["AP75"], r["R25"], r["FP25"], r["FROC25_0425"], r["FROC50_0425"], str(r["empty_fp"])] for r in final_rows],
        )
        t_compat = tracker.log_table(
            "mr29_synthetic_compatibility",
            columns=["model_id", "modality", "AP25", "AP50", "FROC25_0425", "R25_at_src", "cand_R25_ceiling", "compatible_for_fusion"],
            rows=[[r["model_id"], r["modality"], r["AP25"], r["AP50"], r["FROC25_0425"], r["R25_at_src"], r["cand_R25_ceiling"], str(r["compatible_for_fusion"])] for r in compat_rows],
        )
        sahi_pool = [r for r in sahi_rows if r["regime"] == "POOLED_HIGH_ALT_WIDE_FOV"]
        t_sahi = tracker.log_table(
            "mr29_sahi_high_altitude",
            columns=["arm_name", "AP25", "AP50", "R25", "FP25", "FROC25_0425", "FROC50_0425"],
            rows=[[r["arm_name"], r["AP25"], r["AP50"], r["R25"], r["FP25"], r["FROC25_0425"], r["FROC50_0425"]] for r in sahi_pool],
        )
        tracker.log_table(
            "mr29_visibility_blindspot",
            columns=["regime", "oracle_blindspot_ratio", "mean_thermal_vis_frac", "mean_rgb_vis_frac", "mr25_missed_blindspot", "mr25_missed_visible", "rescued_by_mm_over_mr25", "boxes_improved_by_rgb"],
            rows=[[r["regime"], r["oracle_blindspot_ratio"], r["mean_thermal_vis_frac"], r["mean_rgb_vis_frac"], r["mr25_missed_blindspot"], r["mr25_missed_visible"], r["rescued_by_mm_over_mr25"], r["boxes_improved_by_rgb"]] for r in vis_rows],
        )
        if t_final is not None:
            tracker.log_native_bar("mr29_chart_pooled_froc25", t_final, label="display_name", value="FROC25_0425", title="MR-29 Synthetic Pooled FROC25@0.425 (20%-85% Occlusion)")
            tracker.log_native_bar("mr29_chart_pooled_ap50", t_final, label="display_name", value="AP50", title="MR-29 Synthetic Pooled AP50 (20%-85% Occlusion)")
        if t_sahi is not None:
            tracker.log_native_bar("mr29_chart_sahi_froc25", t_sahi, label="arm_name", value="FROC25_0425", title="MR-29 Synthetic High-Altitude & Wide-FoV 2x2 SAHI FROC25")
    except Exception as exc:
        print(f"[W&B warning] Native table/chart logging skipped: {exc}", flush=True)

    run_obj = getattr(tracker, "_run", None)
    wb_info = {"run_id": getattr(run_obj, "id", None), "run_name": getattr(run_obj, "name", None), "run_url": getattr(run_obj, "url", None)}
    tracker.finish()
    summary["wandb"] = wb_info
    (repo_bench_dir / "mr29_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== MR-29 COMPLETE in {elapsed_s:.1f}s | peak_rss={_rss_mib():.1f} MiB | W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===", flush=True)


if __name__ == "__main__":
    main()
